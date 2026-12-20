// GPU kernels for the NemoChonk-Nano text trunk.
//
// Every kernel takes a chunk of `tokens` rows (1 in decode, a bucket size in
// prefill). `cu_seqlens[1]` is the number of real tokens in the chunk; rows after
// it are padding and never touch persistent state.
//
// Maths and rounding points follow docs/architecture.md and are checked against
// tests/ref/refmodel.py. Tensors are BF16 unless noted; recurrent GDP state and
// router logits are F32. Dense projections run through the runtime's cuBLASLt
// GEMM ops, so the kernels here are everything that is not a matrix product.
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Round to nearest even, as torch does when storing float32 into bfloat16.
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float round_bf(float f) {
    return bf2f(f2bf(f));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf(float x) {
    return x * sigmoidf(x);
}

// FP8 E4M3, nearest even, saturating at +-448.
__device__ __forceinline__ float round_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    if (v == 0.0f) {
        return 0.0f;
    }
    int e;
    frexpf(fabsf(v), &e);
    int ex = e - 1;
    if (ex < -6) {
        ex = -6;
    }
    float q = ldexpf(1.0f, ex - 3);
    return rintf(v / q) * q;
}

// amax / 448 rounded up to a power of two: the scale of an FP8 cache row.
__device__ __forceinline__ float fp8_row_scale(float amax) {
    return __uint_as_float((__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u);
}

// Order-preserving map from float to unsigned.
__device__ __forceinline__ uint32_t sort_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

// 2 * |value| of the eight FP4 E2M1 magnitudes, one nibble each.
__device__ __forceinline__ float fp4_x2(uint32_t code) {
    const float m = static_cast<float>((0xC8643210u >> ((code & 7u) * 4u)) & 15u);
    return (code & 8u) != 0u ? -m : m;
}

// 2^(code - 128): an E8M0 block scale times the 1/2 that fp4_x2 leaves out.
// The clamp matches the CPU kernel and is never active on real weights.
__device__ __forceinline__ float fp4_block_scale(uint32_t code) {
    int e = static_cast<int>(code) - 127;
    e = e < -125 ? -125 : (e > 125 ? 125 : e);
    return __uint_as_float(static_cast<uint32_t>(e + 126) << 23);
}

// ---- Routed-expert maths, bit for bit as kernels/cpu/nemo_moe_cpu.c ---------
// A (token, expert) pair must give the same bits on either side, so that what
// the model writes does not depend on which records happen to sit in the VRAM
// cache. The helpers below repeat the CPU kernel operation for operation: no
// contraction of a multiply into a neighbouring add (`__f*_rn`), fused
// multiply-adds only where the CPU uses one. Change both files or neither.

constexpr float kExpLog2e = 0x1.715476p+0f;
constexpr float kExpLn2Hi = 0x1.63p-1f;
constexpr float kExpLn2Lo = -0x1.bd0106p-13f;
constexpr float kExpC5 = 0x1.a0d2cep-13f;
constexpr float kExpC4 = 0x1.6e879cp-10f;
constexpr float kExpC3 = 0x1.111210p-7f;
constexpr float kExpC2 = 0x1.555382p-5f;
constexpr float kExpC1 = 0x1.555554p-3f;
constexpr float kExpC0 = 0x1p-1f;
constexpr float kTanhC7 = 0x1.664f48p-6f;  // 62 / 2835
constexpr float kTanhC5 = -0x1.ba1ba2p-5f; // -17 / 315
constexpr float kTanhC3 = 0x1.111112p-3f;  // 2 / 15
constexpr float kTanhC1 = -0x1.555556p-2f; // -1 / 3

// exp(v) for v <= 0.
__device__ __forceinline__ float expert_exp_neg(float v) {
    v = fmaxf(v, -87.0f);
    const float n = rintf(__fmul_rn(v, kExpLog2e));
    float r = fmaf(-n, kExpLn2Hi, v);
    r = fmaf(-n, kExpLn2Lo, r);
    float p = kExpC5;
    p = fmaf(p, r, kExpC4);
    p = fmaf(p, r, kExpC3);
    p = fmaf(p, r, kExpC2);
    p = fmaf(p, r, kExpC1);
    p = fmaf(p, r, kExpC0);
    p = __fadd_rn(fmaf(p, __fmul_rn(r, r), r), 1.0f);
    // n is an integer in [-126, 0]: scale by 2^n.
    return __fmul_rn(p, __uint_as_float(static_cast<uint32_t>(static_cast<int>(n) + 127) << 23));
}

// act(v) = relu(16 * tanh(v / 16))^2, rounded to BF16.
__device__ __forceinline__ float expert_act(float v) {
    const float z = __fmul_rn(fmaxf(v, 0.0f), 0.0625f);
    const float z2 = __fmul_rn(z, z);
    float p = kTanhC7;
    p = fmaf(p, z2, kTanhC5);
    p = fmaf(p, z2, kTanhC3);
    p = fmaf(p, z2, kTanhC1);
    p = fmaf(__fmul_rn(p, z2), z, z);
    const float ex = expert_exp_neg(__fmul_rn(z, -2.0f));
    const float big = __fdiv_rn(__fsub_rn(1.0f, ex), __fadd_rn(1.0f, ex));
    const float t = __fmul_rn(z < 0.25f ? p : big, 16.0f);
    return round_bf(__fmul_rn(t, t));
}

// MXFP8 quantise and dequantise `v`, one of 32 values whose largest magnitude is `amax`.
__device__ __forceinline__ float mxfp8_value(float v, float amax) {
    const uint32_t bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    uint32_t e8m0 = exponent + ((mantissa != 0u && (exponent != 0u || mantissa > 0x400000u)) ? 1u : 0u);
    if (e8m0 > 254u) {
        e8m0 = 254u;
    }
    if (e8m0 == 0u) {
        return 0.0f;
    }
    // Scale by 2^-shift and back, shift = e8m0 - 127 in [-126, 127]. Both products
    // are correctly rounded, as ldexpf is; 2^-127 is the one subnormal factor.
    const float down = __uint_as_float(e8m0 == 254u ? 0x00400000u : (254u - e8m0) << 23);
    const float up = __uint_as_float(e8m0 << 23);
    return __fmul_rn(round_e4m3(__fmul_rn(v, down)), up);
}

constexpr uint32_t kNoPair = 0xFFFFFFFFu;
constexpr uint32_t kLanes = 16u;     // threads per output row
constexpr uint32_t kBlockRows = 32u; // rows per 512-thread block: one MXFP8 block of outputs

// One lane's part of sum_c W[row][c] * x[p][c] for B inputs at once, then the
// row's total (every lane of the row returns it). The row's 16 lanes must be 16
// neighbouring threads of one warp, all running. `blocks` is a multiple of 4.
// Order: see the header of kernels/cpu/nemo_moe_cpu.c.
template <uint32_t B, typename X>
__device__ __forceinline__ void fp4_row_lane(const uint8_t* wr, const uint8_t* sr, uint32_t blocks, uint32_t lane,
                                             X xat, float* out) {
    float acc[4][B];
    for (uint32_t g = 0; g < 4u; ++g) {
        for (uint32_t p = 0; p < B; ++p) {
            acc[g][p] = 0.0f;
        }
    }
    // The weight bytes and scales of four blocks are loaded one round before they
    // are used, so that the loads are in flight during the arithmetic. The scale
    // rows are 4-byte aligned.
    const uint8_t* wp = wr + lane;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(sr);
    uint32_t col = 2u * lane;
    uint32_t wnext[4];
#pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
        wnext[g] = wp[g * 16u];
    }
    uint32_t snext = sp[0];
    for (uint32_t b = 0; b < blocks; b += 4u) {
        uint32_t wcur[4];
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
            wcur[g] = wnext[g];
        }
        const uint32_t scur = snext;
        if (b + 4u < blocks) {
            wp += 64;
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                wnext[g] = wp[g * 16u];
            }
            snext = sp[b / 4u + 1u];
        }
#pragma unroll
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t byte = wcur[g];
            const float s = fp4_block_scale((scur >> (8u * g)) & 255u);
            const float wlo = __fmul_rn(fp4_x2(byte & 15u), s);
            const float whi = __fmul_rn(fp4_x2(byte >> 4), s);
            // Per input: the odd column, then the even one. Written as two passes
            // so that the two updates of one accumulator are not back to back.
            float2 xv[B];
#pragma unroll
            for (uint32_t p = 0; p < B; ++p) {
                xv[p] = xat(p, col + g * 32u);
            }
#pragma unroll
            for (uint32_t p = 0; p < B; ++p) {
                acc[g][p] = fmaf(whi, xv[p].y, acc[g][p]);
            }
#pragma unroll
            for (uint32_t p = 0; p < B; ++p) {
                acc[g][p] = fmaf(wlo, xv[p].x, acc[g][p]);
            }
        }
        col += 128u;
    }
    for (uint32_t p = 0; p < B; ++p) {
        float t = __fadd_rn(__fadd_rn(acc[0][p], acc[1][p]), __fadd_rn(acc[2][p], acc[3][p]));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 8));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 4));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 2));
        t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 1));
        out[p] = t;
    }
}

// First half of a routed expert for up to B (token, expert) pairs of one record:
// hid[pair][row] = aq(act(W1 x[token of pair])), act and the MXFP8 quantisation
// `aq` (mode bit 1) as the CPU kernel. `pair[i]` is token * top_k + j, or kNoPair.
// A block does 32 rows (one quantisation block), 16 lanes each: with 512 threads
// in one pass, with 256 in two.
template <uint32_t B>
__device__ __forceinline__ void exp_w1_block(const uint8_t* rec, const uint16_t* x, uint16_t* hid, const uint32_t* pair,
                                             uint32_t top_k, uint32_t latent, uint32_t hidden, uint32_t mode,
                                             float (*xs)[768], float (*rowv)[kBlockRows]) {
    for (uint32_t i = 0; i < B; ++i) {
        // Unused inputs of a short batch compute on zeros and are not stored.
        const uint16_t* xr = pair[i] != kNoPair ? x + static_cast<size_t>(pair[i] / top_k) * latent : nullptr;
        for (uint32_t col = threadIdx.x; col < latent; col += blockDim.x) {
            xs[i][col] = xr != nullptr ? bf2f(xr[col]) : 0.0f;
        }
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x % kLanes;
    const uint32_t rows = blockDim.x / kLanes; // rows per pass: 32 (one pass) or 16 (two)
    uint32_t mine = pair[0];
#pragma unroll
    for (uint32_t p = 1; p < B; ++p) {
        mine = lane == p ? pair[p] : mine;
    }
    // Lane p of a row finishes input p (B <= 16), so that the warp's threads
    // share this work instead of one of them doing all of it.
    float v[2] = {0.0f, 0.0f};
    for (uint32_t pass = 0; pass * rows < kBlockRows; ++pass) {
        const uint32_t r = pass * rows + threadIdx.x / kLanes;
        const uint32_t row = blockIdx.x * kBlockRows + r;
        const uint8_t* wr = rec + static_cast<size_t>(row) * (latent / 2u);
        const uint8_t* sr =
            rec + static_cast<size_t>(hidden) * (latent / 2u) + static_cast<size_t>(row) * (latent / 32u);
        float h[B];
        fp4_row_lane<B>(
            wr, sr, latent / 32u, lane,
            [&](uint32_t p, uint32_t col) { return *reinterpret_cast<const float2*>(&xs[p][col]); }, h);
        float hv = h[0];
#pragma unroll
        for (uint32_t p = 1; p < B; ++p) {
            hv = lane == p ? h[p] : hv;
        }
        if (lane < B) {
            v[pass] = expert_act(hv);
            rowv[lane][r] = v[pass];
        }
    }
    __syncthreads();
    if ((mode & 2u) != 0u) {
        // The largest of each input's 32 values, by the first warp, into rowv[B].
        if (threadIdx.x < 32u) {
#pragma unroll
            for (uint32_t p = 0; p < B; ++p) {
                float m = rowv[p][threadIdx.x];
                for (int o = 16; o > 0; o >>= 1) {
                    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
                }
                if (threadIdx.x == 0u) {
                    rowv[B][p] = m;
                }
            }
        }
        __syncthreads();
    }
    if (lane < B && mine != kNoPair) {
        for (uint32_t pass = 0; pass * rows < kBlockRows; ++pass) {
            const uint32_t row = blockIdx.x * kBlockRows + pass * rows + threadIdx.x / kLanes;
            const float q = (mode & 2u) != 0u ? mxfp8_value(v[pass], rowv[B][lane]) : v[pass];
            hid[static_cast<size_t>(mine) * hidden + row] = f2bf(q);
        }
    }
}

// Second half for the same pairs: ypair[pair][row] = W2 hid[pair] (F32, unweighted).
// A block of 512 or 256 threads does 32 or 16 output rows, 16 lanes each.
template <uint32_t B>
__device__ __forceinline__ void exp_w2_block(const uint8_t* rec, const uint16_t* hid, float* ypair,
                                             const uint32_t* pair, uint32_t latent, uint32_t hidden,
                                             uint16_t (*hs)[4096]) {
    for (uint32_t i = 0; i < B; ++i) {
        const uint16_t* hr = pair[i] != kNoPair ? hid + static_cast<size_t>(pair[i]) * hidden : nullptr;
        for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
            hs[i][col] = hr != nullptr ? hr[col] : uint16_t{0};
        }
    }
    __syncthreads();
    const uint32_t lane = threadIdx.x % kLanes;
    const uint32_t row = blockIdx.x * (blockDim.x / kLanes) + threadIdx.x / kLanes;
    const size_t w2_off = static_cast<size_t>(hidden) * (latent / 2u) + static_cast<size_t>(hidden) * (latent / 32u);
    const uint8_t* wr = rec + w2_off + static_cast<size_t>(row) * (hidden / 2u);
    const uint8_t* sr =
        rec + w2_off + static_cast<size_t>(latent) * (hidden / 2u) + static_cast<size_t>(row) * (hidden / 32u);
    float y[B];
    fp4_row_lane<B>(
        wr, sr, hidden / 32u, lane,
        [&](uint32_t p, uint32_t col) {
            // Two neighbouring BF16 values in one load: the even column is the low half.
            const uint32_t v = *reinterpret_cast<const uint32_t*>(&hs[p][col]);
            return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
        },
        y);
    float yv = y[0];
    uint32_t mine = pair[0];
#pragma unroll
    for (uint32_t p = 1; p < B; ++p) {
        yv = lane == p ? y[p] : yv;
        mine = lane == p ? pair[p] : mine;
    }
    if (lane < B && mine != kNoPair) {
        ypair[static_cast<size_t>(mine) * latent + row] = yv;
    }
    __syncthreads();
}

// ---- dense weights stored as one byte each ------------------------------
//
// W[r][c] = value(code[r][c]) * 2^(exp[r][c / 32] - 127), exp 0 meaning a zero
// block. `value` is an E4M3 number (mode 0: the layers the reference serves in
// FP8, exactly) or a signed 8-bit integer (mode 1). Either way a weight has at
// most 7 significant bits, so its BF16 form is exact too.

__device__ __forceinline__ float q8_value(uint32_t code, uint32_t mode) {
    if (mode != 0u) {
        return static_cast<float>(static_cast<int>(static_cast<int8_t>(code)));
    }
    const uint32_t e = (code >> 3) & 15u;
    const uint32_t m = code & 7u;
    // Normal: (8 + m) * 2^(e - 10); subnormal: m * 2^-9.
    const float mag = e != 0u ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0x1p-9f;
    return (code & 128u) != 0u ? -mag : mag;
}

__device__ __forceinline__ float q8_scale(uint32_t exp_code) {
    return __uint_as_float(exp_code << 23);
}

// The four BF16 values of a 64-bit load, as floats.
__device__ __forceinline__ float4 bf4(uint2 w) {
    return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000u), __uint_as_float(w.y << 16),
                       __uint_as_float(w.y & 0xFFFF0000u));
}

// Cached rows token `tok` attends: the first `n` (returns nullptr), or the ones the indexer picked.
__device__ __forceinline__ const int32_t* dsa_rows(const int32_t* position, const int32_t* sel, uint32_t tok,
                                                   uint32_t max_ctx, uint32_t topk, uint32_t* n) {
    uint32_t c = static_cast<uint32_t>(position[tok]) + 1u;
    c = c > max_ctx ? max_ctx : c;
    const int32_t* rows = c > topk ? sel + static_cast<size_t>(tok) * topk : nullptr;
    *n = c > topk ? topk : c;
    return rows;
}

// The E4M3 code of a value that is one (|v| <= 448): sign, exponent, mantissa.
// Inverse of q8_value(code, 0), negative zero included.
__device__ __forceinline__ uint32_t e4m3_code(float v) {
    const uint32_t s = (__float_as_uint(v) >> 24) & 128u;
    const float a = fabsf(v);
    if (a < 0x1p-6f) {
        return s | static_cast<uint32_t>(a * 512.0f); // subnormal: m * 2^-9
    }
    const uint32_t u = __float_as_uint(a);
    return s | (((u >> 23) - 120u) << 3) | ((u >> 20) & 7u);
}

// Two E4M3 codes (low byte first) as floats; exact.
__device__ __forceinline__ float2 e4m3x2(uint32_t two) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<unsigned short>(two & 0xFFFFu)));
    float a, b;
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(static_cast<unsigned short>(h2 & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(static_cast<unsigned short>(h2 >> 16)));
    return make_float2(a, b);
#else
    return make_float2(q8_value(two & 255u, 0u), q8_value((two >> 8) & 255u, 0u));
#endif
}

// A cached K or V row of 256 values. In BF16, or as the bytes of the
// reference's FP8 cache row: 256 E4M3 codes, then the exponent byte of the
// power-of-two scale of each 128 values (14 bytes of padding). A value read
// from bytes is bf16(code * scale), the very number the BF16 form stores, so
// either form gives the attention kernels the same bits.
constexpr uint32_t kKvDim = 256u;
constexpr uint32_t kKvRowBytes = kKvDim + 16u;

template <bool kBytes> struct KvRow;

template <> struct KvRow<false> {
    const uint16_t* p;
    __device__ __forceinline__ KvRow(const void* cache, uint32_t row)
        : p(static_cast<const uint16_t*>(cache) + static_cast<size_t>(row) * kKvDim) {}
    __device__ __forceinline__ float4 get4(uint32_t c) const { return bf4(*reinterpret_cast<const uint2*>(p + c)); }
};

template <> struct KvRow<true> {
    const uint8_t* p;
    uint32_t e0, e1;
    __device__ __forceinline__ KvRow(const void* cache, uint32_t row)
        : p(static_cast<const uint8_t*>(cache) + static_cast<size_t>(row) * kKvRowBytes), e0(p[kKvDim]),
          e1(p[kKvDim + 1u]) {}
    __device__ __forceinline__ float4 get4(uint32_t c) const {
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(p + c);
        const uint32_t e = c < 128u ? e0 : e1;
        const float s = __uint_as_float(e << 23);
        const float2 a = e4m3x2(codes);
        const float2 b = e4m3x2(codes >> 16);
        float4 v = make_float4(a.x * s, a.y * s, b.x * s, b.y * s);
        if (e < 10u) { // products below the normal range: round as the BF16 store did
            v = make_float4(round_bf(v.x), round_bf(v.y), round_bf(v.z), round_bf(v.w));
        }
        return v;
    }
};

// ---- Routed experts of a prompt chunk ------------------------------------
//
// A chunk evaluates an expert for many tokens, as a matrix product: a block of
// 256 threads computes 256 output rows for up to 64 pairs of one expert. The
// MXFP4 weights of 32 columns at a time are unpacked to F32 in shared memory,
// the 64 inputs of those columns beside them; each thread then owns 8 rows by 8
// pairs of accumulators. Sums run in column order. The order differs from the
// decode kernels' (above), so a pair's last bits do too.

constexpr uint32_t kTileRows = 256u; // output rows per block
constexpr uint32_t kTilePairs = 64u; // pairs of one expert per block
constexpr uint32_t kTileCols = 32u;  // input columns unpacked at a time: one MXFP4 scale block

// Magnitude bits of an FP4 E2M1 nibble at the exponent/mantissa position of a
// float: value * 2^-126 (subnormal for codes 0 and 1), sign included.
__device__ __forceinline__ float fp4_tiny(uint32_t nib) {
    return __uint_as_float(((nib & 7u) << 22) | ((nib & 8u) << 28));
}

// One m16n8k16 tensor-core product: c += a b, BF16 inputs, F32 sums.
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr uint32_t kTileStride = kTileCols + 8u; // BF16 values per shared row: 32 columns and padding

// acc[m][t][r]: sums over the columns of W[row] * in[pair] on the tensor cores, for
// the warp's 32 rows (m = 16-row half) and the block's pairs (t = group of 8):
// rows warp * 32 + m * 16 + lane / 4 (+ 8 for r >= 2), pair t * 8 + (lane % 4) * 2 + r % 2.
// Weights (FP4 times a power of two) and inputs are exact in BF16; the products are
// exact and summed in F32, in the tensor cores' order.
// `w`, `s`: packed weights and scales; `in`: one row per token (`top_k` pairs a
// token) if kByToken, else one per pair in the order of the batch. With kCols the
// weights lie by columns of `rows` (see nemo_exp_w2_cols_one).
template <bool kByToken, bool kCols>
__device__ __forceinline__ void exp_tile(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t cols,
                                         const uint16_t* in, const int32_t* pairs, uint32_t n, uint32_t top_k,
                                         uint16_t (*ws)[kTileStride], uint16_t (*xs)[kTileStride], float (*acc)[8][4]) {
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x * kTileRows + tid;
    const uint8_t* wr = w + static_cast<size_t>(row) * (cols / 2u);
    const uint8_t* sr = s + static_cast<size_t>(row) * (cols / 32u);
    const uint32_t xp = tid / 4u;
    const uint32_t xk = (tid % 4u) * 8u;
    const uint16_t* xr = nullptr;
    if (xp < n) {
        xr = in + static_cast<size_t>(kByToken ? static_cast<uint32_t>(pairs[xp]) / top_k : xp) * cols + xk;
    }
    const uint32_t lane = tid % 32u;
    const uint32_t grp = tid / 32u;
    const uint32_t g = lane / 4u;
    const uint32_t q2 = (lane % 4u) * 2u;
    const uint32_t groups = n < kTilePairs ? (n + 7u) / 8u : 8u;
#pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
#pragma unroll
        for (uint32_t p = 0; p < 8u; ++p) {
            acc[m][p][0] = acc[m][p][1] = acc[m][p][2] = acc[m][p][3] = 0.0f;
        }
    }
    if (xr == nullptr) {
        *reinterpret_cast<uint4*>(&xs[xp][xk]) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (uint32_t c = 0; c < cols; c += kTileCols) {
        // 32 weights a thread: of its row, or of 32 rows in one of the columns.
        const uint4 v = *reinterpret_cast<const uint4*>(kCols ? w + static_cast<size_t>(c + lane) * (rows / 2u) +
                                                                    (blockIdx.x * kTileRows + grp * 32u) / 2u
                                                              : wr + c / 2u);
        const float sc = kCols ? 0.0f : fp4_block_scale(sr[c / 32u]) * 2.0f;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (xr != nullptr) {
            xv = *reinterpret_cast<const uint4*>(xr + c);
        }
        const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
        uint32_t packed[16];
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            uint2 sv = make_uint2(0u, 0u);
            if (kCols) {
                sv = *reinterpret_cast<const uint2*>(s + static_cast<size_t>(c / 32u) * rows + blockIdx.x * kTileRows +
                                                     grp * 32u + q * 8u);
            }
#pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const float wt = fp4_tiny(vv[q] >> (4u * i)) * 0x1p126f;
                if (kCols) {
                    const uint32_t e = ((i < 4u ? sv.x : sv.y) >> (8u * (i % 4u))) & 255u;
                    ws[grp * 32u + q * 8u + i][lane] =
                        static_cast<uint16_t>(__float_as_uint(wt * (fp4_block_scale(e) * 2.0f)) >> 16);
                } else {
                    const uint32_t h = __float_as_uint(wt * sc) >> 16; // exact: at most two significant bits
                    packed[q * 4u + i / 2u] = (i % 2u) == 0u ? h : packed[q * 4u + i / 2u] | (h << 16);
                }
            }
        }
        if (!kCols) {
            uint4* dst = reinterpret_cast<uint4*>(&ws[tid][0]);
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                dst[q] = make_uint4(packed[4u * q], packed[4u * q + 1u], packed[4u * q + 2u], packed[4u * q + 3u]);
            }
        }
        if (xr != nullptr) {
            *reinterpret_cast<uint4*>(&xs[xp][xk]) = xv;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t k = 0; k < kTileCols; k += 16u) {
            uint32_t a[2][4];
#pragma unroll
            for (uint32_t m = 0; m < 2u; ++m) {
                const uint32_t r0 = grp * 32u + m * 16u + g;
                a[m][0] = *reinterpret_cast<const uint32_t*>(&ws[r0][k + q2]);
                a[m][1] = *reinterpret_cast<const uint32_t*>(&ws[r0 + 8u][k + q2]);
                a[m][2] = *reinterpret_cast<const uint32_t*>(&ws[r0][k + q2 + 8u]);
                a[m][3] = *reinterpret_cast<const uint32_t*>(&ws[r0 + 8u][k + q2 + 8u]);
            }
#pragma unroll
            for (uint32_t p = 0; p < 8u; ++p) {
                if (p < groups) {
                    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&xs[p * 8u + g][k + q2]),
                                           *reinterpret_cast<const uint32_t*>(&xs[p * 8u + g][k + q2 + 8u])};
                    mma_bf16(acc[0][p], a[0], b);
                    mma_bf16(acc[1][p], a[1], b);
                }
            }
        }
        __syncthreads();
    }
}

// Body of nemo_exp_w2 and nemo_exp_w2_cols.
template <bool kCols>
__device__ __forceinline__ void exp_w2_batch(const uint8_t* pool, const int32_t* order, const int32_t* batch,
                                             const uint16_t* hid, float* ypair, uint32_t latent, uint32_t hidden,
                                             uint32_t rec_bytes, uint16_t (*ws)[kTileStride],
                                             uint16_t (*xs)[kTileStride]) {
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    const uint8_t* w2 = pool + static_cast<size_t>(b[0]) * rec_bytes + static_cast<size_t>(hidden) * (latent / 2u) +
                        static_cast<size_t>(hidden) * (latent / 32u);
    float acc[2][8][4];
    exp_tile<false, kCols>(w2, w2 + static_cast<size_t>(latent) * (hidden / 2u), latent, hidden,
                           hid + static_cast<size_t>(b[3]) * hidden, pairs, n, 1u, ws, xs, acc);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x * kTileRows + (threadIdx.x / 32u) * 32u + lane / 4u;
#pragma unroll
    for (uint32_t p = 0; p < 8u; ++p) {
#pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t j = p * 8u + (lane % 4u) * 2u + e;
            if (j < n) {
                float* out = ypair + static_cast<size_t>(pairs[j]) * latent + row;
                out[0] = acc[0][p][e];
                out[8] = acc[0][p][2u + e];
                out[16] = acc[1][p][e];
                out[24] = acc[1][p][2u + e];
            }
        }
    }
}

// The expert pool is up to three buffers: `base` with the first `base_slots`
// records, then `scratch[0]` and `scratch[1]` with 512 each, which a prompt chunk
// borrows for the records of a layer (the runtime tracks conflicts per buffer).
constexpr uint32_t kScratchSlots = 512u;

__device__ __forceinline__ uint8_t* pool_record(uint8_t* base, uint8_t* scratch0, uint8_t* scratch1,
                                                uint32_t base_slots, uint32_t slot, uint32_t rec_bytes) {
    if (slot < base_slots) {
        return base + static_cast<size_t>(slot) * rec_bytes;
    }
    const uint32_t s = slot - base_slots;
    return (s < kScratchSlots ? scratch0 : scratch1) + static_cast<size_t>(s % kScratchSlots) * rec_bytes;
}

// Copy 16 bytes a thread from pinned host memory (through UVA) to VRAM.
__device__ __forceinline__ void copy_record_part(const uint8_t* src, uint8_t* dst, uint32_t rec_bytes) {
    const size_t off = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16u;
    if (off >= rec_bytes) {
        return;
    }
    const uint64_t* s64 = reinterpret_cast<const uint64_t*>(src + off);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(dst + off);
    const uint64_t a = s64[0];
    const uint64_t b = s64[1];
    d64[0] = a;
    d64[1] = b;
}

// Host address of record `r` of a layer whose first `split_records` records are
// in `host_a` and the rest in `host_b`.
__device__ __forceinline__ const uint8_t* host_record(const uint8_t* host_a, const uint8_t* host_b,
                                                      uint32_t split_records, uint32_t r, uint32_t rec_bytes) {
    return r < split_records ? host_a + static_cast<size_t>(r) * rec_bytes
                             : host_b + static_cast<size_t>(r - split_records) * rec_bytes;
}

// Sum over the block of one float per thread. blockDim.x must be a power of two <= 1024.
__device__ float block_sum(float v, float* smem) {
    const uint32_t tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

__device__ float block_max(float v, float* smem) {
    const uint32_t tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    float r = smem[0];
    __syncthreads();
    return r;
}

} // namespace

// One lane's part of `words` groups of 8 columns of a row of W against B inputs
// (see nemo_q8_gemm), added to `acc`. The sums of an input do not depend on B,
// nor on how the columns are cut into calls of a multiple of 32 groups.
template <uint32_t B>
__device__ __forceinline__ void q8_gemm_rows(const uint64_t* cw, const uint8_t* er, const float* lut,
                                             const uint16_t* xs, uint32_t words, uint32_t lane, float* acc) {
    uint64_t vnext = lane < words ? cw[lane] : 0u;
    uint32_t enext = lane < words ? er[lane / 4u] : 0u;
    for (uint32_t w = lane; w < words; w += 32u) {
        const uint64_t v = vnext;
        const float s = q8_scale(enext);
        if (w + 32u < words) {
            vnext = cw[w + 32u];
            enext = er[(w + 32u) / 4u];
        }
        float wv[8];
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            wv[i] = lut[static_cast<uint32_t>(v >> (8u * i)) & 255u];
        }
#pragma unroll
        for (uint32_t b = 0; b < B; ++b) {
            const uint4 x = *reinterpret_cast<const uint4*>(xs + (static_cast<size_t>(b) * words + w) * 8u);
            const float4 lo = bf4(make_uint2(x.x, x.y));
            const float4 hi = bf4(make_uint2(x.z, x.w));
            float part = __fmul_rn(wv[0], lo.x);
            part = fmaf(wv[1], lo.y, part);
            part = fmaf(wv[2], lo.z, part);
            part = fmaf(wv[3], lo.w, part);
            part = fmaf(wv[4], hi.x, part);
            part = fmaf(wv[5], hi.y, part);
            part = fmaf(wv[6], hi.z, part);
            part = fmaf(wv[7], hi.w, part);
            acc[b] = fmaf(part, s, acc[b]);
        }
    }
}

// ---- bodies shared by kernels of the recurrent mixer ---------------------

constexpr uint32_t kConvTokens = 64u; // tokens per block of the causal conv

// Input `back` (1..3) places before token `t` of the chunk.
__device__ __forceinline__ uint16_t conv_past(const uint16_t* mixed, const uint16_t* state, uint32_t cdim,
                                              uint32_t in_stride, uint32_t c, uint32_t t, uint32_t back) {
    return t >= back ? mixed[static_cast<size_t>(t - back) * in_stride + c]
                     : state[static_cast<size_t>(3u + t - back) * cdim + c];
}

template <bool kKeep>
__device__ __forceinline__ void gdp_conv_block(const uint16_t* mixed, uint16_t* state, const uint16_t* conv_w,
                                               uint16_t* out, uint16_t* keep, uint32_t cdim, uint32_t in_stride,
                                               const int32_t* cu_seqlens) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    const uint32_t first = blockIdx.y * kConvTokens;
    if (c >= cdim || first >= n) {
        return;
    }
    const uint32_t last = first + kConvTokens < n ? first + kConvTokens : n;
    uint16_t s0 = conv_past(mixed, state, cdim, in_stride, c, first, 3u);
    uint16_t s1 = conv_past(mixed, state, cdim, in_stride, c, first, 2u);
    uint16_t s2 = conv_past(mixed, state, cdim, in_stride, c, first, 1u);
    const float w0 = bf2f(conv_w[c * 4u + 0u]);
    const float w1 = bf2f(conv_w[c * 4u + 1u]);
    const float w2 = bf2f(conv_w[c * 4u + 2u]);
    const float w3 = bf2f(conv_w[c * 4u + 3u]);
    if (kKeep) {
        keep[c] = s0;
        keep[cdim + c] = s1;
        keep[2u * cdim + c] = s2;
    }
    for (uint32_t t = first; t < last; ++t) {
        const uint16_t x = mixed[static_cast<size_t>(t) * in_stride + c];
        if (kKeep && t + 1u < last) {
            keep[(3u + t) * cdim + c] = x;
        }
        float y = w0 * bf2f(s0);
        y = fmaf(w1, bf2f(s1), y);
        y = fmaf(w2, bf2f(s2), y);
        y = fmaf(w3, bf2f(x), y);
        out[static_cast<size_t>(t) * cdim + c] = f2bf(siluf(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    if (gridDim.y == 1u) {
        state[c] = s0;
        state[cdim + c] = s1;
        state[2u * cdim + c] = s2;
    }
}

template <bool kKeep>
__device__ __forceinline__ void
gdp_recur_block(const uint16_t* conv_all, const uint16_t* db_all, const uint16_t* a_log, const uint16_t* dt_bias,
                float* h, float* keep, const uint16_t* gate_all, const uint16_t* onorm_w, uint16_t* out_all,
                uint32_t heads, uint32_t kd, uint32_t vd, uint32_t nh, float eps, uint32_t gate_stride,
                const int32_t* cu_seqlens, float* khat, float* smem) {
    const uint32_t hd = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t v = tid / 8u;
    const uint32_t seg = kd / 8u;
    const uint32_t k0 = (tid % 8u) * seg;
    const bool lead = (tid % 8u) == 0u;
    const uint32_t cdim = heads * kd + heads * nh * kd + heads * nh * vd;
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    float* hrow = h + (static_cast<size_t>(hd) * vd + v) * kd + k0;
    const float rate = expf(bf2f(a_log[hd]));
    float hl[16];
    for (uint32_t i = 0; i < seg; ++i) {
        hl[i] = hrow[i];
    }

    for (uint32_t tok = 0; tok < n; ++tok) {
        const uint16_t* conv = conv_all + static_cast<size_t>(tok) * cdim;
        const uint16_t* db = db_all + static_cast<size_t>(tok) * heads * (1u + nh);
        const uint16_t* q = conv + hd * kd;
        const uint16_t* k = conv + heads * kd + hd * nh * kd;
        const uint16_t* val = conv + heads * kd + heads * nh * kd + hd * nh * vd;

        const float xg = bf2f(db[hd]) + bf2f(dt_bias[hd]);
        const float softplus = xg <= 20.0f ? log1pf(expf(xg)) : xg;
        const float decay = expf(-rate * softplus);

        for (uint32_t j = 0; j < nh; ++j) {
            const float kv = tid < kd ? bf2f(k[j * kd + tid]) : 0.0f;
            const float inv = rsqrtf(block_sum(kv * kv, smem) + 1e-6f);
            if (tid < kd) {
                khat[tid] = kv * inv;
            }
            __syncthreads();
            const float beta = sigmoidf(bf2f(db[heads + hd * nh + j]));
            float dot = 0.0f;
            for (uint32_t i = 0; i < seg; ++i) {
                if (j == 0u) {
                    hl[i] *= decay;
                }
                dot = fmaf(hl[i], khat[k0 + i], dot);
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            const float vv = (bf2f(val[j * vd + v]) - dot) * beta;
            for (uint32_t i = 0; i < seg; ++i) {
                hl[i] = fmaf(vv, khat[k0 + i], hl[i]);
            }
            __syncthreads();
        }

        if (kKeep && tok + 1u < n) {
            float* kr = keep + ((static_cast<size_t>(tok) * heads + hd) * vd + v) * kd + k0;
            for (uint32_t i = 0; i < seg; ++i) {
                kr[i] = hl[i];
            }
        }

        // Read with the L2-normalised, scaled query.
        const float qv = tid < kd ? bf2f(q[tid]) : 0.0f;
        const float qinv = rsqrtf(block_sum(qv * qv, smem) + 1e-6f) * rsqrtf(static_cast<float>(kd));
        if (tid < kd) {
            khat[tid] = qv * qinv;
        }
        __syncthreads();
        float o = 0.0f;
        for (uint32_t i = 0; i < seg; ++i) {
            o = fmaf(hl[i], khat[k0 + i], o);
        }
        o += __shfl_xor_sync(0xFFFFFFFFu, o, 1);
        o += __shfl_xor_sync(0xFFFFFFFFu, o, 2);
        o += __shfl_xor_sync(0xFFFFFFFFu, o, 4);
        o = round_bf(o);
        o = round_bf(o * siluf(bf2f(gate_all[static_cast<size_t>(tok) * gate_stride + hd * vd + v])));
        const float var = block_sum(lead ? o * o : 0.0f, smem) / static_cast<float>(vd);
        if (lead) {
            out_all[static_cast<size_t>(tok) * heads * vd + hd * vd + v] =
                f2bf(o * rsqrtf(var + eps) * bf2f(onorm_w[hd * vd + v]));
        }
    }
    for (uint32_t i = 0; i < seg; ++i) {
        hrow[i] = hl[i];
    }
}

extern "C" {

// Zero `n` 32-bit words (state reset in the init program).
__global__ void nemo_zero_u32(uint32_t* dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = 0u;
    }
}

// Derive step: snap a BF16 weight to the FP8 values the reference serves,
// bf16(e4m3(w / scale) * scale), with one power-of-two scale per row per 32
// inputs. Exact in BF16 (4 significant bits times a power of two).
__global__ void nemo_fp8_round_w(uint16_t* w, const float* scale, uint32_t nblk) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) {
        return;
    }
    const float s = scale[b];
    if (s == 0.0f) {
        return;
    }
    uint16_t* p = w + static_cast<size_t>(b) * 32u;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i] = f2bf(round_e4m3(bf2f(p[i]) / s) * s);
    }
}

// streams[t][s][c] = embedding[token_t][c] for every residual stream. The
// embedding table lives in pinned host memory and is read through UVA.
__global__ void nemo_embed_wide(const int64_t* token_ids, const int32_t* cu_seqlens, const uint16_t* embed,
                                uint16_t* streams, uint32_t dim, uint32_t nres, uint32_t tokens, uint32_t max_ctx,
                                uint32_t seqs) {
    (void)max_ctx;
    (void)seqs;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) {
        return;
    }
    const uint32_t t = i / dim;
    const uint32_t c = i % dim;
    // Padding rows read row 0: their ids are not defined.
    const uint64_t id = t < static_cast<uint32_t>(cu_seqlens[1]) ? static_cast<uint64_t>(token_ids[t]) : 0ULL;
    const uint16_t v = embed[id * dim + c];
    uint16_t* dst = streams + static_cast<size_t>(t) * nres * dim + c;
    for (uint32_t r = 0; r < nres; ++r) {
        dst[r * dim] = v;
    }
}

// out = bf16(rmsnorm(bf16(sum_s bf16(sigmoid(logit_s)) * streams_s)) * weight).
// One block per token; blockDim.x a power of two.
__global__ void nemo_wide_read(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* weight,
                               uint16_t* out, uint32_t dim, uint32_t nres, float eps) {
    __shared__ float smem[1024];
    streams += static_cast<size_t>(blockIdx.x) * nres * dim;
    out += static_cast<size_t>(blockIdx.x) * dim;
    float factor[8];
    for (uint32_t s = 0; s < nres; ++s) {
        factor[s] = round_bf(sigmoidf(bf2f(read_logit[s])));
    }
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        float mix = 0.0f;
        for (uint32_t s = 0; s < nres; ++s) {
            mix = fmaf(factor[s], bf2f(streams[s * dim + c]), mix);
        }
        uint16_t m = f2bf(mix);
        out[c] = m;
        float mf = bf2f(m);
        sq = fmaf(mf, mf, sq);
    }
    float total = block_sum(sq, smem);
    float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[c] = f2bf(bf2f(out[c]) * inv * bf2f(weight[c]));
    }
}

// streams_s = bf16(streams_s * retention_s + (update + update2) * write_s), per token.
__global__ void nemo_wide_write(uint16_t* streams, const uint16_t* update, const uint16_t* update2,
                                const uint16_t* write_logit, const uint16_t* retention_logit, uint32_t dim,
                                uint32_t nres, float max_forget, uint32_t has_update2, uint32_t tokens) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * dim) {
        return;
    }
    const uint32_t t = i / dim;
    const uint32_t c = i % dim;
    float u = bf2f(update[i]);
    if (has_update2 != 0u) {
        u += bf2f(update2[i]);
    }
    uint16_t* st = streams + static_cast<size_t>(t) * nres * dim + c;
    for (uint32_t r = 0; r < nres; ++r) {
        const float wr = 2.0f * sigmoidf(bf2f(write_logit[r]));
        const float ret = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit[r]));
        st[r * dim] = f2bf(fmaf(u, wr, bf2f(st[r * dim]) * ret));
    }
}

// Per 32 values: optional act(v) = relu(clamp * tanh(v / clamp))^2 rounded to
// BF16, then optional MXFP8 dynamic quantisation (quantise and dequantise).
// mode bit 0: apply act; bit 1: apply quantisation. One thread per 32-block of
// the [tokens, width] input (width is a multiple of 32).
__global__ void nemo_act_quant(const uint16_t* in, uint16_t* out, uint32_t width, float clamp, uint32_t mode,
                               uint32_t tokens) {
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = static_cast<size_t>(blk) * 32u;
    if (base >= static_cast<size_t>(tokens) * width) {
        return;
    }
    float v[32];
    float amax = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        float x = bf2f(in[base + i]);
        if ((mode & 1u) != 0u) {
            float t = fmaxf(clamp * tanhf(x / clamp), 0.0f);
            x = round_bf(t * t);
        }
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    if ((mode & 2u) != 0u) {
        uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        uint32_t exponent = (bits >> 23) & 0xFFu;
        uint32_t mantissa = bits & 0x7FFFFFu;
        uint32_t e8m0 = exponent + ((mantissa != 0u && (exponent != 0u || mantissa > 0x400000u)) ? 1u : 0u);
        if (e8m0 > 254u) {
            e8m0 = 254u;
        }
        if (e8m0 == 0u) {
            for (uint32_t i = 0; i < 32u; ++i) {
                v[i] = 0.0f;
            }
        } else {
            const int shift = static_cast<int>(e8m0) - 127;
            for (uint32_t i = 0; i < 32u; ++i) {
                v[i] = ldexpf(round_e4m3(ldexpf(v[i], -shift)), shift);
            }
        }
    }
    for (uint32_t i = 0; i < 32u; ++i) {
        out[base + i] = f2bf(v[i]);
    }
}

// Depthwise causal conv (kernel 4) + SiLU over [q | k | v] for each real token
// of the chunk. A block does 256 columns of kConvTokens tokens. `state` holds the
// three inputs before the chunk, oldest first; a chunk of more than one block of
// tokens leaves its update to nemo_gdp_conv_state. `mixed` rows are `in_stride`
// wide. Grid: [ceil(cdim / 256), ceil(tokens / kConvTokens)].

__global__ void nemo_gdp_conv(const uint16_t* mixed, uint16_t* state, const uint16_t* conv_w, uint16_t* out,
                              uint32_t cdim, uint32_t in_stride, const int32_t* cu_seqlens) {
    gdp_conv_block<false>(mixed, state, conv_w, out, nullptr, cdim, in_stride, cu_seqlens);
}

// The same for the few tokens of a speculative step. `keep` gets what
// nemo_spec_rollback needs to take tokens back: the state before the step, then
// the inputs of all its tokens but the last, [3 + tokens - 1, cdim].
__global__ void nemo_gdp_conv_keep(const uint16_t* mixed, uint16_t* state, const uint16_t* conv_w, uint16_t* out,
                                   uint16_t* keep, uint32_t cdim, uint32_t in_stride, const int32_t* cu_seqlens) {
    gdp_conv_block<true>(mixed, state, conv_w, out, keep, cdim, in_stride, cu_seqlens);
}

// The conv state after a chunk: its last three inputs.
__global__ void nemo_gdp_conv_state(const uint16_t* mixed, uint16_t* state, uint32_t cdim, uint32_t in_stride,
                                    const int32_t* cu_seqlens) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cdim) {
        return;
    }
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    const uint16_t s0 = conv_past(mixed, state, cdim, in_stride, c, n, 3u);
    const uint16_t s1 = conv_past(mixed, state, cdim, in_stride, c, n, 2u);
    const uint16_t s2 = conv_past(mixed, state, cdim, in_stride, c, n, 1u);
    state[c] = s0;
    state[cdim + c] = s1;
    state[2u * cdim + c] = s2;
}

// Gated DeltaProduct recurrence + gated group RMSNorm for a decode step, token
// by token over its real tokens. Grid: one block per head. Block: vd * 8 threads;
// row v of the head's state h[v][0..kd) is split over eight threads that keep
// their kd / 8 values in registers for the whole chunk (kd <= 128).
//   conv:   per token [q (heads*kd) | k (heads*nh*kd) | v (heads*nh*vd)] after conv+SiLU
//   db:     per token [decay (heads) | beta logits (heads*nh)]
//   gate:   per token `gate_stride` apart, heads*vd values
//   h:      F32 [heads][vd][kd]
__global__ void nemo_gdp_recur(const uint16_t* conv_all, const uint16_t* db_all, const uint16_t* a_log,
                               const uint16_t* dt_bias, float* h, const uint16_t* gate_all, const uint16_t* onorm_w,
                               uint16_t* out_all, uint32_t heads, uint32_t kd, uint32_t vd, uint32_t nh, float eps,
                               uint32_t gate_stride, const int32_t* cu_seqlens) {
    __shared__ float khat[128];
    __shared__ float smem[512];
    gdp_recur_block<false>(conv_all, db_all, a_log, dt_bias, h, nullptr, gate_all, onorm_w, out_all, heads, kd, vd, nh,
                           eps, gate_stride, cu_seqlens, khat, smem);
}

// The same for a speculative step; `keep` gets the state after each of its
// tokens but the last, [tokens - 1, heads, vd, kd].
__global__ void nemo_gdp_recur_keep(const uint16_t* conv_all, const uint16_t* db_all, const uint16_t* a_log,
                                    const uint16_t* dt_bias, float* h, float* keep, const uint16_t* gate_all,
                                    const uint16_t* onorm_w, uint16_t* out_all, uint32_t heads, uint32_t kd,
                                    uint32_t vd, uint32_t nh, float eps, uint32_t gate_stride,
                                    const int32_t* cu_seqlens) {
    __shared__ float khat[128];
    __shared__ float smem[512];
    gdp_recur_block<true>(conv_all, db_all, a_log, dt_bias, h, keep, gate_all, onorm_w, out_all, heads, kd, vd, nh, eps,
                          gate_stride, cu_seqlens, khat, smem);
}

// ---- the same recurrence for a prompt chunk, spread over the whole GPU -----

// Per (token, head) scalars of nemo_gdp_scan, 8 floats each:
// [decay, 3 x beta, 3 x 1/|k_j|, 1/(|q| sqrt(kd))]. One warp per (token, head).
__global__ void nemo_gdp_prep(const uint16_t* conv_all, const uint16_t* db_all, const uint16_t* a_log,
                              const uint16_t* dt_bias, float* prep, uint32_t heads, uint32_t kd, uint32_t vd,
                              uint32_t nh, const int32_t* cu_seqlens) {
    const uint32_t i = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    const uint32_t tok = i / heads;
    const uint32_t hd = i % heads;
    const uint32_t lane = threadIdx.x % 32u;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    const uint32_t cdim = heads * kd + heads * nh * kd + heads * nh * vd;
    const uint16_t* conv = conv_all + static_cast<size_t>(tok) * cdim;
    const uint16_t* db = db_all + static_cast<size_t>(tok) * heads * (1u + nh);
    const uint16_t* q = conv + hd * kd;
    const uint16_t* k = conv + heads * kd + hd * nh * kd;
    float out[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float rate = expf(bf2f(a_log[hd]));
    const float xg = bf2f(db[hd]) + bf2f(dt_bias[hd]);
    const float softplus = xg <= 20.0f ? log1pf(expf(xg)) : xg;
    out[0] = expf(-rate * softplus);
    for (uint32_t j = 0; j <= nh; ++j) {
        const uint16_t* src = j < nh ? k + j * kd : q;
        float sq = 0.0f;
        for (uint32_t c = lane; c < kd; c += 32u) {
            const float v = bf2f(src[c]);
            sq = fmaf(v, v, sq);
        }
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
        }
        const float inv = rsqrtf(sq + 1e-6f);
        if (j < nh) {
            out[1u + j] = sigmoidf(bf2f(db[heads + hd * nh + j]));
            out[4u + j] = inv;
        } else {
            out[7] = inv * rsqrtf(static_cast<float>(kd));
        }
    }
    if (lane < 8u) {
        prep[static_cast<size_t>(i) * 8u + lane] = out[lane];
    }
}

// Gated DeltaProduct recurrence, token by token over the real tokens of the
// chunk. Given a token's normalised keys the rows of a head's state evolve
// independently: eight lanes own one row h[head][v][0..kd), 16 values each, in
// registers for the whole chunk, and no barrier is needed. kd is 128.
// Grid: ceil(heads * vd / (blockDim.x / 8)); blockDim.x a multiple of 32.
//   gated:  per token heads * vd outputs, gate applied, not yet normalised
__global__ void nemo_gdp_scan(const uint16_t* conv_all, const float* prep, float* h, const uint16_t* gate_all,
                              uint16_t* gated, uint32_t heads, uint32_t kd, uint32_t vd, uint32_t nh,
                              uint32_t gate_stride, const int32_t* cu_seqlens) {
    constexpr uint32_t kSeg = 16u;
    constexpr uint32_t kAhead = 4u; // tokens between a prefetch and its use: a miss costs about 600 ns
    const uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) / 8u;
    const bool mine = r < heads * vd;
    const uint32_t row = mine ? r : 0u; // the last warp's spare rows repeat row 0 and store nothing
    const uint32_t hd = row / vd;
    const uint32_t v = row % vd;
    const uint32_t lane = threadIdx.x % 8u;
    const uint32_t k0 = lane * kSeg;
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    const uint32_t cdim = heads * kd + heads * nh * kd + heads * nh * vd;
    float* hrow = h + static_cast<size_t>(row) * kd + k0;
    float hl[kSeg];
#pragma unroll
    for (uint32_t i = 0; i < kSeg; ++i) {
        hl[i] = hrow[i];
    }
    const uint16_t* conv = conv_all;
    const uint16_t* gate = gate_all + row;
    const float* pr = prep + static_cast<size_t>(hd) * 8u;
    auto half = [](const uint4& w, uint32_t i) {
        const uint32_t u = i < 2u ? w.x : (i < 4u ? w.y : (i < 6u ? w.z : w.w));
        return __uint_as_float((i & 1u) != 0u ? (u & 0xFFFF0000u) : (u << 16));
    };
    for (uint32_t tok = 0; tok < n; ++tok) {
        const float4 p0 = reinterpret_cast<const float4*>(pr)[0];
        const float4 p1 = reinterpret_cast<const float4*>(pr)[1];
        const float beta[3] = {p0.y, p0.z, p0.w};
        const float inv[4] = {p1.x, p1.y, p1.z, p1.w};
        const uint16_t* val = conv + heads * kd + heads * nh * kd + hd * nh * vd + v;
        // j = 0..2: the keys; j = 3: the query.
        uint4 kw[4][2];
        float vs[3];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint16_t* k = j < 3u ? conv + heads * kd + (hd * nh + j) * kd + k0 : conv + hd * kd + k0;
            kw[j][0] = reinterpret_cast<const uint4*>(k)[0];
            kw[j][1] = reinterpret_cast<const uint4*>(k)[1];
            if (j < 3u) {
                vs[j] = bf2f(val[j * vd]);
            }
        }
        const float gv = bf2f(*gate);
        if (lane % 4u == 0u && tok + kAhead < n) {
            const uint16_t* cn = conv + static_cast<size_t>(kAhead) * cdim;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t* k = j < 3u ? cn + heads * kd + (hd * nh + j) * kd + k0 : cn + hd * kd + k0;
                asm volatile("prefetch.global.L1 [%0];" ::"l"(k));
                if (lane == 0u && j < 3u) {
                    asm volatile(
                        "prefetch.global.L1 [%0];" ::"l"(cn + heads * kd + heads * nh * kd + (hd * nh + j) * vd + v));
                }
            }
            if (lane == 0u) {
                asm volatile("prefetch.global.L1 [%0];" ::"l"(gate + static_cast<size_t>(kAhead) * gate_stride));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(pr + static_cast<size_t>(kAhead) * heads * 8u));
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kSeg; ++i) {
            hl[i] *= p0.x;
        }
        float o = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            // Four partial sums, so that no update waits for the one before it.
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t i = 0; i < kSeg; ++i) {
                part[i % 4u] = fmaf(hl[i], half(kw[j][i / 8u], i % 8u), part[i % 4u]);
            }
            float dot = (part[0] + part[1]) + (part[2] + part[3]);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            if (j < 3u) {
                const float vv = (vs[j] - dot * inv[j]) * beta[j] * inv[j];
#pragma unroll
                for (uint32_t i = 0; i < kSeg; ++i) {
                    hl[i] = fmaf(vv, half(kw[j][i / 8u], i % 8u), hl[i]);
                }
            } else {
                o = dot;
            }
        }
        if (lane == 0u && mine) {
            o = round_bf(o * inv[3]);
            gated[static_cast<size_t>(tok) * heads * vd + row] = f2bf(o * siluf(gv));
        }
        conv += cdim;
        gate += gate_stride;
        pr += static_cast<size_t>(heads) * 8u;
    }
    if (mine) {
#pragma unroll
        for (uint32_t i = 0; i < kSeg; ++i) {
            hrow[i] = hl[i];
        }
    }
}

// Group RMSNorm of the recurrence's gated output, one group of vd values per
// (token, head), in place. One warp per group; vd a multiple of 32.
__global__ void nemo_gdp_norm(uint16_t* o_all, const uint16_t* onorm_w, uint32_t heads, uint32_t vd, float eps,
                              const int32_t* cu_seqlens) {
    const uint32_t i = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    if (i >= static_cast<uint32_t>(cu_seqlens[1]) * heads) {
        return;
    }
    uint16_t* o = o_all + static_cast<size_t>(i) * vd;
    const uint16_t* w = onorm_w + static_cast<size_t>(i % heads) * vd;
    float sq = 0.0f;
    for (uint32_t c = lane; c < vd; c += 32u) {
        const float x = bf2f(o[c]);
        sq = fmaf(x, x, sq);
    }
    for (int s = 16; s > 0; s >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);
    }
    const float inv = rsqrtf(sq / static_cast<float>(vd) + eps);
    for (uint32_t c = lane; c < vd; c += 32u) {
        o[c] = f2bf(bf2f(o[c]) * inv * bf2f(w[c]));
    }
}
// Store each real token's K and V rows in the cache at its position, quantised
// as the reference's FP8 cache row does (one power-of-two scale per 128 values).
// One block per token; one thread per (K|V, group): 2 * hd / 128 groups.
// `kv` rows are `stride` apart.
__global__ void nemo_dsa_append(const uint16_t* kv, uint16_t* kcache, uint16_t* vcache, const int32_t* position,
                                uint32_t hd, uint32_t max_ctx, uint32_t fp8_kv, uint32_t stride,
                                const int32_t* cu_seqlens) {
    const uint32_t groups = hd / 128u;
    const uint32_t g = threadIdx.x;
    const uint32_t tok = blockIdx.x;
    if (g >= 2u * groups || tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    kv += static_cast<size_t>(tok) * stride;
    const uint32_t pos = static_cast<uint32_t>(position[tok]);
    if (pos >= max_ctx) {
        return;
    }
    const bool is_v = g >= groups;
    const uint32_t off = (is_v ? g - groups : g) * 128u;
    const uint16_t* src = kv + (is_v ? hd : 0u) + off;
    uint16_t* dst = (is_v ? vcache : kcache) + static_cast<size_t>(pos) * hd + off;
    if (fp8_kv == 0u) {
        for (uint32_t i = 0; i < 128u; ++i) {
            dst[i] = src[i];
        }
        return;
    }
    float amax = 0.0f;
    for (uint32_t i = 0; i < 128u; ++i) {
        amax = fmaxf(amax, fabsf(bf2f(src[i])));
    }
    uint32_t bits = (__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u;
    const float scale = __uint_as_float(bits);
    const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (uint32_t i = 0; i < 128u; ++i) {
        dst[i] = f2bf(round_e4m3(bf2f(src[i]) * inv) * scale);
    }
}

// The same into a cache of byte rows (see KvRow): always FP8.
__global__ void nemo_dsa_append8(const uint16_t* kv, uint8_t* kcache, uint8_t* vcache, const int32_t* position,
                                 uint32_t hd, uint32_t max_ctx, uint32_t stride, const int32_t* cu_seqlens) {
    const uint32_t groups = hd / 128u;
    const uint32_t g = threadIdx.x;
    const uint32_t tok = blockIdx.x;
    if (g >= 2u * groups || tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    kv += static_cast<size_t>(tok) * stride;
    const uint32_t pos = static_cast<uint32_t>(position[tok]);
    if (pos >= max_ctx) {
        return;
    }
    const bool is_v = g >= groups;
    const uint32_t grp = is_v ? g - groups : g;
    const uint16_t* src = kv + (is_v ? hd : 0u) + grp * 128u;
    uint8_t* row = (is_v ? vcache : kcache) + static_cast<size_t>(pos) * (hd + 16u);
    float amax = 0.0f;
    for (uint32_t i = 0; i < 128u; ++i) {
        amax = fmaxf(amax, fabsf(bf2f(src[i])));
    }
    const uint32_t bits = (__float_as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u;
    const float scale = __uint_as_float(bits);
    const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    for (uint32_t i = 0; i < 128u; ++i) {
        row[grp * 128u + i] = static_cast<uint8_t>(e4m3_code(round_e4m3(bf2f(src[i]) * inv)));
    }
    row[hd + grp] = static_cast<uint8_t>(bits >> 23);
}

// Multi-query attention of each real token of a chunk over its cached K/V rows
// (see dsa_rows). No positional encoding. 16 heads of 256. One block of 256
// threads per token: 512 rows at a time, their scores for all heads, then their
// values under a softmax whose maximum is updated as it goes:
//   o <- o * exp(m_old - m_new) + sum_row exp(score - m_new) * V[row]
// so that a K or V row is read once for the 16 heads. `q` rows are `q_stride` apart.
extern "C++" {
template <bool kBytes>
__device__ __forceinline__ void dsa_chunk(const uint16_t* q, const void* kcache, const void* vcache,
                                          const int32_t* position, uint16_t* out, uint32_t max_ctx, uint32_t q_stride,
                                          const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    constexpr uint32_t kHeads = 16u;
    constexpr uint32_t kDim = 256u;
    constexpr uint32_t kRows = 512u;
    __shared__ __align__(16) float prob[kRows][kHeads];
    __shared__ __align__(16) uint16_t qs[kHeads][kDim];
    __shared__ float red[8][kHeads];
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n;
    const int32_t* rows = dsa_rows(position, sel, tok, max_ctx, topk, &n);
    q += static_cast<size_t>(tok) * q_stride;
    for (uint32_t c = tid; c < kHeads * kDim; c += 256u) {
        qs[c / kDim][c % kDim] = q[c];
    }
    __syncthreads();
    const float scale = 0.0625f;          // 1 / sqrt(256)
    const uint32_t hg = (tid / 64u) * 4u; // this thread's four heads
    const uint32_t part = tid % 64u;      // its eight rows of each 512, then its four value columns
    float hmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float hsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][4] = {};
    for (uint32_t base = 0; base < n; base += kRows) {
        const uint32_t first = base + part * 8u;
        float lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (first < n) {
            float s[8][4];
            const KvRow<kBytes> kr[8] = {
#define NEMO_KR(r)                                                                                                     \
    KvRow<kBytes>(kcache, rows != nullptr ? static_cast<uint32_t>(rows[first + r < n ? first + r : first])             \
                                          : (first + r < n ? first + r : first))
                NEMO_KR(0), NEMO_KR(1), NEMO_KR(2), NEMO_KR(3), NEMO_KR(4),
                NEMO_KR(5), NEMO_KR(6), NEMO_KR(7)
#undef NEMO_KR
            };
#pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.0f;
            }
            for (uint32_t c = 0; c < kDim; c += 4u) {
                float4 kv[8];
#pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    kv[r] = kr[r].get4(c);
                }
#pragma unroll
                for (uint32_t h = 0; h < 4u; ++h) {
                    const float4 qv = bf4(*reinterpret_cast<const uint2*>(&qs[hg + h][c]));
#pragma unroll
                    for (uint32_t r = 0; r < 8u; ++r) {
                        s[r][h] = fmaf(qv.x, kv[r].x, s[r][h]);
                    }
#pragma unroll
                    for (uint32_t r = 0; r < 8u; ++r) {
                        s[r][h] = fmaf(qv.y, kv[r].y, s[r][h]);
                    }
#pragma unroll
                    for (uint32_t r = 0; r < 8u; ++r) {
                        s[r][h] = fmaf(qv.z, kv[r].z, s[r][h]);
                    }
#pragma unroll
                    for (uint32_t r = 0; r < 8u; ++r) {
                        s[r][h] = fmaf(qv.w, kv[r].w, s[r][h]);
                    }
                }
            }
#pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                if (first + r < n) {
#pragma unroll
                    for (uint32_t h = 0; h < 4u; ++h) {
                        s[r][h] *= scale;
                        prob[part * 8u + r][hg + h] = s[r][h];
                        lmax[h] = fmaxf(lmax[h], s[r][h]);
                    }
                }
            }
        }
        // The new maximum of each head: over the warp, then over the head group's two warps.
#pragma unroll
        for (uint32_t h = 0; h < 4u; ++h) {
            for (int d = 16; d > 0; d >>= 1) {
                lmax[h] = fmaxf(lmax[h], __shfl_xor_sync(0xFFFFFFFFu, lmax[h], d));
            }
            if (tid % 32u == 0u) {
                red[(tid / 32u) % 2u][hg + h] = lmax[h];
            }
        }
        __syncthreads();
        float lsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t h = 0; h < 4u; ++h) {
            const float m = fmaxf(hmax[h], fmaxf(red[0][hg + h], red[1][hg + h]));
            const float keep = base == 0u ? 0.0f : expf(hmax[h] - m);
            hmax[h] = m;
            hsum[h] *= keep;
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                o[h][d] *= keep;
            }
#pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                if (first + r < n) {
                    const float p = expf(prob[part * 8u + r][hg + h] - m);
                    prob[part * 8u + r][hg + h] = p;
                    lsum[h] += p;
                }
            }
            for (int d = 16; d > 0; d >>= 1) {
                lsum[h] += __shfl_xor_sync(0xFFFFFFFFu, lsum[h], d);
            }
        }
        __syncthreads();
        if (tid % 32u == 0u) {
#pragma unroll
            for (uint32_t h = 0; h < 4u; ++h) {
                red[(tid / 32u) % 2u][hg + h] = lsum[h];
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t h = 0; h < 4u; ++h) {
            hsum[h] += red[0][hg + h] + red[1][hg + h];
        }
        const uint32_t m = n - base < kRows ? n - base : kRows;
        for (uint32_t r = 0; r < m; ++r) {
            const uint32_t i = base + r;
            const uint32_t row = rows != nullptr ? static_cast<uint32_t>(rows[i]) : i;
            const float4 v = KvRow<kBytes>(vcache, row).get4(part * 4u);
            const float4 p = *reinterpret_cast<const float4*>(&prob[r][hg]);
            const float pv[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (uint32_t h = 0; h < 4u; ++h) {
                o[h][0] = fmaf(pv[h], v.x, o[h][0]);
                o[h][1] = fmaf(pv[h], v.y, o[h][1]);
                o[h][2] = fmaf(pv[h], v.z, o[h][2]);
                o[h][3] = fmaf(pv[h], v.w, o[h][3]);
            }
        }
        __syncthreads();
    }
    out += static_cast<size_t>(tok) * kHeads * kDim;
#pragma unroll
    for (uint32_t h = 0; h < 4u; ++h) {
        const float inv = 1.0f / hsum[h];
#pragma unroll
        for (uint32_t d = 0; d < 4u; ++d) {
            out[(hg + h) * kDim + part * 4u + d] = f2bf(o[h][d] * inv);
        }
    }
}
} // extern "C++"

__global__ void nemo_dsa_chunk(const uint16_t* q, const uint16_t* kcache, const uint16_t* vcache,
                               const int32_t* position, uint16_t* out, uint32_t max_ctx, uint32_t q_stride,
                               const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    dsa_chunk<false>(q, kcache, vcache, position, out, max_ctx, q_stride, cu_seqlens, sel, topk);
}

// The same over byte rows (see KvRow).
__global__ void nemo_dsa_chunk8(const uint16_t* q, const uint8_t* kcache, const uint8_t* vcache,
                                const int32_t* position, uint16_t* out, uint32_t max_ctx, uint32_t q_stride,
                                const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    dsa_chunk<true>(q, kcache, vcache, position, out, max_ctx, q_stride, cu_seqlens, sel, topk);
}

// The same attention for the few tokens of a decode step, spread over the GPU.
// First the scores: a thread per (row, four heads). Grid: [topk / 64, tokens]; 256 threads.
extern "C++" {
template <bool kBytes>
__device__ __forceinline__ void dsa_score1(const uint16_t* q, const void* kcache, const int32_t* position, float* score,
                                           uint32_t max_ctx, uint32_t q_stride, const int32_t* cu_seqlens,
                                           const int32_t* sel, uint32_t topk) {
    constexpr uint32_t kDim = 256u;
    __shared__ __align__(16) float qs[16][kDim];
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n;
    const int32_t* rows = dsa_rows(position, sel, tok, max_ctx, topk, &n);
    const uint32_t i = blockIdx.x * 64u + tid % 64u;
    if (blockIdx.x * 64u >= n) {
        return;
    }
    q += static_cast<size_t>(tok) * q_stride;
    for (uint32_t c = tid; c < 16u * kDim; c += 256u) {
        qs[c / kDim][c % kDim] = bf2f(q[c]) * 0.0625f;
    }
    __syncthreads();
    if (i >= n) {
        return;
    }
    const uint32_t hg = (tid / 64u) * 4u;
    const KvRow<kBytes> kr(kcache, rows != nullptr ? static_cast<uint32_t>(rows[i]) : i);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c = 0; c < kDim; c += 8u) {
        const float4 ka = kr.get4(c);
        const float4 kb = kr.get4(c + 4u);
#pragma unroll
        for (uint32_t h = 0; h < 4u; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&qs[hg + h][c]);
            const float4 qb = *reinterpret_cast<const float4*>(&qs[hg + h][c + 4u]);
            s[h] = fmaf(qa.x, ka.x, s[h]);
            s[h] = fmaf(qa.y, ka.y, s[h]);
            s[h] = fmaf(qa.z, ka.z, s[h]);
            s[h] = fmaf(qa.w, ka.w, s[h]);
            s[h] = fmaf(qb.x, kb.x, s[h]);
            s[h] = fmaf(qb.y, kb.y, s[h]);
            s[h] = fmaf(qb.z, kb.z, s[h]);
            s[h] = fmaf(qb.w, kb.w, s[h]);
        }
    }
    *reinterpret_cast<float4*>(score + (static_cast<size_t>(tok) * topk + i) * 16u + hg) =
        make_float4(s[0], s[1], s[2], s[3]);
}
} // extern "C++"

__global__ void nemo_dsa_score1(const uint16_t* q, const uint16_t* kcache, const int32_t* position, float* score,
                                uint32_t max_ctx, uint32_t q_stride, const int32_t* cu_seqlens, const int32_t* sel,
                                uint32_t topk) {
    dsa_score1<false>(q, kcache, position, score, max_ctx, q_stride, cu_seqlens, sel, topk);
}

__global__ void nemo_dsa_score1_8(const uint16_t* q, const uint8_t* kcache, const int32_t* position, float* score,
                                  uint32_t max_ctx, uint32_t q_stride, const int32_t* cu_seqlens, const int32_t* sel,
                                  uint32_t topk) {
    dsa_score1<true>(q, kcache, position, score, max_ctx, q_stride, cu_seqlens, sel, topk);
}

// Softmax of each head's scores over the rows, in place. Grid: [4, tokens]
// (four heads a block); 512 threads.
__global__ void nemo_dsa_soft1(float* score, const int32_t* position, uint32_t max_ctx, const int32_t* cu_seqlens,
                               uint32_t topk) {
    __shared__ float smem[512];
    const uint32_t tok = blockIdx.y;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n;
    dsa_rows(position, nullptr, tok, max_ctx, topk, &n);
    float4* s = reinterpret_cast<float4*>(score) + static_cast<size_t>(tok) * topk * 4u + blockIdx.x;
    float4 v[4];
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t r = j * 512u + threadIdx.x;
        if (r < n) {
            v[j] = s[r * 4u];
            m[0] = fmaxf(m[0], v[j].x);
            m[1] = fmaxf(m[1], v[j].y);
            m[2] = fmaxf(m[2], v[j].z);
            m[3] = fmaxf(m[3], v[j].w);
        }
    }
    float t[4];
#pragma unroll
    for (uint32_t h = 0; h < 4u; ++h) {
        m[h] = block_max(m[h], smem);
        t[h] = 0.0f;
    }
    for (uint32_t j = 0; j < 4u; ++j) {
        if (j * 512u + threadIdx.x < n) {
            v[j] = make_float4(expf(v[j].x - m[0]), expf(v[j].y - m[1]), expf(v[j].z - m[2]), expf(v[j].w - m[3]));
            t[0] += v[j].x;
            t[1] += v[j].y;
            t[2] += v[j].z;
            t[3] += v[j].w;
        }
    }
#pragma unroll
    for (uint32_t h = 0; h < 4u; ++h) {
        t[h] = 1.0f / block_sum(t[h], smem);
    }
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t r = j * 512u + threadIdx.x;
        if (r < n) {
            s[r * 4u] = make_float4(v[j].x * t[0], v[j].y * t[1], v[j].z * t[2], v[j].w * t[3]);
        }
    }
}

// Last the weighted values: a block does 32 of the 256 value columns for the 16
// heads, each of its 8 warps an eighth of the rows. Grid: [8, tokens]; 256 threads.
extern "C++" {
template <bool kBytes>
__device__ __forceinline__ void dsa_value1(const float* prob, const void* vcache, const int32_t* position,
                                           uint16_t* out, uint32_t max_ctx, const int32_t* cu_seqlens,
                                           const int32_t* sel, uint32_t topk) {
    constexpr uint32_t kDim = 256u;
    __shared__ __align__(16) float part[8][32][16];
    const uint32_t tok = blockIdx.y;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n;
    const int32_t* rows = dsa_rows(position, sel, tok, max_ctx, topk, &n);
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t seg = threadIdx.x / 32u;
    const uint32_t col = blockIdx.x * 32u + (lane % 8u) * 4u;
    const uint32_t hg = lane / 8u;
    const uint32_t step = topk / 8u;
    const uint32_t lo = seg * step;
    const uint32_t hi = lo + step < n ? lo + step : n;
    const float4* p = reinterpret_cast<const float4*>(prob) + static_cast<size_t>(tok) * topk * 4u + hg;
    float o[4][4] = {};
    for (uint32_t i = lo; i < hi; ++i) {
        const uint32_t row = rows != nullptr ? static_cast<uint32_t>(rows[i]) : i;
        const float4 v = KvRow<kBytes>(vcache, row).get4(col);
        const float4 w = p[i * 4u];
        const float pv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (uint32_t h = 0; h < 4u; ++h) {
            o[h][0] = fmaf(pv[h], v.x, o[h][0]);
            o[h][1] = fmaf(pv[h], v.y, o[h][1]);
            o[h][2] = fmaf(pv[h], v.z, o[h][2]);
            o[h][3] = fmaf(pv[h], v.w, o[h][3]);
        }
    }
    float* mine = part[seg][lane];
#pragma unroll
    for (uint32_t h = 0; h < 4u; ++h) {
        *reinterpret_cast<float4*>(mine + h * 4u) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
    }
    __syncthreads();
    // Every thread finishes 2 of the block's 512 sums.
    out += static_cast<size_t>(tok) * 16u * kDim;
    for (uint32_t i = threadIdx.x; i < 512u; i += 256u) {
        const uint32_t l = i / 16u;
        const uint32_t e = i % 16u;
        float a = 0.0f;
#pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            a += part[g][l][e];
        }
        out[((l / 8u) * 4u + e / 4u) * kDim + blockIdx.x * 32u + (l % 8u) * 4u + e % 4u] = f2bf(a);
    }
}
} // extern "C++"

__global__ void nemo_dsa_value1(const float* prob, const uint16_t* vcache, const int32_t* position, uint16_t* out,
                                uint32_t max_ctx, const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    dsa_value1<false>(prob, vcache, position, out, max_ctx, cu_seqlens, sel, topk);
}

__global__ void nemo_dsa_value1_8(const float* prob, const uint8_t* vcache, const int32_t* position, uint16_t* out,
                                  uint32_t max_ctx, const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    dsa_value1<true>(prob, vcache, position, out, max_ctx, cu_seqlens, sel, topk);
}

// out = bf16((x - mean) * rsqrt(var + eps) * weight + bias) per token, with
// `wb` = [weight | bias]. One block per token; blockDim.x a power of two.
__global__ void nemo_layernorm(const uint16_t* x, const uint16_t* wb, uint16_t* out, uint32_t dim, float eps) {
    __shared__ float smem[1024];
    x += static_cast<size_t>(blockIdx.x) * dim;
    out += static_cast<size_t>(blockIdx.x) * dim;
    float sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        sum += bf2f(x[c]);
    }
    const float mean = block_sum(sum, smem) / static_cast<float>(dim);
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = bf2f(x[c]) - mean;
        sq = fmaf(d, d, sq);
    }
    const float rstd = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[c] = f2bf(fmaf((bf2f(x[c]) - mean) * rstd, bf2f(wb[c]), bf2f(wb[dim + c])));
    }
}

// Sparse-attention index key of each real token: LayerNorm over the hd key
// values, rounded to BF16, then stored as the reference's FP8 index row (one
// power-of-two scale for the row). One block of hd (128) threads per token.
__global__ void nemo_idx_append(const uint16_t* kw, const uint16_t* norm_wb, uint8_t* icache, const int32_t* position,
                                uint32_t hd, uint32_t max_ctx, uint32_t stride, float eps, const int32_t* cu_seqlens) {
    __shared__ float smem[128];
    const uint32_t tok = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    const uint32_t pos = static_cast<uint32_t>(position[tok]);
    if (pos >= max_ctx) {
        return;
    }
    const float k = bf2f(kw[static_cast<size_t>(tok) * stride + d]);
    const float mean = block_sum(k, smem) / static_cast<float>(hd);
    const float var = block_sum((k - mean) * (k - mean), smem) / static_cast<float>(hd);
    const float normed = round_bf(fmaf((k - mean) * rsqrtf(var + eps), bf2f(norm_wb[d]), bf2f(norm_wb[hd + d])));
    const float scale = fp8_row_scale(block_max(fabsf(normed), smem));
    const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
    uint8_t* row = icache + static_cast<size_t>(pos) * (hd + 16u);
    row[d] = static_cast<uint8_t>(e4m3_code(round_e4m3(normed * inv)));
    if (d == 0u) {
        row[hd] = static_cast<uint8_t>(__float_as_uint(scale) >> 23);
    }
}

// Indexer scores of each real token against every cached key up to its own
// position, only when that is more than `topk` rows:
//   score[s] = sum_h w[h] / sqrt(heads * hd) * relu(fp8(q[h]) . key[s])
// with q quantised to FP8 per head. Grid: [ceil(max_ctx / 256), tokens], 256
// threads, one cached row each. `q` rows are heads * hd wide; the head weights
// are the last `heads` values of each `kw` row. A call does gridDim.y tokens of
// the chunk from `first_tok` on, and `score` has a row for each of those.
__global__ void nemo_idx_score(const uint16_t* q, const uint16_t* kw, const uint8_t* icache, const int32_t* position,
                               float* score, uint32_t heads, uint32_t hd, uint32_t topk, uint32_t max_ctx,
                               uint32_t kw_stride, const int32_t* cu_seqlens, uint32_t first_tok) {
    __shared__ float qs[1024];
    __shared__ float wh[8];
    const uint32_t tok = first_tok + blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n = static_cast<uint32_t>(position[tok]) + 1u;
    if (n > max_ctx) {
        n = max_ctx;
    }
    if (n <= topk || blockIdx.x * blockDim.x >= n) {
        return;
    }
    const uint32_t qdim = heads * hd;
    for (uint32_t c = tid; c < qdim; c += blockDim.x) {
        qs[c] = bf2f(q[static_cast<size_t>(tok) * qdim + c]);
    }
    __syncthreads();
    if (tid < heads) {
        float amax = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) {
            amax = fmaxf(amax, fabsf(qs[tid * hd + d]));
        }
        const float scale = fp8_row_scale(amax);
        const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
        for (uint32_t d = 0; d < hd; ++d) {
            qs[tid * hd + d] = round_e4m3(qs[tid * hd + d] * inv) * scale;
        }
        wh[tid] = bf2f(kw[static_cast<size_t>(tok) * kw_stride + hd + tid]) * rsqrtf(static_cast<float>(qdim));
    }
    __syncthreads();
    const uint32_t row = blockIdx.x * blockDim.x + tid;
    if (row >= n) {
        return;
    }
    // Eight key values at a time against every head; each head's sum runs in
    // dimension order, as the reference's does.
    // A key value is bf16(code * scale), as the reference's BF16 view of its FP8 row.
    const uint8_t* kr = icache + static_cast<size_t>(row) * (hd + 16u);
    const uint32_t ke = kr[hd];
    const float ks = __uint_as_float(ke << 23);
    float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t d = 0; d < hd; d += 8u) {
        const uint2 codes = *reinterpret_cast<const uint2*>(kr + d);
        float kv[8];
        for (uint32_t j = 0; j < 4u; ++j) {
            const float2 v = e4m3x2((j < 2u ? codes.x : codes.y) >> (16u * (j % 2u)));
            kv[2u * j] = ke < 10u ? round_bf(v.x * ks) : v.x * ks;
            kv[2u * j + 1u] = ke < 10u ? round_bf(v.y * ks) : v.y * ks;
        }
        for (uint32_t h = 0; h < heads; ++h) {
            const float* qh = qs + h * hd + d;
            float acc = dot[h];
            for (uint32_t j = 0; j < 8u; ++j) {
                acc = fmaf(qh[j], kv[j], acc);
            }
            dot[h] = acc;
        }
    }
    float total = 0.0f;
    for (uint32_t h = 0; h < heads; ++h) {
        total = fmaf(wh[h], fmaxf(dot[h], 0.0f), total);
    }
    score[static_cast<size_t>(blockIdx.y) * max_ctx + row] = total;
}

// One m16n8k16 tensor-core product with FP16 inputs and F32 sums.
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two E4M3 codes (low byte first) as an FP16 pair; exact.
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t two) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<unsigned short>(two & 0xFFFFu)));
    return h2;
#else
    const float2 v = e4m3x2(two);
    unsigned short lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(v.x));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(v.y));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

// nemo_idx_score for the tokens of a prompt chunk, on the tensor cores: each
// head's sum of q[h] . key over the FP8 codes (exact in FP16, as their products
// are) in F32, in the tensor cores' order, then scaled by the two powers of two,
// so the last bits may differ from nemo_idx_score's. 4 heads of 128 only.
// A block: 16 tokens x 128 cached rows; warp w takes tokens 4w..4w+3, its 16
// (token, head) rows one MMA tile. Grid: [ceil(max_ctx / 128), ceil(tokens of
// the pass / 16)]; 128 threads. Same arguments as nemo_idx_score.
constexpr uint32_t kIdxRowBytes = 128u + 16u; // a cached index row: 128 codes, the exponent byte, padding

__global__ void nemo_idx_score_tc(const uint16_t* q, const uint16_t* kw, const uint8_t* icache, const int32_t* position,
                                  float* score, uint32_t heads, uint32_t hd, uint32_t topk, uint32_t max_ctx,
                                  uint32_t kw_stride, const int32_t* cu_seqlens, uint32_t first_tok) {
    __shared__ __align__(16) uint8_t qc[64][kIdxRowBytes]; // row: token * 4 + head
    __shared__ __align__(16) uint8_t kc[128][kIdxRowBytes];
    __shared__ float qsc[16][4];
    __shared__ float whs[16][4];
    __shared__ float ksc[128];
    __shared__ uint32_t ntok[16]; // rows each token ranks, 0 if none
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % 32u;
    const uint32_t warp = tid / 32u;
    const uint32_t real = static_cast<uint32_t>(cu_seqlens[1]);
    const uint32_t tok0 = first_tok + blockIdx.y * 16u;
    const uint32_t key0 = blockIdx.x * 128u;
    if (heads != 4u || hd != 128u) {
        return;
    }
    if (tid < 16u) {
        uint32_t n = 0u;
        if (tok0 + tid < real) {
            n = static_cast<uint32_t>(position[tok0 + tid]) + 1u;
            n = n > max_ctx ? max_ctx : n;
            n = n > topk ? n : 0u;
        }
        ntok[tid] = n;
    }
    __syncthreads();
    uint32_t nmax = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        nmax = ntok[i] > nmax ? ntok[i] : nmax;
    }
    if (key0 >= nmax) {
        return;
    }
    // q of the warp's tokens, quantised per head as nemo_idx_score does, as codes.
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t tl = warp * 4u + r / 4u;
        const uint32_t h = r % 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ntok[tl] != 0u) {
            const uint2 w =
                *reinterpret_cast<const uint2*>(q + static_cast<size_t>(tok0 + tl) * 512u + h * 128u + lane * 4u);
            const float4 f = bf4(w);
            v[0] = f.x;
            v[1] = f.y;
            v[2] = f.z;
            v[3] = f.w;
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        for (int s = 16; s > 0; s >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
        }
        const float scale = fp8_row_scale(amax);
        const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
        uint32_t packed = 0u;
        for (uint32_t j = 0; j < 4u; ++j) {
            packed |= e4m3_code(round_e4m3(v[j] * inv)) << (8u * j);
        }
        *reinterpret_cast<uint32_t*>(&qc[tl * 4u + h][lane * 4u]) = packed;
        if (lane == 0u) {
            qsc[tl][h] = scale;
            whs[tl][h] =
                ntok[tl] != 0u ? bf2f(kw[static_cast<size_t>(tok0 + tl) * kw_stride + hd + h]) * rsqrtf(512.0f) : 0.0f;
        }
    }
    // The 128 cached rows: one contiguous run of the cache.
    const uint8_t* src = icache + static_cast<size_t>(key0) * kIdxRowBytes;
    uint8_t* dst = &kc[0][0];
    for (uint32_t i = tid; i < 128u * kIdxRowBytes / 16u; i += 128u) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (key0 + (i * 16u) / kIdxRowBytes < max_ctx) {
            v = *reinterpret_cast<const uint4*>(src + i * 16u);
        }
        *reinterpret_cast<uint4*>(dst + i * 16u) = v;
    }
    __syncthreads();
    ksc[tid] = __uint_as_float(static_cast<uint32_t>(kc[tid][128]) << 23);
    const uint32_t g = lane / 4u;
    const uint32_t q2 = (lane % 4u) * 2u;
    uint32_t a[8][4];
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t c = k * 16u + q2;
        a[k][0] = e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&qc[warp * 16u + g][c]));
        a[k][1] = e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&qc[warp * 16u + g + 8u][c]));
        a[k][2] = e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&qc[warp * 16u + g][c + 8u]));
        a[k][3] = e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&qc[warp * 16u + g + 8u][c + 8u]));
    }
    __syncthreads();
    const uint32_t myh = g % 4u;
    const uint32_t tb = g / 4u;
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t kb = half * 64u;
        if (key0 + kb >= nmax) {
            break;
        }
        float acc[8][4];
#pragma unroll
        for (uint32_t p = 0; p < 8u; ++p) {
            acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;
        }
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t c = k * 16u + q2;
#pragma unroll
            for (uint32_t p = 0; p < 8u; ++p) {
                const uint32_t b[2] = {e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&kc[kb + p * 8u + g][c])),
                                       e4m3x2_h2(*reinterpret_cast<const uint16_t*>(&kc[kb + p * 8u + g][c + 8u]))};
                mma_f16(acc[p], a[k], b);
            }
        }
        // acc[p][r]: head myh of token 4w + tb (+2 for r >= 2), row kb + 8p + q2 (+1 for odd r).
        // The four heads of a (token, row) are in the lanes that differ in bits 2 and 3;
        // the lane of head r adds them up for value r, in head order.
#pragma unroll
        for (uint32_t p = 0; p < 8u; ++p) {
            float mine[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t tl = warp * 4u + (r >= 2u ? 2u : 0u) + tb;
                const float v = fmaxf(acc[p][r], 0.0f) * qsc[tl][myh] * ksc[kb + p * 8u + q2 + (r & 1u)];
#pragma unroll
                for (uint32_t hh = 0; hh < 4u; ++hh) {
                    const float x = __shfl_sync(0xFFFFFFFFu, v, (lane & 19u) | (hh << 2));
                    if (r == myh) {
                        mine[hh] = x;
                    }
                }
            }
            const uint32_t tl = warp * 4u + (myh >= 2u ? 2u : 0u) + tb;
            const uint32_t row = key0 + kb + p * 8u + q2 + (myh & 1u);
            float total = 0.0f;
#pragma unroll
            for (uint32_t hh = 0; hh < 4u; ++hh) {
                total = fmaf(whs[tl][hh], mine[hh], total);
            }
            if (row < ntok[tl]) {
                score[(static_cast<size_t>(blockIdx.y) * 16u + tl) * max_ctx + row] = total;
            }
        }
    }
}

// The `topk` best-scoring cached rows of each real token, written in position
// order; equal scores at the cut go to the earliest rows, so the result does not
// depend on scheduling. Tokens with at most `topk` rows of context are skipped
// (they attend everything). One block of 1024 threads per token; thread i owns
// a contiguous slice of the rows. Exact radix select on the score bits.
// `first_tok` as nemo_idx_score.
__global__ void nemo_idx_select(const float* score, const int32_t* position, int32_t* sel, uint32_t topk,
                                uint32_t max_ctx, const int32_t* cu_seqlens, uint32_t first_tok) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t cnt_gt[1024];
    __shared__ uint32_t cnt_eq[1024];
    __shared__ uint32_t state[3]; // prefix, mask, ties still to take
    const uint32_t tok = first_tok + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    uint32_t n = static_cast<uint32_t>(position[tok]) + 1u;
    if (n > max_ctx) {
        n = max_ctx;
    }
    if (n <= topk) {
        return;
    }
    score += static_cast<size_t>(blockIdx.x) * max_ctx;
    sel += static_cast<size_t>(tok) * topk;
    const uint32_t chunk = (n + blockDim.x - 1u) / blockDim.x;
    const uint32_t lo = tid * chunk < n ? tid * chunk : n;
    const uint32_t hi = lo + chunk < n ? lo + chunk : n;
    if (tid == 0u) {
        state[0] = 0u;
        state[1] = 0u;
        state[2] = topk;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256u) {
            hist[tid] = 0u;
        }
        __syncthreads();
        const uint32_t prefix = state[0];
        const uint32_t mask = state[1];
        for (uint32_t r = lo; r < hi; ++r) {
            const uint32_t key = sort_key(score[r]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t want = state[2];
            uint32_t bin = 255u;
            while (bin > 0u && hist[bin] < want) {
                want -= hist[bin];
                --bin;
            }
            state[0] = prefix | (bin << shift);
            state[1] = mask | (255u << shift);
            state[2] = want;
        }
        __syncthreads();
    }
    const uint32_t cut = state[0];
    const uint32_t ties = state[2];
    uint32_t gt = 0u;
    uint32_t eq = 0u;
    for (uint32_t r = lo; r < hi; ++r) {
        const uint32_t key = sort_key(score[r]);
        gt += key > cut ? 1u : 0u;
        eq += key == cut ? 1u : 0u;
    }
    cnt_gt[tid] = gt;
    cnt_eq[tid] = eq;
    __syncthreads();
    // Exclusive prefix sums over the slices, in slice order.
    uint32_t eq_before = 0u;
    uint32_t out = 0u;
    for (uint32_t j = 0; j < tid; ++j) {
        const uint32_t left = ties > eq_before ? ties - eq_before : 0u;
        out += cnt_gt[j] + (cnt_eq[j] < left ? cnt_eq[j] : left);
        eq_before += cnt_eq[j];
    }
    for (uint32_t r = lo; r < hi; ++r) {
        const uint32_t key = sort_key(score[r]);
        if (key > cut) {
            sel[out++] = static_cast<int32_t>(r);
        } else if (key == cut) {
            if (eq_before < ties) {
                sel[out++] = static_cast<int32_t>(r);
            }
            ++eq_before;
        }
    }
}

// Router of a decode step. Per real token: the top_k largest sigmoid(logit) +
// bias, in rank order, as expert numbers (`pair_id`) and normalised weights
// times routed_scale (`pair_w`). `map[e]` is 1 + the VRAM cache slot holding
// expert e of this layer, or 0: a cached pair gets its slot in `pair_slot` and
// is evaluated by the GPU, the others get -1 there and their expert number in
// the CPU worker's mailbox row (-1 marks a pair the worker must skip). The
// latent input goes to the mailbox as F32. Padding tokens get -1 everywhere.
// One block per token; blockDim.x >= num_experts and a power of two.
__global__ void nemo_moe_route_dec(const float* logits, const float* bias, const uint16_t* latent, const int32_t* map,
                                   int32_t* pair_id, int32_t* pair_slot, float* pair_w, float* mb_x, int32_t* mb_ids,
                                   uint32_t num_experts, uint32_t top_k, uint32_t latent_dim, float routed_scale,
                                   uint32_t pair_stride, const int32_t* cu_seqlens) {
    __shared__ float key[1024];
    __shared__ float smem[1024];
    const uint32_t tok = blockIdx.x;
    const uint32_t i = threadIdx.x;
    pair_id += static_cast<size_t>(tok) * pair_stride;
    pair_slot += static_cast<size_t>(tok) * pair_stride;
    pair_w += static_cast<size_t>(tok) * pair_stride;
    mb_ids += static_cast<size_t>(tok) * pair_stride;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        if (i < pair_stride) {
            pair_id[i] = -1;
            pair_slot[i] = -1;
            pair_w[i] = 0.0f;
            mb_ids[i] = -1;
        }
        return;
    }
    logits += static_cast<size_t>(tok) * num_experts;
    float score = 0.0f;
    if (i < num_experts) {
        score = sigmoidf(logits[i]);
        key[i] = score + bias[i];
    }
    __syncthreads();
    bool chosen = false;
    if (i < num_experts) {
        uint32_t rank = 0;
        const float mine = key[i];
        for (uint32_t j = 0; j < num_experts; ++j) {
            const float other = key[j];
            rank += (other > mine || (other == mine && j < i)) ? 1u : 0u;
        }
        if (rank < top_k) {
            chosen = true;
            const int32_t slot = map[i] - 1;
            pair_id[rank] = static_cast<int32_t>(i);
            pair_slot[rank] = slot;
            mb_ids[rank] = slot >= 0 ? -1 : static_cast<int32_t>(i);
            smem[512 + rank] = score;
        }
    }
    // Every thread must be done reading `key` before it is reused as scratch.
    __syncthreads();
    const float total = block_sum(chosen ? score : 0.0f, key);
    if (i < top_k) {
        pair_w[i] = smem[512 + i] / total * routed_scale;
    } else if (i < pair_stride) {
        pair_id[i] = -1;
        pair_slot[i] = -1;
        pair_w[i] = 0.0f;
        mb_ids[i] = -1;
    }
    const uint16_t* lat = latent + static_cast<size_t>(tok) * latent_dim;
    float* x = mb_x + static_cast<size_t>(tok) * latent_dim;
    for (uint32_t c = i; c < latent_dim; c += blockDim.x) {
        x[c] = bf2f(lat[c]);
    }
}

// After the router of a decode step: keep the VRAM expert cache, then ring the CPU
// worker for the pairs it has to evaluate (or mark the layer done when there are
// none).
//
// The cache is a pool of `num_slots` records shared by all MoE layers.
//   map_all[layer][expert]  1 + slot of a cached record, 0 if not cached
//   owner[slot]             1 + layer * num_experts + expert, 0 if free
//   freq_all[layer][expert] selections, decaying by `decay` per step
// All zeros is the empty cache. A step may bring in up to `promote_max` (<= 4)
// of this layer's records that it missed: the most used first, each replacing
// the least used record of the pool if it is used more by `margin`, or a free
// slot. Slots this step reads are never replaced. The choice goes to
// `req[i] = {record index in the layer, slot}` ({-1, -1}: nothing) for
// nemo_exp_promote, which copies the record, and the pairs of these experts move
// from the worker's list (`mb_ids`) to the GPU's (`pair_slot`).
// Ties go to the lowest expert and the lowest slot, so the cache contents are a
// function of the token history alone.
// One block of 512 threads; num_experts <= 512, num_slots <= 8192.
__global__ void nemo_moe_cache(const int32_t* pair_id, int32_t* pair_slot, int32_t* mb_ids, const int32_t* rank_lut,
                               int32_t* map_all, int32_t* owner, float* freq_all, int32_t* req, uint64_t* mb_done,
                               uint64_t* mb_ready, uint32_t layer, uint32_t num_experts, uint32_t pair_stride,
                               uint32_t num_slots, uint32_t promote_max, float decay, float margin, uint32_t tokens) {
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t missed[512];
    __shared__ float fr[512];
    __shared__ uint32_t busy[256];
    __shared__ float red_v[512];
    __shared__ int32_t red_s[512];
    __shared__ int32_t cand[4];
    __shared__ int32_t victim[4];
    __shared__ float victim_v[4];
    const uint32_t tid = threadIdx.x;
    float* freq = freq_all + static_cast<size_t>(layer) * num_experts;
    if (tid < num_experts) {
        cnt[tid] = 0u;
        missed[tid] = 0u;
    }
    if (tid < 256u) {
        busy[tid] = 0u;
    }
    if (tid < 4u) {
        cand[tid] = -1;
        victim[tid] = -1;
    }
    __syncthreads();
    for (uint32_t p = tid; p < tokens * pair_stride; p += blockDim.x) {
        const int32_t id = pair_id[p];
        if (id < 0) {
            continue;
        }
        atomicAdd(&cnt[id], 1u);
        const int32_t slot = pair_slot[p];
        if (slot >= 0) {
            atomicOr(&busy[static_cast<uint32_t>(slot) >> 5], 1u << (static_cast<uint32_t>(slot) & 31u));
        } else {
            atomicOr(&missed[id], 1u);
        }
    }
    __syncthreads();
    if (tid < num_experts) {
        const float f = fmaf(freq[tid], decay, static_cast<float>(cnt[tid]));
        freq[tid] = f;
        fr[tid] = f;
    }
    if (num_slots == 0u) {
        promote_max = 0u;
    }
    __syncthreads();
    // The missed experts by use, most used first.
    if (tid < num_experts && missed[tid] != 0u) {
        uint32_t rank = 0u;
        const float mine = fr[tid];
        for (uint32_t j = 0; j < num_experts; ++j) {
            rank += (missed[j] != 0u && (fr[j] > mine || (fr[j] == mine && j < tid))) ? 1u : 0u;
        }
        if (rank < promote_max) {
            cand[rank] = static_cast<int32_t>(tid);
        }
    }
    __syncthreads();
    // The least used slots, least used first.
    for (uint32_t round = 0; round < promote_max; ++round) {
        float best_v = INFINITY;
        int32_t best_s = -1;
        for (uint32_t slot = tid; slot < num_slots; slot += blockDim.x) {
            if ((busy[slot >> 5] >> (slot & 31u)) & 1u) {
                continue;
            }
            const int32_t own = owner[slot];
            const float v = own == 0 ? -1.0f : freq_all[own - 1];
            if (v < best_v) {
                best_v = v;
                best_s = static_cast<int32_t>(slot);
            }
        }
        red_v[tid] = best_v;
        red_s[tid] = best_s;
        __syncthreads();
        for (uint32_t step = blockDim.x >> 1; step > 0u; step >>= 1) {
            if (tid < step) {
                const float ov = red_v[tid + step];
                const int32_t os = red_s[tid + step];
                if (os >= 0 && (red_s[tid] < 0 || ov < red_v[tid] || (ov == red_v[tid] && os < red_s[tid]))) {
                    red_v[tid] = ov;
                    red_s[tid] = os;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            victim[round] = red_s[0];
            victim_v[round] = red_v[0];
            if (red_s[0] >= 0) {
                busy[static_cast<uint32_t>(red_s[0]) >> 5] |= 1u << (static_cast<uint32_t>(red_s[0]) & 31u);
            }
        }
        __syncthreads();
    }
    for (uint32_t i = 0; tid == 0u && i < promote_max; ++i) {
        req[2u * i] = -1;
        req[2u * i + 1u] = -1;
        const int32_t e = cand[i];
        const int32_t slot = victim[i];
        if (e < 0 || slot < 0) {
            continue;
        }
        const int32_t own = owner[slot];
        if (own != 0 && !(fr[e] > victim_v[i] + margin)) {
            continue;
        }
        if (own != 0) {
            map_all[own - 1] = 0;
        }
        const int32_t key = static_cast<int32_t>(layer * num_experts) + e;
        owner[slot] = key + 1;
        map_all[key] = slot + 1;
        req[2u * i] = rank_lut[e];
        req[2u * i + 1u] = slot;
        missed[e] = 2u + static_cast<uint32_t>(slot);
    }
    __syncthreads();
    for (uint32_t p = tid; p < tokens * pair_stride; p += blockDim.x) {
        const int32_t id = pair_id[p];
        if (id >= 0 && missed[id] >= 2u) {
            pair_slot[p] = static_cast<int32_t>(missed[id] - 2u);
            mb_ids[p] = -1;
        }
    }
    const float left = block_sum(tid < num_experts && missed[tid] == 1u ? 1.0f : 0.0f, red_v);
    __threadfence_system(); // each thread's own part of mb_ids
    __syncthreads();
    if (tid == 0u) {
        if (left > 0.0f) {
            *reinterpret_cast<volatile uint64_t*>(mb_done) = 0ULL;
            __threadfence_system();
            *reinterpret_cast<volatile uint64_t*>(mb_ready) = static_cast<uint64_t>(layer + 1u) << 48;
        } else {
            *reinterpret_cast<volatile uint64_t*>(mb_done) = 1ULL;
        }
    }
}

// Copy the records nemo_moe_cache asked for into their pool slots. It runs beside
// the rest of the block, which needs the SMs: few blocks, each copying 4 KiB (with
// 256 threads) at a time. Grid: [any, promote_max].
__global__ void nemo_exp_promote(const uint8_t* host_a, const uint8_t* host_b, uint8_t* pool, uint8_t* scratch0,
                                 uint8_t* scratch1, const int32_t* req, uint32_t split_records, uint32_t rec_bytes,
                                 uint32_t base_slots) {
    const int32_t rec = req[2u * blockIdx.y];
    const int32_t slot = req[2u * blockIdx.y + 1u];
    if (rec < 0 || slot < 0) {
        return;
    }
    const uint8_t* src = host_record(host_a, host_b, split_records, static_cast<uint32_t>(rec), rec_bytes);
    uint8_t* dst = pool_record(pool, scratch0, scratch1, base_slots, static_cast<uint32_t>(slot), rec_bytes);
    for (size_t w = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < rec_bytes / 16u;
         w += static_cast<size_t>(gridDim.x) * blockDim.x) {
        reinterpret_cast<uint4*>(dst)[w] = reinterpret_cast<const uint4*>(src)[w];
    }
}

// A chunked prompt uses the pool's slots from `first_slot` on as scratch for
// the records of one layer at a time: forget whatever the cache kept there.
__global__ void nemo_cache_release(int32_t* map_all, int32_t* owner, uint32_t first_slot, uint32_t num_slots) {
    const uint32_t slot = first_slot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= num_slots) {
        return;
    }
    const int32_t own = owner[slot];
    if (own != 0) {
        map_all[own - 1] = 0;
        owner[slot] = 0;
    }
}

// Expert use of a prompt chunk, for the cache: `need[r]` (see nemo_moe_route) is
// the use of record r, newest token weighing 2^20, added to the decayed counts
// as if the chunk's tokens had been decode steps.
__global__ void nemo_moe_count(const uint32_t* need, const int32_t* rank_lut, float* freq, uint32_t num_experts,
                               float decay, const int32_t* cu_seqlens) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < num_experts) {
        const float past = powf(decay, static_cast<float>(cu_seqlens[1]));
        freq[e] = fmaf(freq[e], past, static_cast<float>(need[rank_lut[e]]) * 0x1p-20f);
    }
}

// After the last chunk of a prompt (one with fewer than `max_tokens` tokens):
// give the free slots from `first_slot` on to the most used records that are not
// cached, over all layers, so that decoding starts with a warm cache.
// `req[i] = {layer, record, slot}`, or -1s. Ties go to the lowest (layer, expert).
// One block of 1024 threads; `entries` = layers * num_experts.
__global__ void nemo_cache_refill(const float* freq, const int32_t* rank_lut, int32_t* map_all, int32_t* owner,
                                  int32_t* req, uint32_t entries, uint32_t num_experts, uint32_t first_slot,
                                  uint32_t num_slots, uint32_t max_tokens, const int32_t* cu_seqlens) {
    __shared__ float smem[1024];
    __shared__ uint32_t cnt_gt[1024];
    __shared__ uint32_t cnt_eq[1024];
    const uint32_t tid = threadIdx.x;
    const uint32_t room = num_slots - first_slot;
    for (uint32_t i = tid; i < room; i += blockDim.x) {
        req[4u * i] = -1;
    }
    if (static_cast<uint32_t>(cu_seqlens[1]) >= max_tokens) {
        return;
    }
    const uint32_t chunk = (entries + blockDim.x - 1u) / blockDim.x;
    const uint32_t lo = tid * chunk < entries ? tid * chunk : entries;
    const uint32_t hi = lo + chunk < entries ? lo + chunk : entries;
    auto key = [&](uint32_t e) { return map_all[e] == 0 && freq[e] > 0.0f ? __float_as_uint(freq[e]) : 0u; };
    // The largest cut with at least `room` keys at or above it; 1 if there are fewer.
    uint32_t cut = 0u;
    for (int bit = 30; bit >= 0; --bit) {
        const uint32_t t = cut | (1u << bit);
        uint32_t c = 0u;
        for (uint32_t e = lo; e < hi; ++e) {
            c += key(e) >= t ? 1u : 0u;
        }
        if (block_sum(static_cast<float>(c), smem) >= static_cast<float>(room)) {
            cut = t;
        }
    }
    cut = cut == 0u ? 1u : cut;
    uint32_t gt = 0u;
    uint32_t eq = 0u;
    for (uint32_t e = lo; e < hi; ++e) {
        gt += key(e) > cut ? 1u : 0u;
        eq += key(e) == cut ? 1u : 0u;
    }
    cnt_gt[tid] = gt;
    cnt_eq[tid] = eq;
    __syncthreads();
    const uint32_t above = static_cast<uint32_t>(block_sum(static_cast<float>(gt), smem));
    const uint32_t ties = room - above;
    uint32_t eq_before = 0u;
    uint32_t out = 0u;
    for (uint32_t j = 0; j < tid; ++j) {
        const uint32_t left = ties > eq_before ? ties - eq_before : 0u;
        out += cnt_gt[j] + (cnt_eq[j] < left ? cnt_eq[j] : left);
        eq_before += cnt_eq[j];
    }
    for (uint32_t e = lo; e < hi; ++e) {
        const uint32_t k = key(e);
        const bool take = k > cut || (k == cut && eq_before < ties);
        eq_before += k == cut ? 1u : 0u;
        if (take) {
            const uint32_t slot = first_slot + out;
            req[4u * out] = static_cast<int32_t>(e / num_experts);
            req[4u * out + 1u] = rank_lut[e % num_experts];
            req[4u * out + 2u] = static_cast<int32_t>(slot);
            owner[slot] = static_cast<int32_t>(e) + 1;
            map_all[e] = static_cast<int32_t>(slot) + 1;
            ++out;
        }
    }
}

// The host buffers of every MoE layer's records, as the manifest packs them:
// one a layer, but up to two layers `split_layer` continue in the next one after
// their first `split_records` records, which moves the later layers by one.
struct NemoHostRecords {
    const uint8_t* bufs[32];
    uint8_t* pool;
    uint8_t* scratch0;
    uint8_t* scratch1;
    const int32_t* req;
    uint32_t split_layer[2]; // ascending; 0xFFFFFFFF: none
    uint32_t split_records[2];
    uint32_t rec_bytes;
    uint32_t base_slots;
};

// Copy the records nemo_cache_refill chose. Grid: [ceil(rec_bytes / 16 / blockDim.x), slots].
__global__ void nemo_cache_fill(NemoHostRecords a) {
    const int32_t* r = a.req + 4u * blockIdx.y;
    if (r[0] < 0) {
        return;
    }
    const uint32_t layer = static_cast<uint32_t>(r[0]);
    const uint32_t b = layer + (layer > a.split_layer[0] ? 1u : 0u) + (layer > a.split_layer[1] ? 1u : 0u);
    const uint32_t first = layer == a.split_layer[0]   ? a.split_records[0]
                           : layer == a.split_layer[1] ? a.split_records[1]
                                                       : 0xFFFFFFFFu;
    copy_record_part(
        host_record(a.bufs[b], a.bufs[b + (b < 31u ? 1u : 0u)], first, static_cast<uint32_t>(r[1]), a.rec_bytes),
        pool_record(a.pool, a.scratch0, a.scratch1, a.base_slots, static_cast<uint32_t>(r[2]), a.rec_bytes),
        a.rec_bytes);
}

// out = bf16(rmsnorm(bf16(x)) * weight) for an F32 input (the routed experts'
// weighted sum). One block per token.
__global__ void nemo_rms_f32(const float* x, const uint16_t* weight, uint16_t* out, uint32_t dim, float eps) {
    __shared__ float smem[1024];
    x += static_cast<size_t>(blockIdx.x) * dim;
    out += static_cast<size_t>(blockIdx.x) * dim;
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = round_bf(x[c]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[c] = f2bf(round_bf(x[c]) * inv * bf2f(weight[c]));
    }
}

// rank[e] = position of expert e when the names "0" .. "n-1" are sorted as
// strings, which is the order the checkpoint stores expert records in (n < 1000).
__global__ void nemo_lex_lut(int32_t* rank, uint32_t n) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    // Left-aligned digits with "no digit" below '0': monotone in string order.
    auto key = [](uint32_t v) {
        uint32_t d[3] = {0u, 0u, 0u};
        uint32_t len = 0u;
        uint32_t t = v;
        do {
            ++len;
            t /= 10u;
        } while (t != 0u);
        t = v;
        for (uint32_t i = len; i > 0u; --i) {
            d[i - 1u] = t % 10u + 1u;
            t /= 10u;
        }
        return (d[0] * 11u + d[1]) * 11u + d[2];
    };
    const uint32_t mine = key(e);
    uint32_t r = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        r += key(i) < mine ? 1u : 0u;
    }
    rank[e] = static_cast<int32_t>(r);
}

// Router for a chunk, all on the GPU. Per real token: the top_k largest
// sigmoid(logit) + bias, as record slots (the expert's rank in storage order)
// and normalised weights times routed_scale. `need[slot]`, zeroed before, gets the
// record's use: the sum over the tokens using it of 2^20 decay^(tokens after it),
// each at least 1, in integers so that the order does not matter. Padding tokens
// get slot -1.
// One block per token; blockDim.x >= num_experts and a power of two.
__global__ void nemo_moe_route(const float* logits, const float* bias, const int32_t* rank_lut, int32_t* pair_slot,
                               float* pair_w, uint32_t* need, uint32_t num_experts, uint32_t top_k, float routed_scale,
                               uint32_t pair_stride, float decay, const int32_t* cu_seqlens) {
    __shared__ float key[1024];
    __shared__ float smem[1024];
    const uint32_t tok = blockIdx.x;
    const uint32_t i = threadIdx.x;
    pair_slot += static_cast<size_t>(tok) * pair_stride;
    pair_w += static_cast<size_t>(tok) * pair_stride;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        if (i < pair_stride) {
            pair_slot[i] = -1;
            pair_w[i] = 0.0f;
        }
        return;
    }
    logits += static_cast<size_t>(tok) * num_experts;
    float score = 0.0f;
    if (i < num_experts) {
        score = sigmoidf(logits[i]);
        key[i] = score + bias[i];
    }
    __syncthreads();
    bool chosen = false;
    if (i < num_experts) {
        uint32_t rank = 0;
        const float mine = key[i];
        for (uint32_t j = 0; j < num_experts; ++j) {
            const float other = key[j];
            rank += (other > mine || (other == mine && j < i)) ? 1u : 0u;
        }
        if (rank < top_k) {
            chosen = true;
            const int32_t slot = rank_lut[i];
            pair_slot[rank] = slot;
            const float age = static_cast<float>(static_cast<uint32_t>(cu_seqlens[1]) - 1u - tok);
            const uint32_t use = static_cast<uint32_t>(powf(decay, age) * 0x1p20f);
            atomicAdd(&need[slot], use > 0u ? use : 1u);
            smem[512 + rank] = score;
        }
    }
    // Every thread must be done reading `key` before it is reused as scratch.
    __syncthreads();
    const float total = block_sum(chosen ? score : 0.0f, key);
    if (i < top_k) {
        pair_w[i] = smem[512 + i] / total * routed_scale;
    } else if (i < pair_stride) {
        pair_slot[i] = -1;
        pair_w[i] = 0.0f;
    }
}

// Copy the expert records marked in `need` from pinned host memory into `pool`,
// record r to slot r. It runs beside the chunk's other kernels, so it is a small
// number of blocks that stay for the whole copy, each thread with 64 bytes in
// flight: a block per piece would queue in front of the others on every SM.
// rec_bytes is a multiple of 64. Grid: any number of blocks.
__global__ void nemo_exp_fetch(const uint8_t* host_a, const uint8_t* host_b, uint8_t* pool, const uint32_t* need,
                               uint32_t records, uint32_t split_records, uint32_t rec_bytes) {
    const uint32_t lines = rec_bytes / 64u;
    for (uint32_t rec = 0; rec < records; ++rec) {
        if (need[rec] == 0u) {
            continue;
        }
        const uint4* src = reinterpret_cast<const uint4*>(host_record(host_a, host_b, split_records, rec, rec_bytes));
        uint4* dst = reinterpret_cast<uint4*>(pool + static_cast<size_t>(rec) * rec_bytes);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += gridDim.x * blockDim.x) {
            uint4 v[4];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                v[j] = src[4u * i + j];
            }
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                dst[4u * i + j] = v[j];
            }
        }
    }
}

// Sort the chunk's (token, chosen expert) pairs by expert record. `order` lists
// the pair indices (token * top_k + j) expert by expert. The work is cut into
// parts of kPartPairs pairs, which the expert kernels do one after the other in
// the same workspace; part p has `part_rows` rows in `batch`: the first holds its
// number of batches, the others [slot, first index into `order`, pairs, first
// index within the part] for batches of at most kTilePairs pairs of one expert.
// The order of the pairs inside an expert's run depends on scheduling; each
// pair's result does not. One block of 1024 threads.
constexpr uint32_t kPartPairs = 10240u;

__global__ void nemo_exp_group(const int32_t* pair_slot, int32_t* order, int32_t* batch, uint32_t num_experts,
                               uint32_t top_k, uint32_t pair_stride, uint32_t tokens, uint32_t part_rows) {
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t cur[512];
    __shared__ uint32_t first[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t pairs = tokens * top_k;
    if (tid < num_experts) {
        cnt[tid] = 0u;
        cur[tid] = 0u;
    }
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const int32_t slot = pair_slot[static_cast<size_t>(p / top_k) * pair_stride + p % top_k];
        if (slot >= 0) {
            atomicAdd(&cnt[slot], 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t pos = 0u;
        for (uint32_t e = 0; e < num_experts; ++e) {
            first[e] = pos;
            pos += cnt[e];
        }
    }
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const int32_t slot = pair_slot[static_cast<size_t>(p / top_k) * pair_stride + p % top_k];
        if (slot >= 0) {
            order[first[slot] + atomicAdd(&cur[slot], 1u)] = static_cast<int32_t>(p);
        }
    }
    if (tid != 0u) {
        return;
    }
    uint32_t part = 0u;
    uint32_t nb = 0u;
    for (uint32_t e = 0; e < num_experts; ++e) {
        const uint32_t end = first[e] + cnt[e];
        for (uint32_t i = first[e]; i < end;) {
            if (i / kPartPairs != part) {
                batch[4u * part * part_rows] = static_cast<int32_t>(nb);
                part = i / kPartPairs;
                nb = 0u;
            }
            uint32_t n = end - i < kTilePairs ? end - i : kTilePairs;
            const uint32_t room = (part + 1u) * kPartPairs - i;
            n = n < room ? n : room;
            int32_t* row = batch + 4u * (part * part_rows + 1u + nb);
            row[0] = static_cast<int32_t>(e);
            row[1] = static_cast<int32_t>(i);
            row[2] = static_cast<int32_t>(n);
            row[3] = static_cast<int32_t>(i - part * kPartPairs);
            ++nb;
            i += n;
        }
    }
    batch[4u * part * part_rows] = static_cast<int32_t>(nb);
    const uint32_t parts = (pairs + kPartPairs - 1u) / kPartPairs;
    for (uint32_t p = part + 1u; p < parts; ++p) {
        batch[4u * p * part_rows] = 0;
    }
}

// First half of a routed expert for a batch of pairs of one expert:
// hid[pair of the part][row] = aq(act(W1 x[token of pair])), with act and the
// MXFP8 quantisation `aq` (mode bit 1) of the decode kernels. `x` is the already
// quantised latent input. Grid: [hidden / 256, batches]; 256 threads.
__global__ void nemo_exp_w1(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* x,
                            uint16_t* hid, uint32_t latent, uint32_t hidden, uint32_t top_k, uint32_t mode,
                            uint32_t rec_bytes) {
    __shared__ __align__(16) uint16_t ws[kTileRows][kTileStride];
    __shared__ __align__(16) uint16_t xs[kTilePairs][kTileStride];
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    const uint8_t* rec = pool + static_cast<size_t>(b[0]) * rec_bytes;
    float acc[2][8][4];
    exp_tile<true, false>(rec, rec + static_cast<size_t>(hidden) * (latent / 2u), hidden, latent, x, pairs, n, top_k,
                          ws, xs, acc);
    // A warp's 32 rows are one MXFP8 block of each pair: the 8 lanes that share
    // lane % 4 hold them, four each.
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x * kTileRows + (threadIdx.x / 32u) * 32u + lane / 4u;
#pragma unroll
    for (uint32_t p = 0; p < 8u; ++p) {
#pragma unroll
        for (uint32_t e = 0; e < 2u; ++e) {
            float v[4] = {expert_act(acc[0][p][e]), expert_act(acc[0][p][2u + e]), expert_act(acc[1][p][e]),
                          expert_act(acc[1][p][2u + e])};
            if ((mode & 2u) != 0u) {
                float m = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), 0.0f);
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    v[i] = mxfp8_value(v[i], m);
                }
            }
            const uint32_t j = p * 8u + (lane % 4u) * 2u + e;
            if (j < n) {
                uint16_t* out = hid + (static_cast<size_t>(b[3]) + j) * hidden + row;
                out[0] = f2bf(v[0]);
                out[8] = f2bf(v[1]);
                out[16] = f2bf(v[2]);
                out[24] = f2bf(v[3]);
            }
        }
    }
}

// Second half for the same batches: ypair[pair][row] = W2 hid[pair of the part]
// (F32, unweighted). Grid: [latent / 256, batches]; 256 threads.
__global__ void nemo_exp_w2(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* hid,
                            float* ypair, uint32_t latent, uint32_t hidden, uint32_t rec_bytes) {
    __shared__ __align__(16) uint16_t ws[kTileRows][kTileStride];
    __shared__ __align__(16) uint16_t xs[kTilePairs][kTileStride];
    exp_w2_batch<false>(pool, order, batch, hid, ypair, latent, hidden, rec_bytes, ws, xs);
}

// The same from records with W2 by columns.
__global__ void nemo_exp_w2_cols(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* hid,
                                 float* ypair, uint32_t latent, uint32_t hidden, uint32_t rec_bytes) {
    __shared__ __align__(16) uint16_t ws[kTileRows][kTileStride];
    __shared__ __align__(16) uint16_t xs[kTilePairs][kTileStride];
    exp_w2_batch<true>(pool, order, batch, hid, ypair, latent, hidden, rec_bytes, ws, xs);
}

// y[b] = W x[b] for one-byte weights (see q8_value) and the first rows b of x:
// cu_seqlens[1] of them, at most `max_rows` (<= 4). W is [n, k], k a multiple of
// 32, its rows 8-byte aligned; x rows are k apart, y rows n. flags bit 0: integer
// codes; bit 1: y is F32, else BF16. The weights are read once for all rows, the
// inputs as many columns at a time as fit in shared memory. A warp per row of W; each thread takes 8
// neighbouring weights of every 256, sums them in column order, scales the sum,
// and adds it to its own total; the row's 32 totals are then added pairwise. The
// order is fixed, so a product has the same bits whatever rows go along with it.
// Grid: ceil(n / 8); 256 threads.
constexpr uint32_t kGemmInputs = 18432u;

__global__ void nemo_q8_gemm(const uint8_t* codes, const uint8_t* exps, const uint16_t* x, void* y, uint32_t n,
                             uint32_t k, uint32_t flags, const int32_t* cu_seqlens, uint32_t max_rows) {
    __shared__ __align__(16) uint16_t xs[kGemmInputs];
    __shared__ float lut[256];
    uint32_t rows = static_cast<uint32_t>(cu_seqlens[1]);
    rows = rows < max_rows ? rows : max_rows;
    if (rows == 0u) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    lut[tid] = q8_value(tid, flags & 1u);
    const uint32_t row = blockIdx.x * 8u + tid / 32u;
    const uint32_t lane = tid % 32u;
    const uint64_t* cw = reinterpret_cast<const uint64_t*>(codes + static_cast<size_t>(row) * k);
    const uint8_t* er = exps + static_cast<size_t>(row) * (k / 32u);
    const uint32_t step = kGemmInputs / rows / 256u * 32u; // groups of 8 columns a pass
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t first = 0; first < k / 8u; first += step) {
        const uint32_t left = k / 8u - first;
        const uint32_t words = left < step ? left : step;
        __syncthreads();
        for (uint32_t c = tid; c < rows * words; c += blockDim.x) {
            const size_t at = static_cast<size_t>(c / words) * (k / 8u) + first + c % words;
            reinterpret_cast<uint4*>(xs)[c] = reinterpret_cast<const uint4*>(x)[at];
        }
        __syncthreads();
        if (row >= n) {
            continue;
        }
        const uint64_t* cp = cw + first;
        const uint8_t* ep = er + first / 4u;
        switch (rows) {
        case 1u:
            q8_gemm_rows<1u>(cp, ep, lut, xs, words, lane, acc);
            break;
        case 2u:
            q8_gemm_rows<2u>(cp, ep, lut, xs, words, lane, acc);
            break;
        case 3u:
            q8_gemm_rows<3u>(cp, ep, lut, xs, words, lane, acc);
            break;
        default:
            q8_gemm_rows<4u>(cp, ep, lut, xs, words, lane, acc);
            break;
        }
    }
    if (row >= n) {
        return;
    }
#pragma unroll
    for (uint32_t b = 0; b < 4u; ++b) {
        for (int o = 16; o > 0; o >>= 1) {
            acc[b] = __fadd_rn(acc[b], __shfl_xor_sync(0xFFFFFFFFu, acc[b], o));
        }
    }
    if (lane == 0u) {
        for (uint32_t b = 0; b < rows; ++b) {
            if ((flags & 2u) != 0u) {
                static_cast<float*>(y)[static_cast<size_t>(b) * n + row] = acc[b];
            } else {
                static_cast<uint16_t*>(y)[static_cast<size_t>(b) * n + row] = f2bf(acc[b]);
            }
        }
    }
}

// out = the BF16 form of one-byte weights, exactly: `words` groups of 8 weights
// of a matrix whose rows are multiples of 32 long. flags bit 0 as nemo_q8_gemm.
// Grid: ceil(words / 256); 256 threads.
__global__ void nemo_q8_unpack(const uint8_t* codes, const uint8_t* exps, uint16_t* out, uint32_t words,
                               uint32_t flags) {
    const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) {
        return;
    }
    const uint64_t v = reinterpret_cast<const uint64_t*>(codes)[w];
    const float s = q8_scale(exps[w / 4u]);
    uint64_t lo = 0u;
    uint64_t hi = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const float a = __fmul_rn(q8_value(static_cast<uint32_t>(v >> (8u * i)) & 255u, flags & 1u), s);
        const float b = __fmul_rn(q8_value(static_cast<uint32_t>(v >> (8u * i + 32u)) & 255u, flags & 1u), s);
        lo |= static_cast<uint64_t>(f2bf(a)) << (16u * i);
        hi |= static_cast<uint64_t>(f2bf(b)) << (16u * i);
    }
    uint64_t* o = reinterpret_cast<uint64_t*>(out) + static_cast<size_t>(w) * 2u;
    o[0] = lo;
    o[1] = hi;
}

// The two halves for the cached pairs of a decode step, one pair per block row:
// pair = blockIdx.y = token * top_k + j, evaluated only if `pair_slot` holds a
// pool slot for it. Grids: [hidden / 32, tokens * top_k] and
// [latent / 32, tokens * top_k]; 512 threads.
__global__ void nemo_exp_w1_one(uint8_t* pool, uint8_t* scratch0, uint8_t* scratch1, const int32_t* pair_slot,
                                const uint16_t* x, uint16_t* hid, uint32_t latent, uint32_t hidden, uint32_t top_k,
                                uint32_t mode, uint32_t rec_bytes, uint32_t pair_stride, uint32_t base_slots) {
    __shared__ float xs[1][768];
    __shared__ float rowv[2][kBlockRows];
    const uint32_t pair = blockIdx.y;
    const int32_t slot = pair_slot[static_cast<size_t>(pair / top_k) * pair_stride + pair % top_k];
    if (slot < 0) {
        return;
    }
    exp_w1_block<1u>(pool_record(pool, scratch0, scratch1, base_slots, static_cast<uint32_t>(slot), rec_bytes), x, hid,
                     &pair, top_k, latent, hidden, mode, xs, rowv);
}

__global__ void nemo_exp_w2_one(uint8_t* pool, uint8_t* scratch0, uint8_t* scratch1, const int32_t* pair_slot,
                                const uint16_t* hid, float* ypair, uint32_t latent, uint32_t hidden, uint32_t top_k,
                                uint32_t rec_bytes, uint32_t pair_stride, uint32_t base_slots) {
    __shared__ uint16_t hs[1][4096];
    const uint32_t pair = blockIdx.y;
    const int32_t slot = pair_slot[static_cast<size_t>(pair / top_k) * pair_stride + pair % top_k];
    if (slot < 0) {
        return;
    }
    exp_w2_block<1u>(pool_record(pool, scratch0, scratch1, base_slots, static_cast<uint32_t>(slot), rec_bytes), hid,
                     ypair, &pair, latent, hidden, hs);
}

// nemo_exp_w2_one from records with W2 by columns, reading only the columns that
// meet a nonzero input: about one in seven, as expert_act is zero for every
// negative value. Bit for bit as nemo_task_w2_cols in kernels/cpu/nemo_moe_cpu.c,
// whose header gives the layout and the order of the sums. A block does 256 output
// rows of a pair: grid [latent / 256, tokens * top_k], 128 threads; hidden <= 4096.
// Each warp takes a segment of the columns, each thread 8 rows.
constexpr uint32_t kColSegs = 4u;
constexpr uint32_t kColAhead = 8u; // column pairs loaded together

__global__ void nemo_exp_w2_cols_one(uint8_t* pool, uint8_t* scratch0, uint8_t* scratch1, const int32_t* pair_slot,
                                     const uint16_t* hid, float* ypair, uint32_t latent, uint32_t hidden,
                                     uint32_t top_k, uint32_t rec_bytes, uint32_t pair_stride, uint32_t base_slots) {
    // Column pairs of a segment: {a | b << 12 | last of its block << 24, x[a] | x[b] << 16}.
    __shared__ uint2 todo[kColSegs][512];
    __shared__ uint32_t count[kColSegs];
    __shared__ __align__(16) float sums[kColSegs][256];
    const uint32_t tid = threadIdx.x;
    const uint32_t pair = blockIdx.y;
    const int32_t slot = pair_slot[static_cast<size_t>(pair / top_k) * pair_stride + pair % top_k];
    if (slot < 0) {
        return;
    }
    const uint8_t* w2 = pool_record(pool, scratch0, scratch1, base_slots, static_cast<uint32_t>(slot), rec_bytes) +
                        static_cast<size_t>(hidden) * (latent / 2u) + static_cast<size_t>(hidden) * (latent / 32u);
    const uint8_t* s2 = w2 + static_cast<size_t>(hidden) * (latent / 2u);
    const uint32_t seg_blocks = hidden / 32u / kColSegs;

    // Warp i lists segment i, a thread per block of 32 columns.
    {
        const uint32_t g = tid % 32u;
        uint16_t h[32];
        uint32_t live = 0u;
        if (g < seg_blocks) {
            const uint4* src = reinterpret_cast<const uint4*>(hid + static_cast<size_t>(pair) * hidden) +
                               (tid / 32u * seg_blocks + g) * 4u;
#pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint4 v = src[q];
                const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t at = q * 8u + i * 2u;
                    h[at] = static_cast<uint16_t>(vv[i]);
                    h[at + 1u] = static_cast<uint16_t>(vv[i] >> 16);
                    live |= (vv[i] & 0x7FFFu) != 0u ? 1u << at : 0u;
                    live |= (vv[i] & 0x7FFF0000u) != 0u ? 2u << at : 0u;
                }
            }
        }
        uint32_t end = (static_cast<uint32_t>(__popc(live)) + 1u) / 2u;
        const uint32_t mine = end;
        for (uint32_t o = 1u; o < 32u; o <<= 1) {
            const uint32_t below = __shfl_up_sync(0xFFFFFFFFu, end, o);
            end += g >= o ? below : 0u;
        }
        if (g == 31u) {
            count[tid / 32u] = end;
        }
        for (uint32_t at = end - mine; live != 0u; ++at) {
            const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(live))) - 1u;
            live &= live - 1u;
            uint32_t b = a;
            uint32_t xb = 0u;
            if (live != 0u) {
                b = static_cast<uint32_t>(__ffs(static_cast<int>(live))) - 1u;
                live &= live - 1u;
                xb = h[b];
            }
            todo[tid / 32u][at] =
                make_uint2((g * 32u + a) | ((g * 32u + b) << 12) | (live == 0u ? 1u << 24 : 0u), h[a] | (xb << 16));
        }
    }
    __syncthreads();

    const uint32_t seg = tid / 32u;
    const uint32_t lrow = (tid % 32u) * 8u;
    const uint32_t row = blockIdx.x * 256u + lrow;
    const uint8_t* wr = w2 + static_cast<size_t>(seg) * seg_blocks * 32u * (latent / 2u) + row / 2u;
    const uint8_t* sr = s2 + static_cast<size_t>(seg) * seg_blocks * latent + row;
    const uint32_t n = count[seg];
    float part[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0; k < n; k += kColAhead) {
        uint32_t wa[kColAhead];
        uint32_t wb[kColAhead];
        uint2 sc[kColAhead];
#pragma unroll
        for (uint32_t i = 0; i < kColAhead; ++i) {
            if (k + i < n) {
                const uint32_t t = todo[seg][k + i].x;
                wa[i] = *reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(t & 0xFFFu) * (latent / 2u));
                wb[i] =
                    *reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>((t >> 12) & 0xFFFu) * (latent / 2u));
                if ((t >> 24) != 0u) {
                    sc[i] = *reinterpret_cast<const uint2*>(sr + static_cast<size_t>((t & 0xFFFu) / 32u) * latent);
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kColAhead; ++i) {
            if (k + i < n) {
                const uint2 t = todo[seg][k + i];
                const float xa = __uint_as_float(t.y << 16);
                const float xb = __uint_as_float(t.y & 0xFFFF0000u);
#pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    part[r] = fmaf(fp4_x2((wb[i] >> (4u * r)) & 15u), xb, part[r]);
                    part[r] = fmaf(fp4_x2((wa[i] >> (4u * r)) & 15u), xa, part[r]);
                }
                if ((t.x >> 24) != 0u) {
#pragma unroll
                    for (uint32_t r = 0; r < 8u; ++r) {
                        const uint32_t e = ((r < 4u ? sc[i].x : sc[i].y) >> (8u * (r % 4u))) & 255u;
                        acc[r] = fmaf(part[r], fp4_block_scale(e), acc[r]);
                        part[r] = 0.0f;
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
        sums[seg][lrow + r] = acc[r];
    }
    __syncthreads();
    for (uint32_t r = tid; r < 256u; r += blockDim.x) {
        ypair[static_cast<size_t>(pair) * latent + blockIdx.x * 256u + r] =
            (sums[0][r] + sums[1][r]) + (sums[2][r] + sums[3][r]);
    }
}

// y[token] = sum over its pairs, in routing order, of weight * output (F32),
// taking a pair's output from the GPU (`ypair`) if `pair_slot` holds a pool
// slot for it and from the CPU worker's mailbox (`ycpu`) otherwise.
__global__ void nemo_exp_sum_mix(const float* ypair, const float* ycpu, const int32_t* pair_id,
                                 const int32_t* pair_slot, const float* pair_w, float* y, uint32_t latent,
                                 uint32_t top_k, uint32_t pair_stride, uint32_t tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * latent) {
        return;
    }
    const uint32_t tok = static_cast<uint32_t>(i / latent);
    const uint32_t c = static_cast<uint32_t>(i % latent);
    float acc = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j) {
        const size_t p = static_cast<size_t>(tok) * pair_stride + j;
        if (pair_id[p] >= 0) {
            const float* src = pair_slot[p] >= 0 ? ypair : ycpu;
            acc = fmaf(pair_w[p], src[(static_cast<size_t>(tok) * top_k + j) * latent + c], acc);
        }
    }
    y[i] = acc;
}

// y[token] = sum over its pairs, in routing order, of weight * ypair (F32).
__global__ void nemo_exp_sum(const float* ypair, const int32_t* pair_slot, const float* pair_w, float* y,
                             uint32_t latent, uint32_t top_k, uint32_t pair_stride, uint32_t tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * latent) {
        return;
    }
    const uint32_t tok = static_cast<uint32_t>(i / latent);
    const uint32_t c = static_cast<uint32_t>(i % latent);
    float acc = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j) {
        if (pair_slot[static_cast<size_t>(tok) * pair_stride + j] >= 0) {
            acc = fmaf(pair_w[static_cast<size_t>(tok) * pair_stride + j],
                       ypair[(static_cast<size_t>(tok) * top_k + j) * latent + c], acc);
        }
    }
    y[i] = acc;
}

// out[c] = x[last real token][c]: only that token's logits are needed.
__global__ void nemo_gather_last(const uint16_t* x, uint16_t* out, uint32_t dim, const int32_t* cu_seqlens) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    if (c < dim && n > 0u) {
        out[c] = x[static_cast<size_t>(n - 1u) * dim + c];
    }
}

// ---- speculative decoding -------------------------------------------------
//
// A step takes the last token and up to three guesses for the ones behind it
// through the trunk at once, and keeps the guesses the trunk agrees with. The
// guesses come from the model's MTP layer, which reads a token beside the trunk's
// output for the token before it. `ids` holds the step's tokens, `real[1]` how
// many there are (a guess the MTP layer is unsure of stays out), in the form of
// `cu_seqlens`, so that the other kernels skip the rows behind them.

// Start of a step: the last token alone.
__global__ void nemo_spec_begin(const int64_t* token_ids, int64_t* ids, int32_t* real, int32_t* draft, uint32_t rows) {
    if (threadIdx.x < rows) {
        ids[threadIdx.x] = threadIdx.x == 0u ? token_ids[0] : 0;
    }
    if (threadIdx.x < 2u) {
        real[threadIdx.x] = static_cast<int32_t>(threadIdx.x);
        draft[threadIdx.x] = static_cast<int32_t>(threadIdx.x);
    }
}

// The MTP layer's input, [2 * dim] per token: its embedding and the trunk's
// output for the token before it (`before` for the first one), each under an
// RMSNorm of its own. One block per token; blockDim.x a power of two.
__global__ void nemo_mtp_input(const int64_t* ids, const int32_t* cu_seqlens, const uint16_t* embed,
                               const uint16_t* before, const uint16_t* hidden, const uint16_t* norm_e,
                               const uint16_t* norm_h, uint16_t* out, uint32_t dim, float eps) {
    __shared__ float smem[1024];
    const uint32_t tok = blockIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    const uint16_t* e = embed + static_cast<size_t>(ids[tok]) * dim;
    const uint16_t* h = tok == 0u ? before : hidden + static_cast<size_t>(tok - 1u) * dim;
    out += static_cast<size_t>(tok) * 2u * dim;
    float se = 0.0f;
    float sh = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        const uint16_t ev = e[c];
        const float a = bf2f(ev);
        const float b = bf2f(h[c]);
        out[c] = ev; // the embedding is in host memory: read once
        se = fmaf(a, a, se);
        sh = fmaf(b, b, sh);
    }
    const float ie = rsqrtf(block_sum(se, smem) / static_cast<float>(dim) + eps);
    const float ih = rsqrtf(block_sum(sh, smem) / static_cast<float>(dim) + eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[c] = f2bf(bf2f(out[c]) * ie * bf2f(norm_e[c]));
        out[dim + c] = f2bf(bf2f(h[c]) * ih * bf2f(norm_h[c]));
    }
}

// x = bf16(x + a + b), with the first `terms` of a and b, then
// out = bf16(rmsnorm(x) * weight), per token. One block per token; blockDim.x a
// power of two.
__global__ void nemo_add_norm(uint16_t* x, const uint16_t* a, const uint16_t* b, const uint16_t* weight, uint16_t* out,
                              uint32_t terms, uint32_t dim, float eps) {
    __shared__ float smem[1024];
    const size_t off = static_cast<size_t>(blockIdx.x) * dim;
    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = bf2f(x[off + c]);
        if (terms > 0u) {
            float u = bf2f(a[off + c]);
            if (terms > 1u) {
                u += bf2f(b[off + c]);
            }
            v = round_bf(v + u);
            x[off + c] = f2bf(v);
        }
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum(sq, smem) / static_cast<float>(dim) + eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[off + c] = f2bf(bf2f(x[off + c]) * inv * bf2f(weight[c]));
    }
}

// Guess number `slot` (1..): the most likely of the `n` tokens the MTP layer's
// logits cover, the lowest id on a tie. It joins the step if its probability
// (among those n) times that of the guesses before it, kept in `prob`, is at
// least `p_join`; another one is tried behind it from `p_next` on. `draft[1]` is
// 1 while guessing goes on. One block of 1024 threads.
__global__ void nemo_spec_guess(const float* logits, uint32_t n, uint32_t slot, int64_t* ids, int32_t* real,
                                int32_t* draft, float* prob, float p_join, float p_next) {
    __shared__ float vals[1024];
    __shared__ uint32_t idx[1024];
    const uint32_t tid = threadIdx.x;
    if (draft[1] == 0) {
        return;
    }
    float best = -INFINITY;
    uint32_t at = 0u;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) {
            best = v;
            at = i;
        }
    }
    vals[tid] = best;
    idx[tid] = at;
    __syncthreads();
    for (uint32_t step = 512u; step > 0u; step >>= 1) {
        if (tid < step) {
            const float ov = vals[tid + step];
            const uint32_t oi = idx[tid + step];
            if (ov > vals[tid] || (ov == vals[tid] && oi < idx[tid])) {
                vals[tid] = ov;
                idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float top = vals[0];
    const uint32_t token = idx[0];
    __syncthreads();
    float sum = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        sum += expf(logits[i] - top);
    }
    const float p = 1.0f / block_sum(sum, vals);
    if (tid == 0u) {
        const float all = slot > 1u ? p * prob[0] : p;
        prob[0] = all;
        const bool join = all >= p_join;
        if (join) {
            ids[slot] = static_cast<int64_t>(token);
            real[1] = static_cast<int32_t>(slot + 1u);
        }
        draft[1] = join && all >= p_next ? 1 : 0;
    }
}

// The largest logit of each 4096 of a row: part[row][blockIdx.x] = {value, index},
// the lowest index on a tie. Grid: [n / 4096, rows]; 256 threads.
__global__ void nemo_spec_argmax(const float* logits, const int32_t* real, float2* part, uint32_t n) {
    __shared__ float vals[256];
    __shared__ uint32_t idx[256];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.y >= static_cast<uint32_t>(real[1])) {
        return;
    }
    logits += static_cast<size_t>(blockIdx.y) * n;
    const uint32_t first = blockIdx.x * 4096u;
    float best = -INFINITY;
    uint32_t at = first;
    for (uint32_t i = first + tid; i < first + 4096u && i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best) {
            best = v;
            at = i;
        }
    }
    vals[tid] = best;
    idx[tid] = at;
    __syncthreads();
    for (uint32_t step = 128u; step > 0u; step >>= 1) {
        if (tid < step) {
            const float ov = vals[tid + step];
            const uint32_t oi = idx[tid + step];
            if (ov > vals[tid] || (ov == vals[tid] && oi < idx[tid])) {
                vals[tid] = ov;
                idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        part[static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x] = make_float2(vals[0], __uint_as_float(idx[0]));
    }
}

// The trunk's own token behind each of the step's tokens, and how many of them
// stand: token i + 1 was rightly guessed if it is the trunk's choice behind token
// i. Nothing is taken after `eos`, which is never fed. accepted = {0, count}.
// One thread.
__global__ void nemo_spec_accept(const float2* part, uint32_t parts, const int64_t* ids, const int32_t* real,
                                 int64_t* out_tokens, int32_t* out_count, int32_t* accepted, uint32_t rows,
                                 int32_t eos) {
    if (threadIdx.x != 0u) {
        return;
    }
    const uint32_t n = static_cast<uint32_t>(real[1]);
    uint32_t count = 0u;
    bool good = true;
    for (uint32_t r = 0; r < rows; ++r) {
        if (r >= n || !good) {
            out_tokens[r] = 0;
            continue;
        }
        float2 best = part[static_cast<size_t>(r) * parts];
        for (uint32_t i = 1; i < parts; ++i) {
            const float2 p = part[static_cast<size_t>(r) * parts + i];
            if (p.x > best.x) {
                best = p;
            }
        }
        const int64_t token = static_cast<int64_t>(__float_as_uint(best.y));
        out_tokens[r] = token;
        ++count;
        good = r + 1u < n && ids[r + 1u] == token && token != static_cast<int64_t>(eos);
    }
    *out_count = static_cast<int32_t>(count);
    accepted[0] = 0;
    accepted[1] = static_cast<int32_t>(count);
}

// Take the rejected tokens back out of the recurrent state of every layer:
//   state[layer][0..rows) = keep[layer][accepted + first .. + rows)
// in rows of `words` 16-byte words, `keep` with `keep_rows` of them a layer.
// Nothing to do when all tokens stand.
__global__ void nemo_spec_rollback(uint4* state, const uint4* keep, uint32_t layers, uint32_t rows, uint32_t words,
                                   uint32_t keep_rows, int32_t first, const int32_t* real, const int32_t* accepted) {
    if (accepted[1] >= real[1]) {
        return;
    }
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t per_layer = static_cast<size_t>(rows) * words;
    if (i >= layers * per_layer) {
        return;
    }
    const size_t layer = i / per_layer;
    const size_t from = (layer * keep_rows + static_cast<size_t>(accepted[1] + first)) * words + i % per_layer;
    state[i] = keep[from];
}

} // extern "C"
