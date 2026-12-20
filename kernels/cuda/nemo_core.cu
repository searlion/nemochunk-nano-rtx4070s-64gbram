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

// sum_i fp4(w[i]) * x[i] over one 32-weight block (16 bytes, low nibble first).
__device__ __forceinline__ float fp4_dot32(const uint8_t* w, const float* x) {
    const uint64_t lo = *reinterpret_cast<const uint64_t*>(w);
    const uint64_t hi = *reinterpret_cast<const uint64_t*>(w + 8);
    float acc = 0.0f;
    for (uint32_t i = 0; i < 16u; ++i) {
        acc = fmaf(fp4_x2(static_cast<uint32_t>(lo >> (4u * i)) & 15u), x[i], acc);
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        acc = fmaf(fp4_x2(static_cast<uint32_t>(hi >> (4u * i)) & 15u), x[16u + i], acc);
    }
    return acc;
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
// of the chunk in order. `state` holds the previous three inputs, oldest first,
// and ends as the chunk's last three. `mixed` rows are `in_stride` wide.
__global__ void nemo_gdp_conv(const uint16_t* mixed, uint16_t* state, const uint16_t* conv_w, uint16_t* out,
                              uint32_t cdim, uint32_t in_stride, const int32_t* cu_seqlens) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cdim) {
        return;
    }
    const uint32_t n = static_cast<uint32_t>(cu_seqlens[1]);
    uint16_t s0 = state[c];
    uint16_t s1 = state[cdim + c];
    uint16_t s2 = state[2u * cdim + c];
    const float w0 = bf2f(conv_w[c * 4u + 0u]);
    const float w1 = bf2f(conv_w[c * 4u + 1u]);
    const float w2 = bf2f(conv_w[c * 4u + 2u]);
    const float w3 = bf2f(conv_w[c * 4u + 3u]);
    for (uint32_t t = 0; t < n; ++t) {
        const uint16_t x = mixed[static_cast<size_t>(t) * in_stride + c];
        float y = w0 * bf2f(s0);
        y = fmaf(w1, bf2f(s1), y);
        y = fmaf(w2, bf2f(s2), y);
        y = fmaf(w3, bf2f(x), y);
        out[static_cast<size_t>(t) * cdim + c] = f2bf(siluf(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    state[c] = s0;
    state[cdim + c] = s1;
    state[2u * cdim + c] = s2;
}

// Gated DeltaProduct recurrence + gated group RMSNorm, token by token over the
// real tokens of the chunk. Grid: one block per head. Block: vd * 8 threads;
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

// Multi-query attention of each real token over the cached K/V rows
// [0, its position], or over the rows the indexer picked once there are more
// than `topk`. No positional encoding. Grid: [query heads / 4, tokens];
// blockDim.x == hd (256). A block does four heads at once, so each K and V
// value is read once for the four. `q` rows are `q_stride` apart.
__global__ void nemo_dsa_attend(const uint16_t* q, const uint16_t* kcache, const uint16_t* vcache,
                                const int32_t* position, uint16_t* out, uint32_t hd, uint32_t max_ctx,
                                uint32_t q_stride, const int32_t* cu_seqlens, const int32_t* sel, uint32_t topk) {
    __shared__ float prob[4][2048];
    __shared__ float qs[4][256];
    __shared__ float smem[256];
    const uint32_t head0 = blockIdx.x * 4u;
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tok >= static_cast<uint32_t>(cu_seqlens[1])) {
        return;
    }
    q += static_cast<size_t>(tok) * q_stride + static_cast<size_t>(head0) * hd;
    out += (static_cast<size_t>(tok) * gridDim.x * 4u + head0) * hd;
    uint32_t n = static_cast<uint32_t>(position[tok]) + 1u;
    if (n > max_ctx) {
        n = max_ctx;
    }
    const int32_t* rows = nullptr;
    if (n > topk) {
        rows = sel + static_cast<size_t>(tok) * topk;
        n = topk;
    }
    const float scale = rsqrtf(static_cast<float>(hd));
    for (uint32_t g = 0; g < 4u; ++g) {
        qs[g][tid] = bf2f(q[g * hd + tid]) * scale;
    }
    __syncthreads();
    float lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint32_t t = tid; t < n; t += blockDim.x) {
        const uint32_t row = rows != nullptr ? static_cast<uint32_t>(rows[t]) : t;
        const uint16_t* kr = kcache + static_cast<size_t>(row) * hd;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t d = 0; d < hd; ++d) {
            const float kv = bf2f(kr[d]);
            for (uint32_t g = 0; g < 4u; ++g) {
                sc[g] = fmaf(qs[g][d], kv, sc[g]);
            }
        }
        for (uint32_t g = 0; g < 4u; ++g) {
            prob[g][t] = sc[g];
            lmax[g] = fmaxf(lmax[g], sc[g]);
        }
    }
    float total[4];
    for (uint32_t g = 0; g < 4u; ++g) {
        const float gmax = block_max(lmax[g], smem);
        float lsum = 0.0f;
        for (uint32_t t = tid; t < n; t += blockDim.x) {
            const float pr = expf(prob[g][t] - gmax);
            prob[g][t] = pr;
            lsum += pr;
        }
        total[g] = block_sum(lsum, smem);
    }
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t row = rows != nullptr ? static_cast<uint32_t>(rows[t]) : t;
        const float vv = bf2f(vcache[static_cast<size_t>(row) * hd + tid]);
        for (uint32_t g = 0; g < 4u; ++g) {
            o[g] = fmaf(prob[g][t], vv, o[g]);
        }
    }
    for (uint32_t g = 0; g < 4u; ++g) {
        out[g * hd + tid] = f2bf(o[g] / total[g]);
    }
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
__global__ void nemo_idx_append(const uint16_t* kw, const uint16_t* norm_wb, uint16_t* icache, const int32_t* position,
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
    icache[static_cast<size_t>(pos) * hd + d] = f2bf(round_e4m3(normed * inv) * scale);
}

// Indexer scores of each real token against every cached key up to its own
// position, only when that is more than `topk` rows:
//   score[s] = sum_h w[h] / sqrt(heads * hd) * relu(fp8(q[h]) . key[s])
// with q quantised to FP8 per head. Grid: [ceil(max_ctx / 256), tokens], 256
// threads, one cached row each. `q` rows are heads * hd wide; the head weights
// are the last `heads` values of each `kw` row.
__global__ void nemo_idx_score(const uint16_t* q, const uint16_t* kw, const uint16_t* icache, const int32_t* position,
                               float* score, uint32_t heads, uint32_t hd, uint32_t topk, uint32_t max_ctx,
                               uint32_t kw_stride, const int32_t* cu_seqlens) {
    __shared__ float qs[1024];
    __shared__ float wh[8];
    const uint32_t tok = blockIdx.y;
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
    const uint16_t* kr = icache + static_cast<size_t>(row) * hd;
    float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t d = 0; d < hd; d += 8u) {
        const uint64_t lo = *reinterpret_cast<const uint64_t*>(kr + d);
        const uint64_t hi = *reinterpret_cast<const uint64_t*>(kr + d + 4u);
        float kv[8];
        for (uint32_t j = 0; j < 4u; ++j) {
            kv[j] = bf2f(static_cast<uint16_t>(lo >> (16u * j)));
            kv[4u + j] = bf2f(static_cast<uint16_t>(hi >> (16u * j)));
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
    score[static_cast<size_t>(tok) * max_ctx + row] = total;
}

// The `topk` best-scoring cached rows of each real token, written in position
// order; equal scores at the cut go to the earliest rows, so the result does not
// depend on scheduling. Tokens with at most `topk` rows of context are skipped
// (they attend everything). One block of 1024 threads per token; thread i owns
// a contiguous slice of the rows. Exact radix select on the score bits.
__global__ void nemo_idx_select(const float* score, const int32_t* position, int32_t* sel, uint32_t topk,
                                uint32_t max_ctx, const int32_t* cu_seqlens) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t cnt_gt[1024];
    __shared__ uint32_t cnt_eq[1024];
    __shared__ uint32_t state[3]; // prefix, mask, ties still to take
    const uint32_t tok = blockIdx.x;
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
    score += static_cast<size_t>(tok) * max_ctx;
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

// After the router of a decode step: ring the CPU worker for the pairs it has
// to evaluate (or mark the layer done when there are none), then keep the VRAM
// expert cache.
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
// nemo_exp_promote, which copies the record; it is first read by a later step.
// Ties go to the lowest expert and the lowest slot, so the cache contents are a
// function of the token history alone.
// One block of 512 threads; num_experts <= 512, num_slots <= 8192.
__global__ void nemo_moe_cache(const int32_t* pair_id, const int32_t* pair_slot, const int32_t* rank_lut,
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
    const float any_miss = block_sum(tid < num_experts && missed[tid] != 0u ? 1.0f : 0.0f, red_v);
    if (tid == 0u) {
        if (any_miss > 0.0f) {
            *reinterpret_cast<volatile uint64_t*>(mb_done) = 0ULL;
            __threadfence_system();
            *reinterpret_cast<volatile uint64_t*>(mb_ready) = static_cast<uint64_t>(layer + 1u) << 48;
        } else {
            *reinterpret_cast<volatile uint64_t*>(mb_done) = 1ULL;
        }
    }
    if (tid < num_experts) {
        const float f = fmaf(freq[tid], decay, static_cast<float>(cnt[tid]));
        freq[tid] = f;
        fr[tid] = f;
    }
    __syncthreads();
    if (promote_max == 0u || num_slots == 0u) {
        return;
    }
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
    if (tid != 0u) {
        return;
    }
    for (uint32_t i = 0; i < promote_max; ++i) {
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
    }
}

// Copy the records nemo_moe_cache asked for from pinned host memory (through
// UVA) into their pool slots. Grid: [ceil(rec_bytes / 16 / blockDim.x),
// promote_max]; one thread per 16 bytes.
__global__ void nemo_exp_promote(const uint8_t* host_a, const uint8_t* host_b, uint8_t* pool, const int32_t* req,
                                 uint32_t split_records, uint32_t rec_bytes) {
    const int32_t rec = req[2u * blockIdx.y];
    const int32_t slot = req[2u * blockIdx.y + 1u];
    if (rec < 0 || slot < 0) {
        return;
    }
    const size_t off = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16u;
    if (off >= rec_bytes) {
        return;
    }
    const uint32_t r = static_cast<uint32_t>(rec);
    const uint8_t* src = r < split_records ? host_a + static_cast<size_t>(r) * rec_bytes
                                           : host_b + static_cast<size_t>(r - split_records) * rec_bytes;
    const uint64_t* s64 = reinterpret_cast<const uint64_t*>(src + off);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(pool + static_cast<size_t>(slot) * rec_bytes + off);
    const uint64_t a = s64[0];
    const uint64_t b = s64[1];
    d64[0] = a;
    d64[1] = b;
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
// and normalised weights times routed_scale; `need[slot]` is raised for every
// record some token uses. Padding tokens get slot -1.
// One block per token; blockDim.x >= num_experts and a power of two.
__global__ void nemo_moe_route(const float* logits, const float* bias, const int32_t* rank_lut, int32_t* pair_slot,
                               float* pair_w, uint32_t* need, uint32_t num_experts, uint32_t top_k, float routed_scale,
                               uint32_t pair_stride, const int32_t* cu_seqlens) {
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
            need[slot] = 1u;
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

// Copy the expert records marked in `need` from pinned host memory (through
// UVA) into the VRAM pool, record r to pool slot r. A layer whose records span
// two host buffers has the first `split_records` in `host_a`, the rest in `host_b`.
// Grid: [ceil(rec_bytes / 16 / blockDim.x), records]; one thread per 16 bytes.
__global__ void nemo_exp_fetch(const uint8_t* host_a, const uint8_t* host_b, uint8_t* pool, const uint32_t* need,
                               uint32_t split_records, uint32_t rec_bytes) {
    const uint32_t rec = blockIdx.y;
    if (need[rec] == 0u) {
        return;
    }
    const size_t off = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16u;
    if (off >= rec_bytes) {
        return;
    }
    const uint8_t* src = rec < split_records ? host_a + static_cast<size_t>(rec) * rec_bytes
                                             : host_b + static_cast<size_t>(rec - split_records) * rec_bytes;
    const uint64_t* s64 = reinterpret_cast<const uint64_t*>(src + off);
    uint64_t* d64 = reinterpret_cast<uint64_t*>(pool + static_cast<size_t>(rec) * rec_bytes + off);
    const uint64_t a = s64[0];
    const uint64_t b = s64[1];
    d64[0] = a;
    d64[1] = b;
}

// Pairs of one expert evaluated together, so that each packed weight row is
// decoded once for all of them.
constexpr uint32_t kExpBatch = 8u;

// Sort the chunk's (token, chosen expert) pairs by expert record. `order` lists
// the pair indices (token * top_k + j) expert by expert; `batch` row 0 holds the
// number of batches and rows 1.. hold [slot, first index into `order`, pairs]
// for batches of at most kExpBatch pairs of one expert. The order of the pairs
// inside an expert's run depends on scheduling; each pair's result does not.
// One block of 1024 threads; `batch` has room for
// ceil(tokens * top_k / kExpBatch) + num_experts + 1 rows of four.
__global__ void nemo_exp_group(const int32_t* pair_slot, int32_t* order, int32_t* batch, uint32_t num_experts,
                               uint32_t top_k, uint32_t pair_stride, uint32_t tokens) {
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t cur[512];
    __shared__ uint32_t first[512];
    __shared__ uint32_t bfirst[512];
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
        uint32_t nb = 0u;
        for (uint32_t e = 0; e < num_experts; ++e) {
            first[e] = pos;
            bfirst[e] = nb;
            pos += cnt[e];
            nb += (cnt[e] + kExpBatch - 1u) / kExpBatch;
        }
        batch[0] = static_cast<int32_t>(nb);
    }
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const int32_t slot = pair_slot[static_cast<size_t>(p / top_k) * pair_stride + p % top_k];
        if (slot >= 0) {
            order[first[slot] + atomicAdd(&cur[slot], 1u)] = static_cast<int32_t>(p);
        }
    }
    if (tid < num_experts) {
        const uint32_t n = cnt[tid];
        for (uint32_t i = 0; i * kExpBatch < n; ++i) {
            int32_t* row = batch + 4u * (1u + bfirst[tid] + i);
            row[0] = static_cast<int32_t>(tid);
            row[1] = static_cast<int32_t>(first[tid] + i * kExpBatch);
            row[2] = static_cast<int32_t>(n - i * kExpBatch < kExpBatch ? n - i * kExpBatch : kExpBatch);
            row[3] = 0;
        }
    }
}

// First half of a routed expert for a batch of pairs of one expert, from the
// packed MXFP4 record in the pool: see exp_w1_block. `x` is the already
// quantised latent input, four pairs at a time. Grid: [hidden / 32, batches];
// 256 or 512 threads. latent <= 768; latent and hidden multiples of 128; the
// records 4-byte aligned.
__global__ void nemo_exp_w1(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* x,
                            uint16_t* hid, uint32_t latent, uint32_t hidden, uint32_t top_k, uint32_t mode,
                            uint32_t rec_bytes) {
    constexpr uint32_t kGroup = 4u;
    __shared__ float xs[kGroup][768];
    __shared__ float rowv[kGroup + 1][kBlockRows];
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    for (uint32_t base = 0; base < n; base += kGroup) {
        uint32_t pair[kGroup];
        for (uint32_t i = 0; i < kGroup; ++i) {
            pair[i] = base + i < n ? static_cast<uint32_t>(pairs[base + i]) : kNoPair;
        }
        exp_w1_block<kGroup>(pool + static_cast<size_t>(b[0]) * rec_bytes, x, hid, pair, top_k, latent, hidden, mode,
                             xs, rowv);
        __syncthreads();
    }
}

// Second half for the same batches, four pairs at a time. Grid:
// [latent / 16, batches] with 256 threads or [latent / 32, batches] with 512.
// hidden <= 4096.
__global__ void nemo_exp_w2(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* hid,
                            float* ypair, uint32_t latent, uint32_t hidden, uint32_t rec_bytes) {
    constexpr uint32_t kGroup = 4u;
    __shared__ uint16_t hs[kGroup][4096];
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    for (uint32_t base = 0; base < n; base += kGroup) {
        uint32_t pair[kGroup];
        for (uint32_t i = 0; i < kGroup; ++i) {
            pair[i] = base + i < n ? static_cast<uint32_t>(pairs[base + i]) : kNoPair;
        }
        exp_w2_block<kGroup>(pool + static_cast<size_t>(b[0]) * rec_bytes, hid, ypair, pair, latent, hidden, hs);
    }
}

// y = W x for one-byte weights (see q8_value): W is [n, k], k a multiple of 32
// and at most 8192, rows 8-byte aligned. flags bit 0: integer codes; bit 1: y is
// F32, else BF16. A warp per row; each thread takes 8 neighbouring weights of
// every 256, sums them in column order, scales the sum, and adds it to its own
// total; the row's 32 totals are then added pairwise. The order is fixed.
// Grid: ceil(n / 8); 256 threads.
__global__ void nemo_q8_gemv(const uint8_t* codes, const uint8_t* exps, const uint16_t* x, void* y, uint32_t n,
                             uint32_t k, uint32_t flags) {
    __shared__ float xs[8192];
    __shared__ float lut[256];
    for (uint32_t c = threadIdx.x; c < k; c += blockDim.x) {
        xs[c] = bf2f(x[c]);
    }
    lut[threadIdx.x] = q8_value(threadIdx.x, flags & 1u);
    __syncthreads();
    const uint32_t row = blockIdx.x * 8u + threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    if (row >= n) {
        return;
    }
    const uint64_t* cw = reinterpret_cast<const uint64_t*>(codes + static_cast<size_t>(row) * k);
    const uint8_t* er = exps + static_cast<size_t>(row) * (k / 32u);
    const uint32_t words = k / 8u;
    float acc = 0.0f;
    // The next round's weights are loaded before this round's arithmetic.
    uint64_t vnext = lane < words ? cw[lane] : 0u;
    uint32_t enext = lane < words ? er[lane / 4u] : 0u;
    for (uint32_t w = lane; w < words; w += 32u) {
        const uint64_t v = vnext;
        const float s = q8_scale(enext);
        if (w + 32u < words) {
            vnext = cw[w + 32u];
            enext = er[(w + 32u) / 4u];
        }
        const float* xw = xs + w * 8u;
        float part = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            part = fmaf(lut[static_cast<uint32_t>(v >> (8u * i)) & 255u], xw[i], part);
        }
        acc = fmaf(part, s, acc);
    }
    for (int o = 16; o > 0; o >>= 1) {
        acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, o));
    }
    if (lane == 0u) {
        if ((flags & 2u) != 0u) {
            static_cast<float*>(y)[row] = acc;
        } else {
            static_cast<uint16_t*>(y)[row] = f2bf(acc);
        }
    }
}

// out = the BF16 form of one-byte weights, exactly: `words` groups of 8 weights
// of a matrix whose rows are multiples of 32 long. flags bit 0 as nemo_q8_gemv.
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
__global__ void nemo_exp_w1_one(const uint8_t* pool, const int32_t* pair_slot, const uint16_t* x, uint16_t* hid,
                                uint32_t latent, uint32_t hidden, uint32_t top_k, uint32_t mode, uint32_t rec_bytes,
                                uint32_t pair_stride) {
    __shared__ float xs[1][768];
    __shared__ float rowv[2][kBlockRows];
    const uint32_t pair = blockIdx.y;
    const int32_t slot = pair_slot[static_cast<size_t>(pair / top_k) * pair_stride + pair % top_k];
    if (slot < 0) {
        return;
    }
    exp_w1_block<1u>(pool + static_cast<size_t>(slot) * rec_bytes, x, hid, &pair, top_k, latent, hidden, mode, xs,
                     rowv);
}

__global__ void nemo_exp_w2_one(const uint8_t* pool, const int32_t* pair_slot, const uint16_t* hid, float* ypair,
                                uint32_t latent, uint32_t hidden, uint32_t top_k, uint32_t rec_bytes,
                                uint32_t pair_stride) {
    __shared__ uint16_t hs[1][4096];
    const uint32_t pair = blockIdx.y;
    const int32_t slot = pair_slot[static_cast<size_t>(pair / top_k) * pair_stride + pair % top_k];
    if (slot < 0) {
        return;
    }
    exp_w2_block<1u>(pool + static_cast<size_t>(slot) * rec_bytes, hid, ypair, &pair, latent, hidden, hs);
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

} // extern "C"
