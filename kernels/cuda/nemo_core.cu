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

// Router + doorbell. Picks the top_k largest sigmoid(logit) + bias, writes the
// expert ids and normalised weights (times routed_scale) and the latent input
// to the mailbox, then rings the CPU worker with (slot + 1) << 48.
// One block; blockDim.x >= num_experts and a power of two.
__global__ void nemo_moe_publish(const float* logits, const float* bias, const uint16_t* latent, float* mb_x,
                                 int32_t* mb_ids, float* mb_w, uint64_t* mb_done, uint64_t* mb_ready, uint32_t slot,
                                 uint32_t num_experts, uint32_t top_k, uint32_t latent_dim, float routed_scale) {
    __shared__ float key[1024];
    __shared__ float smem[1024];
    const uint32_t i = threadIdx.x;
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
            mb_ids[rank] = static_cast<int32_t>(i);
            smem[512 + rank] = score;
        }
    }
    // Every thread must be done reading `key` before it is reused as scratch.
    __syncthreads();
    const float total = block_sum(chosen ? score : 0.0f, key);
    if (i < top_k) {
        mb_w[i] = smem[512 + i] / total * routed_scale;
    }
    for (uint32_t c = i; c < latent_dim; c += blockDim.x) {
        mb_x[c] = bf2f(latent[c]);
    }
    __syncthreads();
    if (i == 0u) {
        *reinterpret_cast<volatile uint64_t*>(mb_done) = 0ULL;
        __threadfence_system();
        *reinterpret_cast<volatile uint64_t*>(mb_ready) = static_cast<uint64_t>(slot + 1u) << 48;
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

// First half of a routed expert for a batch of pairs of one expert:
// hid = aq(act(W1 x)) from the packed MXFP4 record in the pool, where act is
// relu(16 tanh(v / 16))^2 rounded to BF16 and aq the MXFP8 quantisation over
// 32 values (mode bit 1). `x` is the already quantised latent input.
// Grid: [hidden / 256, batches]; 256 threads, one hidden row each, so a warp is
// one quantisation block. latent <= 768.
__global__ void nemo_exp_w1(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* x,
                            uint16_t* hid, uint32_t latent, uint32_t hidden, uint32_t top_k, uint32_t mode,
                            uint32_t rec_bytes) {
    __shared__ float xs[kExpBatch][768];
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const uint32_t slot = static_cast<uint32_t>(b[0]);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    for (uint32_t c = threadIdx.x; c < kExpBatch * latent; c += blockDim.x) {
        const uint32_t i = c / latent;
        const uint32_t col = c % latent;
        // Unused lanes of a short batch compute on zeros and are not stored.
        xs[i][col] =
            i < n ? bf2f(x[static_cast<size_t>(static_cast<uint32_t>(pairs[i]) / top_k) * latent + col]) : 0.0f;
    }
    __syncthreads();
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t blocks = latent / 32u;
    const uint8_t* rec = pool + static_cast<size_t>(slot) * rec_bytes;
    const uint64_t* wr = reinterpret_cast<const uint64_t*>(rec + static_cast<size_t>(row) * (latent / 2u));
    const uint8_t* sr = rec + static_cast<size_t>(hidden) * (latent / 2u) + static_cast<size_t>(row) * blocks;
    float h[kExpBatch];
    for (uint32_t i = 0; i < kExpBatch; ++i) {
        h[i] = 0.0f;
    }
    for (uint32_t blk = 0; blk < blocks; ++blk) {
        float part[kExpBatch];
        for (uint32_t i = 0; i < kExpBatch; ++i) {
            part[i] = 0.0f;
        }
        for (uint32_t half = 0; half < 2u; ++half) {
            const uint64_t bits = wr[blk * 2u + half];
            for (uint32_t k = 0; k < 16u; ++k) {
                const float w = fp4_x2(static_cast<uint32_t>(bits >> (4u * k)) & 15u);
                const uint32_t col = blk * 32u + half * 16u + k;
                for (uint32_t i = 0; i < kExpBatch; ++i) {
                    part[i] = fmaf(w, xs[i][col], part[i]);
                }
            }
        }
        const float scale = fp4_block_scale(sr[blk]);
        for (uint32_t i = 0; i < kExpBatch; ++i) {
            h[i] = fmaf(part[i], scale, h[i]);
        }
    }
    for (uint32_t i = 0; i < kExpBatch; ++i) {
        const float t = fmaxf(16.0f * tanhf(h[i] * (1.0f / 16.0f)), 0.0f);
        float v = round_bf(t * t);
        if ((mode & 2u) != 0u) {
            float amax = v;
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            }
            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            const uint32_t exponent = (bits >> 23) & 0xFFu;
            const uint32_t mantissa = bits & 0x7FFFFFu;
            uint32_t e8m0 = exponent + ((mantissa != 0u && (exponent != 0u || mantissa > 0x400000u)) ? 1u : 0u);
            if (e8m0 > 254u) {
                e8m0 = 254u;
            }
            if (e8m0 == 0u) {
                v = 0.0f;
            } else {
                const int shift = static_cast<int>(e8m0) - 127;
                v = ldexpf(round_e4m3(ldexpf(v, -shift)), shift);
            }
        }
        if (i < n) {
            hid[static_cast<size_t>(pairs[i]) * hidden + row] = f2bf(v);
        }
    }
}

// Second half for the same batches: ypair = W2 hid (F32, unweighted), four
// pairs at a time with their hidden vectors in shared memory. Grid:
// [ceil(latent / 256), batches]; 256 threads, one output row each. hidden <= 4096.
__global__ void nemo_exp_w2(const uint8_t* pool, const int32_t* order, const int32_t* batch, const uint16_t* hid,
                            float* ypair, uint32_t latent, uint32_t hidden, uint32_t rec_bytes) {
    constexpr uint32_t kGroup = 4u;
    __shared__ uint16_t hs[kGroup][4096];
    if (blockIdx.y >= static_cast<uint32_t>(batch[0])) {
        return;
    }
    const int32_t* b = batch + 4u * (1u + blockIdx.y);
    const uint32_t slot = static_cast<uint32_t>(b[0]);
    const int32_t* pairs = order + b[1];
    const uint32_t n = static_cast<uint32_t>(b[2]);
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t blocks = hidden / 32u;
    const size_t w2_off = static_cast<size_t>(hidden) * (latent / 2u) + static_cast<size_t>(hidden) * (latent / 32u);
    const uint8_t* rec = pool + static_cast<size_t>(slot) * rec_bytes;
    const uint64_t* wr = reinterpret_cast<const uint64_t*>(rec + w2_off + static_cast<size_t>(row) * (hidden / 2u));
    const uint8_t* sr = rec + w2_off + static_cast<size_t>(latent) * (hidden / 2u) + static_cast<size_t>(row) * blocks;
    for (uint32_t base = 0; base < n; base += kGroup) {
        for (uint32_t c = threadIdx.x; c < kGroup * hidden; c += blockDim.x) {
            const uint32_t i = c / hidden;
            hs[i][c % hidden] =
                base + i < n ? hid[static_cast<size_t>(pairs[base + i]) * hidden + c % hidden] : uint16_t{0};
        }
        __syncthreads();
        if (row < latent) {
            float acc[kGroup];
            for (uint32_t i = 0; i < kGroup; ++i) {
                acc[i] = 0.0f;
            }
            for (uint32_t blk = 0; blk < blocks; ++blk) {
                float part[kGroup];
                for (uint32_t i = 0; i < kGroup; ++i) {
                    part[i] = 0.0f;
                }
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint64_t bits = wr[blk * 2u + half];
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const float w = fp4_x2(static_cast<uint32_t>(bits >> (4u * k)) & 15u);
                        const uint32_t col = blk * 32u + half * 16u + k;
                        for (uint32_t i = 0; i < kGroup; ++i) {
                            part[i] = fmaf(w, bf2f(hs[i][col]), part[i]);
                        }
                    }
                }
                const float scale = fp4_block_scale(sr[blk]);
                for (uint32_t i = 0; i < kGroup; ++i) {
                    acc[i] = fmaf(part[i], scale, acc[i]);
                }
            }
            for (uint32_t i = 0; i < kGroup && base + i < n; ++i) {
                ypair[static_cast<size_t>(pairs[base + i]) * latent + row] = acc[i];
            }
        }
        __syncthreads();
    }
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
