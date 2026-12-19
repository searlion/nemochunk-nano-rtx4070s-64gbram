// GPU kernels for the NemoChonk-Nano text trunk, single-token decode.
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

// streams[s][c] = embedding[token][c] for every residual stream. The embedding
// table lives in pinned host memory and is read through UVA.
__global__ void nemo_embed_wide(const int64_t* token_ids, const int32_t* position, const uint16_t* embed,
                                uint16_t* streams, uint32_t dim, uint32_t nres, uint32_t max_ctx, uint32_t seqs) {
    (void)position;
    (void)max_ctx;
    (void)seqs;
    const uint64_t row = static_cast<uint64_t>(token_ids[0]) * dim;
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < dim; c += gridDim.x * blockDim.x) {
        uint16_t v = embed[row + c];
        for (uint32_t s = 0; s < nres; ++s) {
            streams[s * dim + c] = v;
        }
    }
}

// out = bf16(rmsnorm(bf16(sum_s bf16(sigmoid(logit_s)) * streams_s)) * weight).
// One block; blockDim.x a power of two.
__global__ void nemo_wide_read(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* weight,
                               uint16_t* out, uint32_t dim, uint32_t nres, float eps) {
    __shared__ float smem[1024];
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

// streams_s = bf16(streams_s * retention_s + (update + update2) * write_s).
__global__ void nemo_wide_write(uint16_t* streams, const uint16_t* update, const uint16_t* update2,
                                const uint16_t* write_logit, const uint16_t* retention_logit, uint32_t dim,
                                uint32_t nres, float max_forget, uint32_t has_update2) {
    float wr[8];
    float ret[8];
    for (uint32_t s = 0; s < nres; ++s) {
        wr[s] = 2.0f * sigmoidf(bf2f(write_logit[s]));
        ret[s] = 1.0f - max_forget * sigmoidf(-bf2f(retention_logit[s]));
    }
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < dim; c += gridDim.x * blockDim.x) {
        float u = bf2f(update[c]);
        if (has_update2 != 0u) {
            u += bf2f(update2[c]);
        }
        for (uint32_t s = 0; s < nres; ++s) {
            float x = bf2f(streams[s * dim + c]);
            streams[s * dim + c] = f2bf(fmaf(u, wr[s], x * ret[s]));
        }
    }
}

// Per 32 values: optional act(v) = relu(clamp * tanh(v / clamp))^2 rounded to
// BF16, then optional MXFP8 dynamic quantisation (quantise and dequantise).
// mode bit 0: apply act; bit 1: apply quantisation. One thread per 32-block.
__global__ void nemo_act_quant(const uint16_t* in, uint16_t* out, uint32_t n, float clamp, uint32_t mode) {
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t base = blk * 32u;
    if (base >= n) {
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

// Depthwise causal conv (kernel 4) + SiLU over [q | k | v]. `state` holds the
// previous three inputs, oldest first; it is shifted in place.
__global__ void nemo_gdp_conv(const uint16_t* mixed, uint16_t* state, const uint16_t* conv_w, uint16_t* out,
                              uint32_t cdim) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cdim) {
        return;
    }
    const uint16_t x = mixed[c];
    const uint16_t s0 = state[c];
    const uint16_t s1 = state[cdim + c];
    const uint16_t s2 = state[2u * cdim + c];
    float y = bf2f(conv_w[c * 4u + 0u]) * bf2f(s0);
    y = fmaf(bf2f(conv_w[c * 4u + 1u]), bf2f(s1), y);
    y = fmaf(bf2f(conv_w[c * 4u + 2u]), bf2f(s2), y);
    y = fmaf(bf2f(conv_w[c * 4u + 3u]), bf2f(x), y);
    out[c] = f2bf(siluf(y));
    state[c] = s1;
    state[cdim + c] = s2;
    state[2u * cdim + c] = x;
}

// Gated DeltaProduct recurrence + gated group RMSNorm for one token.
// Grid: one block per head. Block: `vd` threads, thread v owns row v of the
// head's state h[v][0..kd).
//   conv:   [q (heads*kd) | k (heads*nh*kd) | v (heads*nh*vd)] after conv+SiLU
//   db:     [decay (heads) | beta logits (heads*nh)]
//   h:      F32 [heads][vd][kd]
__global__ void nemo_gdp_recur(const uint16_t* conv, const uint16_t* db, const uint16_t* a_log, const uint16_t* dt_bias,
                               float* h, const uint16_t* gate, const uint16_t* onorm_w, uint16_t* out, uint32_t heads,
                               uint32_t kd, uint32_t vd, uint32_t nh, float eps) {
    __shared__ float khat[256];
    __shared__ float smem[64];
    const uint32_t hd = blockIdx.x;
    const uint32_t v = threadIdx.x;
    const uint16_t* q = conv + hd * kd;
    const uint16_t* k = conv + heads * kd + hd * nh * kd;
    const uint16_t* val = conv + heads * kd + heads * nh * kd + hd * nh * vd;
    float* hrow = h + (static_cast<size_t>(hd) * vd + v) * kd;

    const float xg = bf2f(db[hd]) + bf2f(dt_bias[hd]);
    const float softplus = xg <= 20.0f ? log1pf(expf(xg)) : xg;
    const float decay = expf(-expf(bf2f(a_log[hd])) * softplus);

    for (uint32_t j = 0; j < nh; ++j) {
        const uint16_t* kj = k + j * kd;
        float sq = 0.0f;
        for (uint32_t t = v; t < kd; t += blockDim.x) {
            float kv = bf2f(kj[t]);
            sq = fmaf(kv, kv, sq);
        }
        const float inv = rsqrtf(block_sum(sq, smem) + 1e-6f);
        for (uint32_t t = v; t < kd; t += blockDim.x) {
            khat[t] = bf2f(kj[t]) * inv;
        }
        __syncthreads();
        const float beta = sigmoidf(bf2f(db[heads + hd * nh + j]));
        float dot = 0.0f;
        if (j == 0u) {
            for (uint32_t t = 0; t < kd; ++t) {
                float hv = hrow[t] * decay;
                hrow[t] = hv;
                dot = fmaf(hv, khat[t], dot);
            }
        } else {
            for (uint32_t t = 0; t < kd; ++t) {
                dot = fmaf(hrow[t], khat[t], dot);
            }
        }
        const float vv = (bf2f(val[j * vd + v]) - dot) * beta;
        for (uint32_t t = 0; t < kd; ++t) {
            hrow[t] = fmaf(vv, khat[t], hrow[t]);
        }
        __syncthreads();
    }

    // Read with the L2-normalised, scaled query.
    float sq = 0.0f;
    for (uint32_t t = v; t < kd; t += blockDim.x) {
        float qv = bf2f(q[t]);
        sq = fmaf(qv, qv, sq);
    }
    const float qinv = rsqrtf(block_sum(sq, smem) + 1e-6f) * rsqrtf(static_cast<float>(kd));
    for (uint32_t t = v; t < kd; t += blockDim.x) {
        khat[t] = bf2f(q[t]) * qinv;
    }
    __syncthreads();
    float o = 0.0f;
    for (uint32_t t = 0; t < kd; ++t) {
        o = fmaf(hrow[t], khat[t], o);
    }
    o = round_bf(o);
    o = round_bf(o * siluf(bf2f(gate[hd * vd + v])));
    const float var = block_sum(o * o, smem) / static_cast<float>(vd);
    out[hd * vd + v] = f2bf(o * rsqrtf(var + eps) * bf2f(onorm_w[hd * vd + v]));
}

// Store this token's K and V rows in the cache at `position`, quantised as the
// reference's FP8 cache row does (one power-of-two scale per 128 values).
// One block of 4 threads per (K|V, group): 2 * hd / 128 groups in total.
__global__ void nemo_dsa_append(const uint16_t* kv, uint16_t* kcache, uint16_t* vcache, const int32_t* position,
                                uint32_t hd, uint32_t max_ctx, uint32_t fp8_kv) {
    const uint32_t groups = hd / 128u;
    const uint32_t g = threadIdx.x;
    if (g >= 2u * groups) {
        return;
    }
    const uint32_t pos = static_cast<uint32_t>(position[0]);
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

// Multi-query attention of one token over the cached K/V rows [0, position].
// Grid: one block per query head; blockDim.x == hd (256). No positional encoding.
__global__ void nemo_dsa_attend(const uint16_t* q, const uint16_t* kcache, const uint16_t* vcache,
                                const int32_t* position, uint16_t* out, uint32_t hd, uint32_t max_ctx) {
    __shared__ float score[2048];
    __shared__ float qs[256];
    __shared__ float smem[256];
    const uint32_t head = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    uint32_t n = static_cast<uint32_t>(position[0]) + 1u;
    if (n > max_ctx) {
        n = max_ctx;
    }
    const float scale = rsqrtf(static_cast<float>(hd));
    qs[tid] = bf2f(q[head * hd + tid]) * scale;
    __syncthreads();
    float lmax = -INFINITY;
    for (uint32_t t = tid; t < n; t += blockDim.x) {
        const uint16_t* kr = kcache + static_cast<size_t>(t) * hd;
        float s = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) {
            s = fmaf(qs[d], bf2f(kr[d]), s);
        }
        score[t] = s;
        lmax = fmaxf(lmax, s);
    }
    const float gmax = block_max(lmax, smem);
    float lsum = 0.0f;
    for (uint32_t t = tid; t < n; t += blockDim.x) {
        float p = expf(score[t] - gmax);
        score[t] = p;
        lsum += p;
    }
    const float total = block_sum(lsum, smem);
    float o = 0.0f;
    for (uint32_t t = 0; t < n; ++t) {
        o = fmaf(score[t], bf2f(vcache[static_cast<size_t>(t) * hd + tid]), o);
    }
    out[head * hd + tid] = f2bf(o / total);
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

// out = bf16(rmsnorm(bf16(x)) * weight) for an F32 input (the CPU worker's sum).
__global__ void nemo_rms_f32(const float* x, const uint16_t* weight, uint16_t* out, uint32_t dim, float eps) {
    __shared__ float smem[1024];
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

} // extern "C"
