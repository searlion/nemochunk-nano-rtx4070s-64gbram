// Routed-expert forward for NemoChonk-Nano on the host CPU (AVX-512).
//
// One call evaluates, for one MoE layer and a few tokens, every (token, expert)
// pair the GPU did not take itself:
//   y[token][j] = W2[e_j] * aq(act(W1[e_j] * aq(x[token])))
// with x the 768-wide latent, act(v) = relu(16 * tanh(v / 16))^2 rounded to
// BF16, aq() the MXFP8 dynamic activation quantisation (block 32), and W1/W2
// packed MXFP4 read in place from the checkpoint mapping (no repacked copy).
// The GPU weights and sums the outputs, so that a pair gives the same bits
// whichever side evaluated it: kernels/cuda/nemo_core.cu repeats the sums and
// the activation below operation for operation. Change both or neither.
//
// Matrix-product order (per output row): the 32 products of a block go to 16
// lanes, lane i taking column 2i + 1 and then column 2i; block b adds into
// accumulator set b mod 4; the four sets are added as (0 + 1) + (2 + 3) and the
// 16 lanes as ((i) + (i + 8)) + ((i + 4) + (i + 12)), then (0 + 2) + (1 + 3).
// Every product is exact in FP32, so only this order matters.
//
// With NEMO_FLAG_W2_COLS the records hold W2 by columns, and only the columns
// that meet a nonzero input are read: about one in seven, because act() is zero
// for every negative input. Order then (per output row): the columns are cut into
// 4 segments; in a segment, the nonzero columns of each block of 32 are taken two
// at a time, adding the second and then the first to the block's sum, which is
// multiplied by the block scale and added to the segment's; the segments are
// added as (0 + 1) + (2 + 3).
//
// Expert record layout in the checkpoint (per layer, contiguous, records in
// lexicographic order of the expert number):
//   [ w1.weight | w1.weight_scale | w2.weight | w2.weight_scale ]
//   w1.weight        [hidden, latent / 2]   two FP4 E2M1 per byte, low nibble first
//   w1.weight_scale  [hidden, latent / 32]  E8M0, value 2^(code - 127)
//   w2.weight        [latent, hidden / 2]
//   w2.weight_scale  [latent, hidden / 32]
// and with W2 by columns (written by scripts/quantise_dense.py), same sizes:
//   w2 weights       [hidden, latent / 2]   low nibble: the even row
//   w2 scales        [hidden / 32, latent]
#include <immintrin.h>
#include <kern_edge_cpu_abi.h>
#include <stddef.h>
#include <stdint.h>

#define NEMO_MAX_LAYER_BUFS 32u
#define NEMO_MAX_TOPK 16u
#define NEMO_MAX_TOKENS 8u
#define NEMO_MAX_PAIRS (NEMO_MAX_TOKENS * NEMO_MAX_TOPK)
#define NEMO_ID_STRIDE 16u // ids per token in the mailbox
#define NEMO_MAX_LATENT 1024u
#define NEMO_MAX_HIDDEN 4096u
#define NEMO_ROWS_A 256u // rows of W1 per task (multiple of 32)
#define NEMO_ROWS_B 96u  // rows of W2 per task
#define NEMO_FLAG_ACT_QUANT 1u
#define NEMO_FLAG_W2_COLS 2u
#define NEMO_SEGMENTS 4u   // column segments of W2, one task each
#define NEMO_COL_ROWS 256u // rows of W2 accumulated in registers at a time

typedef struct NemoMoeArgs {
    const uint8_t* layer_bufs[NEMO_MAX_LAYER_BUFS]; // record tables, one per buffer slot
    const float* io_x;                              // [tokens][latent]
    const int32_t* io_ids;                          // [tokens][NEMO_ID_STRIDE]: expert, or -1 to skip the pair
    float* io_y;                                    // [tokens][top_k][latent]; skipped pairs are left alone
    uint64_t watch_value;
    uint32_t latent;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t split_slot[2];    // ascending: MoE slots whose records span two buffers, or 0xFFFFFFFF
    uint32_t split_records[2]; // records held by the first of the two buffers
    uint32_t flags;
    uint32_t tokens;
} NemoMoeArgs;

typedef struct NemoTaskCtx {
    const uint8_t* rec[NEMO_MAX_PAIRS]; // record of each pair to evaluate
    float* y[NEMO_MAX_PAIRS];           // where its output goes
    uint8_t token[NEMO_MAX_PAIRS];
    uint32_t latent;
    uint32_t hidden;
    uint32_t pairs;
    uint32_t flags;
} NemoTaskCtx;

// Shared between the two phases of one call. The runtime serialises calls of a
// worker, so one static instance is enough and nothing is heap-allocated.

// With AVX512-BF16 the matrix products run on `vdpbf16ps`, which takes both
// operands as BF16. The vector side is exact in BF16 (it is a BF16 tensor, or
// FP8 values after activation quantisation), and so is an FP4 weight times its
// power-of-two block scale. Other AVX-512 tiers convert the weights to float.
#if defined(__AVX512BF16__)
#define NEMO_BF16_DOT 1
static _Alignas(64) uint16_t g_xb[NEMO_MAX_TOKENS][NEMO_MAX_LATENT];
static _Alignas(64) uint16_t g_hb[NEMO_MAX_PAIRS][NEMO_MAX_HIDDEN];
#else
#define NEMO_BF16_DOT 0
static _Alignas(64) float g_xe[NEMO_MAX_TOKENS][NEMO_MAX_LATENT / 2u];
static _Alignas(64) float g_xo[NEMO_MAX_TOKENS][NEMO_MAX_LATENT / 2u];
static _Alignas(64) float g_he[NEMO_MAX_PAIRS][NEMO_MAX_HIDDEN / 2u];
static _Alignas(64) float g_ho[NEMO_MAX_PAIRS][NEMO_MAX_HIDDEN / 2u];

// FP4 E2M1 code -> 2 * value as int8 (bit 3 is the sign).
static const int8_t k_fp4_x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#endif

static inline __m512 nemo_round_bf16(__m512 v) {
    __m512i bits = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    bits = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32((int32_t)0xFFFF0000u)));
}

// Round to FP8 E4M3 (nearest even), saturating at +-448.
static inline __m512 nemo_round_e4m3(__m512 v) {
    const __m512 lim = _mm512_set1_ps(448.0f);
    v = _mm512_max_ps(_mm512_min_ps(v, lim), _mm512_sub_ps(_mm512_setzero_ps(), lim));
    __m512 e = _mm512_max_ps(_mm512_getexp_ps(v), _mm512_set1_ps(-6.0f));
    e = _mm512_sub_ps(e, _mm512_set1_ps(3.0f));
    __m512 scaled = _mm512_scalef_ps(v, _mm512_sub_ps(_mm512_setzero_ps(), e));
    scaled = _mm512_roundscale_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_scalef_ps(scaled, e);
}

// MXFP8 dynamic quantisation of 32 values in place (quantise, then dequantise).
static inline void nemo_act_quant32(float* v) {
    __m512 a = _mm512_loadu_ps(v);
    __m512 b = _mm512_loadu_ps(v + 16);
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = amax * (1.0f / 448.0f);
    uint32_t exponent = (bits.u >> 23u) & 0xFFu;
    uint32_t mantissa = bits.u & 0x7FFFFFu;
    uint32_t round_up = (mantissa != 0u && (exponent != 0u || mantissa > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exponent + round_up;
    if (e8m0 > 254u) {
        e8m0 = 254u;
    }
    if (e8m0 == 0u) {
        _mm512_storeu_ps(v, _mm512_setzero_ps());
        _mm512_storeu_ps(v + 16, _mm512_setzero_ps());
        return;
    }
    __m512 shift = _mm512_set1_ps((float)((int32_t)e8m0 - 127));
    __m512 neg = _mm512_sub_ps(_mm512_setzero_ps(), shift);
    a = _mm512_scalef_ps(nemo_round_e4m3(_mm512_scalef_ps(a, neg)), shift);
    b = _mm512_scalef_ps(nemo_round_e4m3(_mm512_scalef_ps(b, neg)), shift);
    _mm512_storeu_ps(v, a);
    _mm512_storeu_ps(v + 16, b);
}

// Constants of the activation, as exact FP32 values; nemo_core.cu holds the same.
#define NEMO_EXP_LOG2E 0x1.715476p+0f
#define NEMO_EXP_LN2_HI 0x1.63p-1f
#define NEMO_EXP_LN2_LO (-0x1.bd0106p-13f)
#define NEMO_EXP_C5 0x1.a0d2cep-13f
#define NEMO_EXP_C4 0x1.6e879cp-10f
#define NEMO_EXP_C3 0x1.111210p-7f
#define NEMO_EXP_C2 0x1.555382p-5f
#define NEMO_EXP_C1 0x1.555554p-3f
#define NEMO_EXP_C0 0x1p-1f
#define NEMO_TANH_C7 0x1.664f48p-6f    // 62 / 2835
#define NEMO_TANH_C5 (-0x1.ba1ba2p-5f) // -17 / 315
#define NEMO_TANH_C3 0x1.111112p-3f    // 2 / 15
#define NEMO_TANH_C1 (-0x1.555556p-2f) // -1 / 3

// exp(v) for v <= 0, relative error about 1e-7.
static inline __m512 nemo_exp_neg(__m512 v) {
    v = _mm512_max_ps(v, _mm512_set1_ps(-87.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(NEMO_EXP_LOG2E)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(NEMO_EXP_LN2_HI), v);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(NEMO_EXP_LN2_LO), r);
    __m512 p = _mm512_set1_ps(NEMO_EXP_C5);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(NEMO_EXP_C4));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(NEMO_EXP_C3));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(NEMO_EXP_C2));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(NEMO_EXP_C1));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(NEMO_EXP_C0));
    __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_add_ps(_mm512_fmadd_ps(p, r2, r), _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// act(v) = relu(16 * tanh(v / 16))^2, rounded to BF16.
static inline __m512 nemo_act(__m512 v) {
    __m512 z = _mm512_mul_ps(_mm512_max_ps(v, _mm512_setzero_ps()), _mm512_set1_ps(1.0f / 16.0f));
    // tanh(z) for z >= 0: odd polynomial below 0.25, exponential form above.
    __m512 z2 = _mm512_mul_ps(z, z);
    __m512 p = _mm512_set1_ps(NEMO_TANH_C7);
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(NEMO_TANH_C5));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(NEMO_TANH_C3));
    p = _mm512_fmadd_ps(p, z2, _mm512_set1_ps(NEMO_TANH_C1));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, z2), z, z);
    __m512 ex = nemo_exp_neg(_mm512_mul_ps(z, _mm512_set1_ps(-2.0f)));
    __m512 one = _mm512_set1_ps(1.0f);
    __m512 big = _mm512_div_ps(_mm512_sub_ps(one, ex), _mm512_add_ps(one, ex));
    __mmask16 small = _mm512_cmp_ps_mask(z, _mm512_set1_ps(0.25f), _CMP_LT_OQ);
    __m512 t = _mm512_mul_ps(_mm512_mask_blend_ps(small, big, p), _mm512_set1_ps(16.0f));
    return nemo_round_bf16(_mm512_mul_ps(t, t));
}

// Expert records are read once per token and never sit in the CPU caches. The
// hardware stream prefetcher stops at every 4 KiB page boundary, so ask for the
// data this many bytes ahead, one cache line at a time (0 disables it). Worth
// about 3% at five threads and 20% on one; the kernel is otherwise limited by
// DRAM bandwidth.
#ifndef NEMO_PREFETCH_BYTES
#define NEMO_PREFETCH_BYTES 1024
#endif

// Nonzero columns of W2 asked for ahead of their use.
#ifndef NEMO_COLS_AHEAD
#define NEMO_COLS_AHEAD 16u
#endif

// The four accumulator sets of one row, added in the order the file header gives.
static inline float nemo_reduce_row(const __m512* acc) {
    const __m512 t = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(t), _mm512_extractf32x8_ps(t, 1));
    const __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    const __m128 d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)));
}

#if !NEMO_BF16_DOT
// out[r] = sum_b scale[r][b] * sum_{i<32} W[r][32 b + i] * x[32 b + i] for rows [row0, row1).
// `xe` / `xo` hold the even / odd elements of x, already multiplied by 0.5.
// Same order and same bits as the BF16 version below: weight times scale is
// exact, and each fused multiply-add adds one exact product.
static void nemo_fp4_rows(const uint8_t* w, const uint8_t* scale, uint32_t in_dim, uint32_t row0, uint32_t row1,
                          const float* xe, const float* xo, float* out) {
    const uint32_t blocks = in_dim / 32u;
    const size_t row_bytes = (size_t)in_dim / 2u;
    const __m128i lut = _mm_loadu_si128((const __m128i*)(const void*)k_fp4_x2);
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    for (uint32_t r = row0; r < row1; ++r) {
        const uint8_t* wr = w + (size_t)r * row_bytes;
        const uint8_t* sr = scale + (size_t)r * blocks;
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (uint32_t b = 0; b < blocks; ++b) {
#if NEMO_PREFETCH_BYTES > 0
            if ((b & 3u) == 0u) {
                _mm_prefetch((const char*)(wr + (size_t)b * 16u + NEMO_PREFETCH_BYTES), _MM_HINT_T0);
            }
#endif
            __m128i bytes = _mm_loadu_si128((const __m128i*)(const void*)(wr + (size_t)b * 16u));
            __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, low_mask));
            __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), low_mask));
            __m512 flo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            __m512 fhi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            int32_t e = (int32_t)sr[b] - 127;
            e = e < -125 ? -125 : (e > 125 ? 125 : e);
            const __m512 s = _mm512_castsi512_ps(_mm512_set1_epi32((e + 127) << 23));
            __m512 a = acc[b & 3u];
            a = _mm512_fmadd_ps(_mm512_mul_ps(fhi, s), _mm512_loadu_ps(xo + (size_t)b * 16u), a);
            a = _mm512_fmadd_ps(_mm512_mul_ps(flo, s), _mm512_loadu_ps(xe + (size_t)b * 16u), a);
            acc[b & 3u] = a;
        }
        out[r - row0] = nemo_reduce_row(acc);
    }
}

static void nemo_split_half(const float* v, uint32_t n, float* even, float* odd) {
    for (uint32_t i = 0; i < n; i += 2u) {
        even[i / 2u] = v[i] * 0.5f;
        odd[i / 2u] = v[i + 1u] * 0.5f;
    }
}
#else
// FP4 E2M1 code -> value as a BF16 word (bit 3 is the sign; both zeros map to +0).
// The 16 weights twice: an index may carry a stray fifth bit.
static const uint16_t k_fp4_bf16[32] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
                                        0x0000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
                                        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
                                        0x0000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0};

// out[r] = sum_b scale[r][b] * sum_{i<32} W[r][32 b + i] * x[32 b + i] for rows
// [row0, row1), with x given as BF16 words in natural order.
// Per 32 weights: split the 16 bytes into 32 nibble indices, look the weights
// up as BF16 words whose exponent already carries the block scale, and feed
// one `vdpbf16ps`. Four accumulators hide the latency of the dot product.
static void nemo_fp4_rows_bf16(const uint8_t* w, const uint8_t* scale, uint32_t in_dim, uint32_t row0, uint32_t row1,
                               const uint16_t* xb, float* out) {
    const uint32_t blocks = in_dim / 32u;
    const size_t row_bytes = (size_t)in_dim / 2u;
    const __m512i lut = _mm512_loadu_si512((const void*)k_fp4_bf16);
    const __m512i nib = _mm512_set1_epi32(0x000F000F);
    const __mmask32 nonzero = 0x0000FEFEu;
    for (uint32_t r = row0; r < row1; ++r) {
        const uint8_t* wr = w + (size_t)r * row_bytes;
        const uint8_t* sr = scale + (size_t)r * blocks;
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (uint32_t b = 0; b < blocks; ++b) {
#if NEMO_PREFETCH_BYTES > 0
            if ((b & 3u) == 0u) {
                _mm_prefetch((const char*)(wr + (size_t)b * 16u + NEMO_PREFETCH_BYTES), _MM_HINT_T0);
            }
#endif
            // Scale 2^(code - 127) as an exponent offset; the clamp keeps the BF16
            // exponent field in range for any code a real weight can carry.
            int32_t e = (int32_t)sr[b] - 127;
            e = e < -125 ? -125 : (e > 125 ? 125 : e);
            const __m512i scaled = _mm512_mask_add_epi16(lut, nonzero, lut, _mm512_set1_epi16((int16_t)(e * 128)));
            // dword j = byte j -> word 2j = low nibble, word 2j+1 = high nibble.
            const __m512i d =
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)(wr + (size_t)b * 16u)));
            const __m512i idx = _mm512_ternarylogic_epi32(d, _mm512_slli_epi32(d, 12), nib, 0xA8);
            const __m512i wv = _mm512_permutexvar_epi16(idx, scaled);
            const __m512i xv = _mm512_loadu_si512((const void*)(xb + (size_t)b * 32u));
            acc[b & 3u] = _mm512_dpbf16_ps(acc[b & 3u], (__m512bh)wv, (__m512bh)xv);
        }
        out[r - row0] = nemo_reduce_row(acc);
    }
}

// BF16 words of `v` (rounded to nearest even; exact for the values used here).
static void nemo_to_bf16(const float* v, uint32_t n, uint16_t* out) {
    for (uint32_t i = 0; i < n; i += 16u) {
        __m512i bits = _mm512_castps_si512(nemo_round_bf16(_mm512_loadu_ps(v + i)));
        _mm256_storeu_si256((__m256i*)(void*)(out + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(bits, 16)));
    }
}
#endif

// Phase A: hidden = aq(act(W1 x)) for one row range of one expert.
static void nemo_task_w1(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const NemoTaskCtx* t = (const NemoTaskCtx*)user_ctx;
    const uint32_t per_expert = t->hidden / NEMO_ROWS_A;
    const uint32_t slot = chunk_id / per_expert;
    const uint32_t row0 = (chunk_id % per_expert) * NEMO_ROWS_A;
    const uint32_t tok = t->token[slot];
    const uint8_t* w1 = t->rec[slot];
    const uint8_t* s1 = w1 + (size_t)t->hidden * (t->latent / 2u);
    _Alignas(64) float h[NEMO_ROWS_A];
#if NEMO_BF16_DOT
    nemo_fp4_rows_bf16(w1, s1, t->latent, row0, row0 + NEMO_ROWS_A, g_xb[tok], h);
#else
    nemo_fp4_rows(w1, s1, t->latent, row0, row0 + NEMO_ROWS_A, g_xe[tok], g_xo[tok], h);
#endif
    for (uint32_t i = 0; i < NEMO_ROWS_A; i += 16u) {
        _mm512_store_ps(h + i, nemo_act(_mm512_load_ps(h + i)));
    }
    if ((t->flags & NEMO_FLAG_ACT_QUANT) != 0u) {
        for (uint32_t i = 0; i < NEMO_ROWS_A; i += 32u) {
            nemo_act_quant32(h + i);
        }
    }
#if NEMO_BF16_DOT
    nemo_to_bf16(h, NEMO_ROWS_A, g_hb[slot] + row0);
#else
    nemo_split_half(h, NEMO_ROWS_A, g_he[slot] + row0 / 2u, g_ho[slot] + row0 / 2u);
#endif
}

// Phase B: y = W2 hidden for one row range of one expert.
static void nemo_task_w2(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const NemoTaskCtx* t = (const NemoTaskCtx*)user_ctx;
    const uint32_t per_expert = t->latent / NEMO_ROWS_B;
    const uint32_t slot = chunk_id / per_expert;
    const uint32_t row0 = (chunk_id % per_expert) * NEMO_ROWS_B;
    const size_t w1_bytes = (size_t)t->hidden * (t->latent / 2u) + (size_t)t->hidden * (t->latent / 32u);
    const uint8_t* w2 = t->rec[slot] + w1_bytes;
    const uint8_t* s2 = w2 + (size_t)t->latent * (t->hidden / 2u);
#if NEMO_BF16_DOT
    nemo_fp4_rows_bf16(w2, s2, t->hidden, row0, row0 + NEMO_ROWS_B, g_hb[slot], t->y[slot] + row0);
#else
    nemo_fp4_rows(w2, s2, t->hidden, row0, row0 + NEMO_ROWS_B, g_he[slot], g_ho[slot], t->y[slot] + row0);
#endif
}

static _Alignas(64) float g_seg[NEMO_MAX_PAIRS][NEMO_SEGMENTS][NEMO_MAX_LATENT];

// Scales 2^(code - 127) of 16 rows, clamped as elsewhere.
static inline __m512 nemo_scales16(const uint8_t* s) {
    __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)s));
    e = _mm512_min_epi32(_mm512_max_epi32(e, _mm512_set1_epi32(2)), _mm512_set1_epi32(252));
    return _mm512_castsi512_ps(_mm512_slli_epi32(e, 23));
}

// Phase B with W2 by columns: one segment of the columns of one expert, all rows.
static void nemo_task_w2_cols(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx) {
    (void)worker_idx;
    const NemoTaskCtx* t = (const NemoTaskCtx*)user_ctx;
    const uint32_t slot = chunk_id / NEMO_SEGMENTS;
    const uint32_t seg = chunk_id % NEMO_SEGMENTS;
    const uint32_t latent = t->latent;
    const uint32_t col_bytes = latent / 2u;
    const uint32_t seg_cols = t->hidden / NEMO_SEGMENTS;
    const size_t w1_bytes = (size_t)t->hidden * (latent / 2u) + (size_t)t->hidden * (latent / 32u);
    const uint8_t* w2 = t->rec[slot] + w1_bytes + (size_t)seg * seg_cols * col_bytes;
    const uint8_t* s2 =
        t->rec[slot] + w1_bytes + (size_t)t->hidden * col_bytes + (size_t)(seg * seg_cols / 32u) * latent;
    float* acc = g_seg[slot][seg];
    for (uint32_t r = 0; r < latent; r += 16u) {
        _mm512_store_ps(acc + r, _mm512_setzero_ps());
    }

    // The nonzero columns, in order; `first[g]` is where those of block g begin.
    uint16_t cols[NEMO_MAX_HIDDEN / NEMO_SEGMENTS + 1u];
    uint16_t first[NEMO_MAX_HIDDEN / NEMO_SEGMENTS / 32u + 1u];
    const uint32_t blocks = seg_cols / 32u;
    uint32_t n = 0;
#if NEMO_BF16_DOT
    const uint16_t* h = g_hb[slot] + (size_t)seg * seg_cols;
#else
    const float* he = g_he[slot] + (size_t)seg * seg_cols / 2u;
    const float* ho = g_ho[slot] + (size_t)seg * seg_cols / 2u;
#endif
    for (uint32_t g = 0; g < blocks; ++g) {
        first[g] = (uint16_t)n;
        for (uint32_t i = 0; i < 32u; ++i) {
            const uint32_t c = g * 32u + i;
            cols[n] = (uint16_t)c;
#if NEMO_BF16_DOT
            n += (h[c] & 0x7FFFu) != 0u ? 1u : 0u;
#else
            n += ((i & 1u) != 0u ? ho[c / 2u] : he[c / 2u]) != 0.0f ? 1u : 0u;
#endif
        }
    }
    first[blocks] = (uint16_t)n;

#if NEMO_BF16_DOT
    const __m512i lut = _mm512_loadu_si512((const void*)k_fp4_bf16);
#else
    const __m128i lut = _mm_loadu_si128((const __m128i*)(const void*)k_fp4_x2);
    const __m128i low_mask = _mm_set1_epi8(0x0F);
#endif
    for (uint32_t k = 0; k < n && k < NEMO_COLS_AHEAD; ++k) {
        for (uint32_t b = 0; b < col_bytes; b += 64u) {
            _mm_prefetch((const char*)(w2 + (size_t)cols[k] * col_bytes + b), _MM_HINT_T0);
        }
    }
    for (uint32_t g = 0; g < blocks; ++g) {
        const uint32_t lo = first[g];
        const uint32_t hi = first[g + 1u];
        if (lo == hi) {
            continue;
        }
        for (uint32_t k = lo + NEMO_COLS_AHEAD; k < hi + NEMO_COLS_AHEAD && k < n; ++k) {
            for (uint32_t b = 0; b < col_bytes; b += 64u) {
                _mm_prefetch((const char*)(w2 + (size_t)cols[k] * col_bytes + b), _MM_HINT_T0);
            }
        }
        for (uint32_t row0 = 0; row0 < latent; row0 += NEMO_COL_ROWS) {
            const uint32_t vecs = (latent - row0 < NEMO_COL_ROWS ? latent - row0 : NEMO_COL_ROWS) / 16u;
            __m512 part[NEMO_COL_ROWS / 16u];
            for (uint32_t i = 0; i < vecs; ++i) {
                part[i] = _mm512_setzero_ps();
            }
            for (uint32_t k = lo; k < hi; k += 2u) {
                const uint32_t ca = cols[k];
                const int two = k + 1u < hi;
                const uint32_t cb = two ? cols[k + 1u] : ca;
                const uint8_t* pa = w2 + (size_t)ca * col_bytes + row0 / 2u;
                const uint8_t* pb = w2 + (size_t)cb * col_bytes + row0 / 2u;
#if NEMO_BF16_DOT
                // Per 16 rows: word 2r = row r of column a, word 2r + 1 = row r of column b. The
                // lookup reads 5 bits of a word; the table repeats, so the fifth does not matter.
                const __m512i xv = _mm512_set1_epi32((int32_t)(h[ca] | (two ? (uint32_t)h[cb] << 16u : 0u)));
                for (uint32_t i = 0; i < vecs; ++i) {
                    const __m512i a =
                        _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(pa + (size_t)i * 8u)));
                    const __m512i b =
                        _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(const void*)(pb + (size_t)i * 8u)));
                    const __m512i ab = _mm512_or_si512(a, _mm512_slli_epi64(b, 16));
                    const __m512i q = _mm512_or_si512(ab, _mm512_slli_epi64(ab, 28));
                    part[i] = _mm512_dpbf16_ps(part[i], (__m512bh)_mm512_permutexvar_epi16(q, lut), (__m512bh)xv);
                }
#else
                // Inputs and weights carry the factors 0.5 and 2 of the row kernel above.
                const __m512 xa = _mm512_set1_ps((ca & 1u) != 0u ? ho[ca / 2u] : he[ca / 2u]);
                const __m512 xb = _mm512_set1_ps((cb & 1u) != 0u ? ho[cb / 2u] : he[cb / 2u]);
                for (uint32_t i = 0; i < vecs; ++i) {
                    const __m128i a = _mm_loadl_epi64((const __m128i*)(const void*)(pa + (size_t)i * 8u));
                    const __m128i b = _mm_loadl_epi64((const __m128i*)(const void*)(pb + (size_t)i * 8u));
                    const __m128i na =
                        _mm_unpacklo_epi8(_mm_and_si128(a, low_mask), _mm_and_si128(_mm_srli_epi16(a, 4), low_mask));
                    const __m128i nb =
                        _mm_unpacklo_epi8(_mm_and_si128(b, low_mask), _mm_and_si128(_mm_srli_epi16(b, 4), low_mask));
                    if (two) {
                        part[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, nb))),
                                                  xb, part[i]);
                    }
                    part[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, na))), xa,
                                              part[i]);
                }
#endif
            }
            const uint8_t* sr = s2 + (size_t)g * latent + row0;
            for (uint32_t i = 0; i < vecs; ++i) {
                float* at = acc + row0 + (size_t)i * 16u;
                _mm512_store_ps(at, _mm512_fmadd_ps(part[i], nemo_scales16(sr + (size_t)i * 16u), _mm512_load_ps(at)));
            }
        }
    }
}

// Rank of `e` among the decimal strings "0" .. "n-1" in lexicographic order.
static uint32_t nemo_lex_rank(uint32_t e, uint32_t n) {
    char se[12];
    uint32_t le = 0;
    uint32_t v = e;
    do {
        se[le++] = (char)('0' + (char)(v % 10u));
        v /= 10u;
    } while (v != 0u);
    uint32_t rank = 0;
    for (uint32_t i = 0; i < n; ++i) {
        char si[12];
        uint32_t li = 0;
        v = i;
        do {
            si[li++] = (char)('0' + (char)(v % 10u));
            v /= 10u;
        } while (v != 0u);
        // Digits are stored least significant first: compare from the top.
        uint32_t k = 0;
        int less = 0;
        int decided = 0;
        while (k < li && k < le) {
            char a = si[li - 1u - k];
            char b = se[le - 1u - k];
            if (a != b) {
                less = a < b;
                decided = 1;
                break;
            }
            ++k;
        }
        if (decided == 0) {
            less = li < le;
        }
        rank += (less != 0) ? 1u : 0u;
    }
    return rank;
}

uint32_t kern_edge_cpu_abi_version(void) {
    return KERN_EDGE_CPU_ABI_VERSION;
}

uint32_t nemo_moe_routed__abi_args_size(void) {
    return (uint32_t)sizeof(NemoMoeArgs);
}

int32_t nemo_moe_routed(const uint8_t* args_pack, uint32_t args_size, const KernCpuCtx* ctx) {
    if (args_pack == NULL || ctx == NULL) {
        return -1;
    }
    if (ctx->abi_version != KERN_EDGE_CPU_ABI_VERSION || ctx->struct_size < sizeof(KernCpuCtx)) {
        return -2;
    }
    if (args_size < sizeof(NemoMoeArgs) || ctx->parallel_steal == NULL) {
        return -3;
    }
    const NemoMoeArgs* a = (const NemoMoeArgs*)(const void*)args_pack;
    if (a->watch_value != ctx->watch_value) {
        return -4;
    }
    // Doorbell payload: (MoE slot + 1) in bits [63:48].
    const uint32_t slot_plus_1 = (uint32_t)(ctx->watch_value >> 48u);
    if (slot_plus_1 == 0u) {
        return -5;
    }
    const uint32_t moe_slot = slot_plus_1 - 1u;
    if (a->latent == 0u || a->latent > NEMO_MAX_LATENT || a->latent % NEMO_ROWS_B != 0u || a->latent % 32u != 0u ||
        a->hidden == 0u || a->hidden > NEMO_MAX_HIDDEN || a->hidden % NEMO_ROWS_A != 0u || a->top_k == 0u ||
        a->top_k > NEMO_MAX_TOPK || a->tokens == 0u || a->tokens > NEMO_MAX_TOKENS) {
        return -6;
    }
    const size_t rec_bytes = 2u * ((size_t)a->hidden * (a->latent / 2u)) + (size_t)a->hidden * (a->latent / 32u) +
                             (size_t)a->latent * (a->hidden / 32u);

    static NemoTaskCtx t;
    t.latent = a->latent;
    t.hidden = a->hidden;
    t.flags = a->flags;
    t.pairs = 0u;
    for (uint32_t tok = 0; tok < a->tokens; ++tok) {
        uint32_t used = 0u;
        for (uint32_t i = 0; i < a->top_k; ++i) {
            const int32_t id = a->io_ids[tok * NEMO_ID_STRIDE + i];
            if (id < 0) {
                continue;
            }
            if ((uint32_t)id >= a->num_experts) {
                return -7;
            }
            uint32_t rank = nemo_lex_rank((uint32_t)id, a->num_experts);
            // Buffer slots: MoE slot s lives in buffer s, except that a split
            // slot takes two buffers and shifts every later slot by one.
            uint32_t buf = moe_slot;
            for (uint32_t s = 0; s < 2u; ++s) {
                if (moe_slot > a->split_slot[s]) {
                    ++buf;
                } else if (moe_slot == a->split_slot[s] && rank >= a->split_records[s]) {
                    ++buf;
                    rank -= a->split_records[s];
                }
            }
            if (buf >= NEMO_MAX_LAYER_BUFS || a->layer_bufs[buf] == NULL) {
                return -8;
            }
            t.rec[t.pairs] = a->layer_bufs[buf] + (size_t)rank * rec_bytes;
            t.y[t.pairs] = a->io_y + ((size_t)tok * a->top_k + i) * a->latent;
            t.token[t.pairs] = (uint8_t)tok;
            ++t.pairs;
            ++used;
        }
        if (used == 0u) {
            continue;
        }
        _Alignas(64) float xq[NEMO_MAX_LATENT];
        for (uint32_t i = 0; i < a->latent; ++i) {
            xq[i] = a->io_x[(size_t)tok * a->latent + i];
        }
        if ((a->flags & NEMO_FLAG_ACT_QUANT) != 0u) {
            for (uint32_t i = 0; i < a->latent; i += 32u) {
                nemo_act_quant32(xq + i);
            }
        }
#if NEMO_BF16_DOT
        nemo_to_bf16(xq, a->latent, g_xb[tok]);
#else
        nemo_split_half(xq, a->latent, g_xe[tok], g_xo[tok]);
#endif
    }
    if (t.pairs == 0u) {
        return 0;
    }
    ctx->parallel_steal(ctx->pool_handle, t.pairs * (a->hidden / NEMO_ROWS_A), nemo_task_w1, &t);
    if ((a->flags & NEMO_FLAG_W2_COLS) == 0u) {
        ctx->parallel_steal(ctx->pool_handle, t.pairs * (a->latent / NEMO_ROWS_B), nemo_task_w2, &t);
        return 0;
    }
    ctx->parallel_steal(ctx->pool_handle, t.pairs * NEMO_SEGMENTS, nemo_task_w2_cols, &t);
    for (uint32_t p = 0; p < t.pairs; ++p) {
        for (uint32_t r = 0; r < a->latent; r += 16u) {
            const __m512 lo = _mm512_add_ps(_mm512_load_ps(g_seg[p][0] + r), _mm512_load_ps(g_seg[p][1] + r));
            const __m512 hi = _mm512_add_ps(_mm512_load_ps(g_seg[p][2] + r), _mm512_load_ps(g_seg[p][3] + r));
            _mm512_storeu_ps(t.y[p] + r, _mm512_add_ps(lo, hi));
        }
    }
    return 0;
}
