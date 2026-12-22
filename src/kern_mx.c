/* The matrix kernels the nemochonk checkpoint needs, each one ggml's arithmetic.
 *
 * The file's weights arrive in four forms (docs/ARCH.md §1): MXFP4 experts, BF16 dense
 * matrices (UD-Q8_K_XL) or Q8_0 dense matrices (UD-Q4_K_XL and the load-time copies), and
 * F32 routers. What the reference engine does with the activations depends on the form,
 * because ggml converts the right-hand operand of a matmul to the weight type's
 * `vec_dot_type` before the dot:
 *
 *   MXFP4, Q8_0  activations quantised to Q8_0 (32 values, fp16 scale amax/127, round to
 *                nearest even - the x86 quantize_row_q8_0), integer dot per block, the two
 *                scales applied once per block in f32;
 *   BF16         activations rounded to bf16 (nearest even), products and sums in f32;
 *   F32          plain f32.
 *
 * Holding to exactly that is the whole point of the file: the bar (AGENTS.md §0) is the
 * reference engine's numbers on the same file, so a kernel that is "more precise" than the
 * reference is a kernel that answers differently. Summation order is the only freedom taken.
 *
 * Every kernel walks an output row range [r0, r1) for T token rows and writes
 * y[t * ldy + r]; threading is the caller's (src/nc.c splits rows over the pool).
 */
#include "nc.h"

#include <math.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------ scalars */

/* ggml_e8m0_to_fp32_half: 2^(e-128), with the two smallest exponents as denormals. The
 * table is the function, evaluated once. */
static float e8m0_half[256];
static const int8_t kv_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void e8m0_init(void) {
    static int done;
    if (done)
        return;
    for (int x = 0; x < 256; x++) {
        uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
        memcpy(&e8m0_half[x], &bits, 4);
    }
    done = 1;
}

float me_e8m0_half(uint8_t e) {
    e8m0_init();
    return e8m0_half[e];
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (!m) {
            u = s;
        } else {
            float f = ldexpf((float)m, -24);
            memcpy(&u, &f, 4);
            u |= s;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

static inline uint16_t f32_to_f16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, 0); /* round to nearest even, as GGML_CPU_FP32_TO_FP16 on F16C */
#else
#error "me needs F16C (build with -march=native on the target host)"
#endif
}

float me_f16_to_f32(uint16_t h) { return f16_to_f32(h); }
uint16_t me_f32_to_f16(float f) { return f32_to_f16(f); }

static inline float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if (((u >> 23) & 0xffu) == 0xffu && (u & 0x7fffffu)) {
        u = (u | 0x00400000u) & 0xffff0000u; /* NaN stays NaN */
    } else {
        u += 0x7fffu + ((u >> 16) & 1u);
        u &= 0xffff0000u;
    }
    memcpy(&x, &u, 4);
    return x;
}

/* ---------------------------------------------------------- activations */

/* ggml's x86 quantize_row_q8_0 for one row of K values (K % 32 == 0): d = amax / 127 kept
 * as fp16, q = round_even(x * 127 / amax). The scale handed on is the fp16 one widened,
 * which is what the dot product multiplies by. */
void me_q8a_row(const float *restrict x, long K, int8_t *restrict q, float *restrict d) {
    const long nb = K / 32;
    for (long b = 0; b < nb; b++) {
        const float *xb = x + 32 * b;
#if defined(__AVX2__)
        __m256 v0 = _mm256_loadu_ps(xb), v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        const __m256 sm = _mm256_set1_ps(-0.0f);
        __m256 mx = _mm256_andnot_ps(sm, v0);
        mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, v1));
        mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, v2));
        mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, v3));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(mx, 1), _mm256_castps256_ps128(mx));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        d[b] = f16_to_f32(f32_to_f16(amax / 127.f));
        const __m256 id = _mm256_set1_ps(amax != 0.0f ? 127.f / amax : 0.0f);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC);
        __m256i i0 = _mm256_cvtps_epi32(v0), i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2), i3 = _mm256_cvtps_epi32(v3);
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        /* the packs interleave 128-bit lanes; this puts the 32 bytes back in order */
        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)(q + 32 * b), i0);
#else
        float amax = 0;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(xb[j]));
        d[b] = f16_to_f32(f32_to_f16(amax / 127.f));
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
        for (int j = 0; j < 32; j++)
            q[32 * b + j] = (int8_t)nearbyintf(xb[j] * id);
#endif
    }
}

void me_q8a_rows(const float *x, long ldx, long T, long K, int8_t *q, float *d) {
    for (long t = 0; t < T; t++)
        me_q8a_row(x + t * ldx, K, q + t * K, d + t * (K / 32));
}

/* The bf16 operand ggml's BF16 matmul multiplies by: each value rounded to bf16, kept in
 * f32 so the walk below needs no conversion of its own. */
void me_bf16a_row(const float *restrict x, long K, float *restrict xb) {
    long k = 0;
#if defined(__AVX2__)
    const __m256i r7 = _mm256_set1_epi32(0x7fff), one = _mm256_set1_epi32(1);
    const __m256i hi = _mm256_set1_epi32((int)0xffff0000u);
    for (; k + 8 <= K; k += 8) {
        __m256i u = _mm256_castps_si256(_mm256_loadu_ps(x + k));
        /* NaN never reaches an activation the engine has not already flagged, so the
         * vector form takes the plain rounding; the scalar tail keeps the NaN guard. */
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        u = _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(r7, lsb)), hi);
        _mm256_storeu_ps(xb + k, _mm256_castsi256_ps(u));
    }
#endif
    for (; k < K; k++)
        xb[k] = bf16_round(x[k]);
}

/* ------------------------------------------------------------- int8 dots */

#if defined(__AVX2__)
/* 32 signed bytes against 32 signed bytes, eight int32 partial sums. */
static inline __m256i dot_s8(__m256i w, __m256i x) {
#if defined(__AVXVNNIINT8__)
    return _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, x);
#elif defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(w, w),
                                   _mm256_sign_epi8(x, w));
#else
    const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
#endif
}

static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline __m256i mxfp4_decode(const uint8_t *qs, __m256i lut) {
    const __m128i v = _mm_loadu_si128((const __m128i *)qs);
    const __m128i m = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
    return _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo));
}
#endif

/* MXFP4 rows [r0, r1) against T token rows of Q8_0 activations. A block is decoded once
 * and spent on up to four token rows before the next; the per-block f32 accumulation is
 * ggml_vec_dot_mxfp4_q8_0's, lane-parallel. */
void me_mm_mxfp4(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                 const float *d, int T, float *y, long ldy) {
    e8m0_init();
    const long nb = K / 32;
#if defined(__AVX2__)
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kv_mxfp4));
    for (long r = r0; r < r1; r++) {
        const me_block_mxfp4 *w = (const me_block_mxfp4 *)((const uint8_t *)W + (size_t)r * row_bytes);
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            const int8_t *q0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const __m256i wv = mxfp4_decode(w[b].qs, lut);
                const float ws = e8m0_half[w[b].e];
#define ME_MX_TOK(A, J)                                                                            \
    A = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[(J) * nb + b]),                                     \
                        _mm256_cvtepi32_ps(dot_s8(wv, _mm256_loadu_si256(                          \
                                                          (const __m256i *)(q0 + (J) * K + 32 * b)))), \
                        A)
                ME_MX_TOK(a0, 0);
                ME_MX_TOK(a1, 1);
                ME_MX_TOK(a2, 2);
                ME_MX_TOK(a3, 3);
            }
            y[(size_t)(t0 + 0) * ldy + r] = hsum8(a0);
            y[(size_t)(t0 + 1) * ldy + r] = hsum8(a1);
            y[(size_t)(t0 + 2) * ldy + r] = hsum8(a2);
            y[(size_t)(t0 + 3) * ldy + r] = hsum8(a3);
        }
        for (; t0 < T; t0++) {
            __m256 a0 = _mm256_setzero_ps();
            const int8_t *q0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const __m256i wv = mxfp4_decode(w[b].qs, lut);
                const float ws = e8m0_half[w[b].e];
                ME_MX_TOK(a0, 0);
            }
            y[(size_t)t0 * ldy + r] = hsum8(a0);
        }
#undef ME_MX_TOK
    }
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++)
            y[(size_t)t * ldy + r] = (float)me_dot_mxfp4_ref(
                (const uint8_t *)W + (size_t)r * row_bytes, q + (size_t)t * K, d + (size_t)t * nb, K);
#endif
}

/* IQ4_NL rows against Q8_0 activations: the MXFP4 walk with IQ4_NL's codebook and an fp16
 * scale per block. Used for the draft head's 4-bit copy of its output matrix, where the
 * bytes a draft reads are the cost and the draft's precision only moves its accept rate. */
static const int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

void me_mm_iq4nl(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                 const float *d, int T, float *y, long ldy) {
    const long nb = K / 32;
#if defined(__AVX2__)
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kv_iq4nl));
    for (long r = r0; r < r1; r++) {
        const me_block_iq4_nl *w = (const me_block_iq4_nl *)((const uint8_t *)W + (size_t)r * row_bytes);
        for (int t0 = 0; t0 < T; t0++) {
            __m256 a0 = _mm256_setzero_ps();
            const int8_t *q0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const __m256i wv = mxfp4_decode(w[b].qs, lut);
                const float ws = f16_to_f32(w[b].d.d);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[b]),
                                     _mm256_cvtepi32_ps(dot_s8(wv, _mm256_loadu_si256((const __m256i *)(q0 + 32 * b)))), a0);
            }
            y[(size_t)t0 * ldy + r] = hsum8(a0);
        }
    }
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++)
            y[(size_t)t * ldy + r] = (float)me_dot_iq4nl_ref((const uint8_t *)W + (size_t)r * row_bytes,
                                                             q + (size_t)t * K, d + (size_t)t * nb, K);
#endif
}

double me_dot_iq4nl_ref(const void *row, const int8_t *q, const float *d, long K) {
    const me_block_iq4_nl *w = (const me_block_iq4_nl *)row;
    double s = 0;
    for (long b = 0; b < K / 32; b++) {
        long si = 0;
        for (int j = 0; j < 16; j++) {
            si += (long)q[32 * b + j] * kv_iq4nl[w[b].qs[j] & 0xf];
            si += (long)q[32 * b + j + 16] * kv_iq4nl[w[b].qs[j] >> 4];
        }
        s += (double)f16_to_f32(w[b].d.d) * d[b] * (double)si;
    }
    return s;
}

/* Q8_0 rows against Q8_0 activations: ggml_vec_dot_q8_0_q8_0. */
void me_mm_q8_0(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                const float *d, int T, float *y, long ldy) {
    const long nb = K / 32;
#if defined(__AVX2__)
    for (long r = r0; r < r1; r++) {
        const me_block_q8_0 *w = (const me_block_q8_0 *)((const uint8_t *)W + (size_t)r * row_bytes);
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            const int8_t *q0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *)w[b].qs);
                const float ws = f16_to_f32(w[b].d.d);
#define ME_Q8_TOK(A, J)                                                                            \
    A = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[(J) * nb + b]),                                     \
                        _mm256_cvtepi32_ps(dot_s8(wv, _mm256_loadu_si256(                          \
                                                          (const __m256i *)(q0 + (J) * K + 32 * b)))), \
                        A)
                ME_Q8_TOK(a0, 0);
                ME_Q8_TOK(a1, 1);
                ME_Q8_TOK(a2, 2);
                ME_Q8_TOK(a3, 3);
            }
            y[(size_t)(t0 + 0) * ldy + r] = hsum8(a0);
            y[(size_t)(t0 + 1) * ldy + r] = hsum8(a1);
            y[(size_t)(t0 + 2) * ldy + r] = hsum8(a2);
            y[(size_t)(t0 + 3) * ldy + r] = hsum8(a3);
        }
        for (; t0 < T; t0++) {
            __m256 a0 = _mm256_setzero_ps();
            const int8_t *q0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *)w[b].qs);
                const float ws = f16_to_f32(w[b].d.d);
                ME_Q8_TOK(a0, 0);
            }
            y[(size_t)t0 * ldy + r] = hsum8(a0);
        }
#undef ME_Q8_TOK
    }
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++)
            y[(size_t)t * ldy + r] = (float)me_dot_q8a_q8_0_ref(
                (const uint8_t *)W + (size_t)r * row_bytes, q + (size_t)t * K, d + (size_t)t * nb, K);
#endif
}

/* ------------------------------------------------------------- Q8S walks
 *
 * The load-time copies' own format: int8 with one f32 scale per 256 values (ggml's Q8_K
 * granularity), against activations quantised the same way. Eight 32-byte products
 * accumulate in int32 before a scale is applied, where Q8_0 pays a convert and a multiply
 * per 32 values per token row: the dense walks of a prompt chunk are compute-bound, and
 * this is most of their compute. 8.125 bits a weight, under Q8_0's 8.5, so a decode step
 * reads less too. */

void me_q8s_row(const float *restrict x, long K, int8_t *restrict q, float *restrict d) {
    for (long b = 0; b < K / 256; b++) {
        const float *xb = x + 256 * b;
        float amax = 0;
#if defined(__AVX2__)
        __m256 mx = _mm256_setzero_ps();
        const __m256 sm = _mm256_set1_ps(-0.0f);
        for (int j = 0; j < 256; j += 8)
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, _mm256_loadu_ps(xb + j)));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(mx, 1), _mm256_castps256_ps128(mx));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        amax = _mm_cvtss_f32(m4);
        const __m256 id = _mm256_set1_ps(amax != 0.0f ? 127.f / amax : 0.0f);
        for (int j = 0; j < 256; j += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j), id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 8), id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 16), id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 24), id), _MM_ROUND_NEAREST | _MM_FROUND_NO_EXC));
            i0 = _mm256_packs_epi32(i0, i1);
            i2 = _mm256_packs_epi32(i2, i3);
            i0 = _mm256_packs_epi16(i0, i2);
            i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256((__m256i *)(q + 256 * b + j), i0);
        }
#else
        for (int j = 0; j < 256; j++)
            amax = fmaxf(amax, fabsf(xb[j]));
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
        for (int j = 0; j < 256; j++)
            q[256 * b + j] = (int8_t)nearbyintf(xb[j] * id);
#endif
        d[b] = amax / 127.f;
    }
}

/* a weight row: K/256 of { f32 scale, 256 int8 } */
void me_q8s_from_bf16(const uint16_t *src, void *dst, long K) {
    uint8_t *o = dst;
    float x[256];
    for (long b = 0; b < K / 256; b++) {
        for (int j = 0; j < 256; j++) {
            uint32_t u = (uint32_t)src[256 * b + j] << 16;
            memcpy(&x[j], &u, 4);
        }
        float amax = 0;
        for (int j = 0; j < 256; j++)
            amax = fmaxf(amax, fabsf(x[j]));
        const float dd = amax / 127.f, id = dd ? 1.0f / dd : 0.0f;
        memcpy(o, &dd, 4);
        for (int j = 0; j < 256; j++)
            ((int8_t *)(o + 4))[j] = (int8_t)roundf(x[j] * id);
        o += 260;
    }
}

void me_q8s_from_q8_0(const void *src, void *dst, long K) {
    const me_block_q8_0 *w = src;
    uint8_t *o = dst;
    float x[256];
    for (long b = 0; b < K / 256; b++) {
        for (int j = 0; j < 256; j++) {
            const me_block_q8_0 *blk = &w[(256 * b + j) / 32];
            x[j] = f16_to_f32(blk->d.d) * blk->qs[j % 32];
        }
        float amax = 0;
        for (int j = 0; j < 256; j++)
            amax = fmaxf(amax, fabsf(x[j]));
        const float dd = amax / 127.f, id = dd ? 1.0f / dd : 0.0f;
        memcpy(o, &dd, 4);
        for (int j = 0; j < 256; j++)
            ((int8_t *)(o + 4))[j] = (int8_t)roundf(x[j] * id);
        o += 260;
    }
}

double me_dot_q8s_ref(const void *row, const int8_t *q, const float *d, long K) {
    const uint8_t *w = row;
    double s = 0;
    for (long b = 0; b < K / 256; b++) {
        float ws;
        memcpy(&ws, w + 260 * b, 4);
        const int8_t *wq = (const int8_t *)(w + 260 * b + 4);
        long si = 0;
        for (int j = 0; j < 256; j++)
            si += (long)wq[j] * q[256 * b + j];
        s += (double)ws * d[b] * (double)si;
    }
    return s;
}

#if defined(__AVX2__)
static inline __m256i dpb(__m256i acc, __m256i w, __m256i x) {
#if defined(__AVXVNNIINT8__)
    return _mm256_dpbssd_epi32(acc, w, x);
#else
    return _mm256_add_epi32(acc, dot_s8(w, x));
#endif
}
#endif

/* rows [r0, r1) x T token rows: tiles of one row by four tokens, int32 over a super-block */
void me_mm_q8s(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
               const float *d, int T, float *y, long ldy) {
    const long nb = K / 256;
#if defined(__AVX2__)
    long r = r0;
    /* two rows at a time while four-token tiles last: one activation load feeds two
     * products (six loads for eight, against five for four) */
    for (; r + 2 <= r1 && T >= 4; r += 2) {
        const uint8_t *wA = (const uint8_t *)W + (size_t)r * row_bytes, *wB = wA + row_bytes;
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
            __m256 fl[8];
            for (int i = 0; i < 8; i++)
                fl[i] = _mm256_setzero_ps();
            const int8_t *x0 = q + (size_t)t0 * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const int8_t *qa = (const int8_t *)(wA + 260 * b + 4), *qb = (const int8_t *)(wB + 260 * b + 4);
                float sa, sbb;
                memcpy(&sa, wA + 260 * b, 4);
                memcpy(&sbb, wB + 260 * b, 4);
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0;
                const long o = 256 * b;
                for (int j = 0; j < 256; j += 32) {
                    const __m256i va = _mm256_loadu_si256((const __m256i *)(qa + j));
                    const __m256i vb = _mm256_loadu_si256((const __m256i *)(qb + j));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(x0 + o + j));
                    a0 = dpb(a0, va, xv);
                    c0 = dpb(c0, vb, xv);
                    xv = _mm256_loadu_si256((const __m256i *)(x1 + o + j));
                    a1 = dpb(a1, va, xv);
                    c1 = dpb(c1, vb, xv);
                    xv = _mm256_loadu_si256((const __m256i *)(x2 + o + j));
                    a2 = dpb(a2, va, xv);
                    c2 = dpb(c2, vb, xv);
                    xv = _mm256_loadu_si256((const __m256i *)(x3 + o + j));
                    a3 = dpb(a3, va, xv);
                    c3 = dpb(c3, vb, xv);
                }
                fl[0] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[b]), _mm256_cvtepi32_ps(a0), fl[0]);
                fl[1] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[nb + b]), _mm256_cvtepi32_ps(a1), fl[1]);
                fl[2] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[2 * nb + b]), _mm256_cvtepi32_ps(a2), fl[2]);
                fl[3] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[3 * nb + b]), _mm256_cvtepi32_ps(a3), fl[3]);
                fl[4] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[b]), _mm256_cvtepi32_ps(c0), fl[4]);
                fl[5] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[nb + b]), _mm256_cvtepi32_ps(c1), fl[5]);
                fl[6] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[2 * nb + b]), _mm256_cvtepi32_ps(c2), fl[6]);
                fl[7] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[3 * nb + b]), _mm256_cvtepi32_ps(c3), fl[7]);
            }
            for (int i = 0; i < 4; i++) {
                y[(size_t)(t0 + i) * ldy + r] = hsum8(fl[i]);
                y[(size_t)(t0 + i) * ldy + r + 1] = hsum8(fl[4 + i]);
            }
        }
        if (t0 < T) {
            /* the leftover tokens of these two rows: the one-row walk below */
            me_mm_q8s(W, row_bytes, r, r + 2, K, q + (size_t)t0 * K, d + (size_t)t0 * nb, T - t0, y + (size_t)t0 * ldy, ldy);
        }
    }
    for (; r < r1; r++) {
        const uint8_t *w = (const uint8_t *)W + (size_t)r * row_bytes;
        int t0 = 0;
        for (; t0 + 4 <= T; t0 += 4) {
            __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            const int8_t *x0 = q + (size_t)t0 * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const int8_t *wq = (const int8_t *)(w + 260 * b + 4);
                float ws;
                memcpy(&ws, w + 260 * b, 4);
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                const long o = 256 * b;
                for (int j = 0; j < 256; j += 32) {
                    const __m256i wv = _mm256_loadu_si256((const __m256i *)(wq + j));
                    a0 = dpb(a0, wv, _mm256_loadu_si256((const __m256i *)(x0 + o + j)));
                    a1 = dpb(a1, wv, _mm256_loadu_si256((const __m256i *)(x1 + o + j)));
                    a2 = dpb(a2, wv, _mm256_loadu_si256((const __m256i *)(x2 + o + j)));
                    a3 = dpb(a3, wv, _mm256_loadu_si256((const __m256i *)(x3 + o + j)));
                }
                f0 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[b]), _mm256_cvtepi32_ps(a0), f0);
                f1 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[nb + b]), _mm256_cvtepi32_ps(a1), f1);
                f2 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[2 * nb + b]), _mm256_cvtepi32_ps(a2), f2);
                f3 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[3 * nb + b]), _mm256_cvtepi32_ps(a3), f3);
            }
            y[(size_t)(t0 + 0) * ldy + r] = hsum8(f0);
            y[(size_t)(t0 + 1) * ldy + r] = hsum8(f1);
            y[(size_t)(t0 + 2) * ldy + r] = hsum8(f2);
            y[(size_t)(t0 + 3) * ldy + r] = hsum8(f3);
        }
        for (; t0 < T; t0++) {
            __m256 f0 = _mm256_setzero_ps();
            const int8_t *x0 = q + (size_t)t0 * K;
            const float *d0 = d + (size_t)t0 * nb;
            for (long b = 0; b < nb; b++) {
                const int8_t *wq = (const int8_t *)(w + 260 * b + 4);
                float ws;
                memcpy(&ws, w + 260 * b, 4);
                __m256i a0 = _mm256_setzero_si256(), a1 = a0;
                const long o = 256 * b;
                for (int j = 0; j < 256; j += 64) {
                    a0 = dpb(a0, _mm256_loadu_si256((const __m256i *)(wq + j)), _mm256_loadu_si256((const __m256i *)(x0 + o + j)));
                    a1 = dpb(a1, _mm256_loadu_si256((const __m256i *)(wq + j + 32)), _mm256_loadu_si256((const __m256i *)(x0 + o + j + 32)));
                }
                f0 = _mm256_fmadd_ps(_mm256_set1_ps(ws * d0[b]), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), f0);
            }
            y[(size_t)t0 * ldy + r] = hsum8(f0);
        }
    }
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++)
            y[(size_t)t * ldy + r] = (float)me_dot_q8s_ref((const uint8_t *)W + (size_t)r * row_bytes,
                                                          q + (size_t)t * K, d + (size_t)t * nb, K);
#endif
}

/* MXFP4 rows against per-256 activations (me_q8s_row), for the experts of a prompt chunk.
 * A block's scale is a power of two and its values are at most 12, so a block whose exponent
 * is within three of its super-block's largest is decoded with its integers shifted left by
 * the difference (12 << 3 = 96 is still int8) and all of them accumulate in int32 under one
 * scale - no per-block float work, where the Q8_0-operand walk pays a convert and two
 * multiplies per 32 weights per token. A block further down keeps its own scale (exactly). */
#if defined(__AVX2__)
static __m256i lut_sh[4];
static int lut_sh_ready;
static void lut_sh_init(void) {
    if (lut_sh_ready)
        return;
    for (int sh = 0; sh < 4; sh++) {
        int8_t t[16];
        for (int i = 0; i < 16; i++)
            t[i] = (int8_t)(kv_mxfp4[i] * (1 << sh));
        lut_sh[sh] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t));
    }
    lut_sh_ready = 1;
}
#endif

void me_mm_mxfp4s(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                  const float *d, int T, float *y, long ldy) {
    e8m0_init();
    const long nsb = K / 256;
#if defined(__AVX2__)
    lut_sh_init();
    for (long r = r0; r < r1; r++) {
        const me_block_mxfp4 *w = (const me_block_mxfp4 *)((const uint8_t *)W + (size_t)r * row_bytes);
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int tn = T - t0 < 4 ? T - t0 : 4;
            /* a short tile repeats its last row: computed, not stored */
            const int8_t *x0 = q + (size_t)t0 * K;
            const int8_t *x1 = q + (size_t)(t0 + (tn > 1 ? 1 : 0)) * K;
            const int8_t *x2 = q + (size_t)(t0 + (tn > 2 ? 2 : 0)) * K;
            const int8_t *x3 = q + (size_t)(t0 + (tn > 3 ? 3 : 0)) * K;
            const float *e0 = d + (size_t)t0 * nsb;
            const float *e1 = d + (size_t)(t0 + (tn > 1 ? 1 : 0)) * nsb;
            const float *e2 = d + (size_t)(t0 + (tn > 2 ? 2 : 0)) * nsb;
            const float *e3 = d + (size_t)(t0 + (tn > 3 ? 3 : 0)) * nsb;
            __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            for (long sb = 0; sb < nsb; sb++) {
                const me_block_mxfp4 *wb = w + sb * 8;
                int emax = wb[0].e;
                for (int i = 1; i < 8; i++)
                    emax = wb[i].e > emax ? wb[i].e : emax;
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                const long ob = 256 * sb;
                for (int i = 0; i < 8; i++) {
                    const int sh = emax - wb[i].e;
                    const long o = ob + 32 * i;
                    if (__builtin_expect(sh <= 3 && wb[i].e >= 2, 1)) {
                        const __m256i wv = mxfp4_decode(wb[i].qs, lut_sh[3 - sh]);
                        a0 = dpb(a0, wv, _mm256_loadu_si256((const __m256i *)(x0 + o)));
                        a1 = dpb(a1, wv, _mm256_loadu_si256((const __m256i *)(x1 + o)));
                        a2 = dpb(a2, wv, _mm256_loadu_si256((const __m256i *)(x2 + o)));
                        a3 = dpb(a3, wv, _mm256_loadu_si256((const __m256i *)(x3 + o)));
                    } else {
                        const __m256i wv = mxfp4_decode(wb[i].qs, lut_sh[0]);
                        const float ws = e8m0_half[wb[i].e];
                        const __m256i z = _mm256_setzero_si256();
                        f0 = _mm256_fmadd_ps(_mm256_set1_ps(ws * e0[sb]), _mm256_cvtepi32_ps(dpb(z, wv, _mm256_loadu_si256((const __m256i *)(x0 + o)))), f0);
                        f1 = _mm256_fmadd_ps(_mm256_set1_ps(ws * e1[sb]), _mm256_cvtepi32_ps(dpb(z, wv, _mm256_loadu_si256((const __m256i *)(x1 + o)))), f1);
                        f2 = _mm256_fmadd_ps(_mm256_set1_ps(ws * e2[sb]), _mm256_cvtepi32_ps(dpb(z, wv, _mm256_loadu_si256((const __m256i *)(x2 + o)))), f2);
                        f3 = _mm256_fmadd_ps(_mm256_set1_ps(ws * e3[sb]), _mm256_cvtepi32_ps(dpb(z, wv, _mm256_loadu_si256((const __m256i *)(x3 + o)))), f3);
                    }
                }
                const float cs = emax >= 5 ? e8m0_half[emax - 3] : ldexpf(1.0f, emax - 131);
                f0 = _mm256_fmadd_ps(_mm256_set1_ps(cs * e0[sb]), _mm256_cvtepi32_ps(a0), f0);
                f1 = _mm256_fmadd_ps(_mm256_set1_ps(cs * e1[sb]), _mm256_cvtepi32_ps(a1), f1);
                f2 = _mm256_fmadd_ps(_mm256_set1_ps(cs * e2[sb]), _mm256_cvtepi32_ps(a2), f2);
                f3 = _mm256_fmadd_ps(_mm256_set1_ps(cs * e3[sb]), _mm256_cvtepi32_ps(a3), f3);
            }
            y[(size_t)t0 * ldy + r] = hsum8(f0);
            if (tn > 1) y[(size_t)(t0 + 1) * ldy + r] = hsum8(f1);
            if (tn > 2) y[(size_t)(t0 + 2) * ldy + r] = hsum8(f2);
            if (tn > 3) y[(size_t)(t0 + 3) * ldy + r] = hsum8(f3);
        }
    }
#else
    (void)W; (void)row_bytes; (void)r0; (void)r1; (void)q; (void)d; (void)T; (void)y; (void)ldy; (void)nsb;
#endif
}

/* The same product with each row decoded once: a row whose blocks all sit within three
 * exponents of their super-block's largest (every row of this checkpoint's experts - measured)
 * becomes int8 under one scale per 256, and then every token tile is the Q8S walk: one weight
 * load and one VNNI product per 32 values per token, no decode, no per-block float work. A
 * row that does not fit takes me_mm_mxfp4s, which is exact for any row. */
#if defined(__AVX2__)
/* one MXFP4 row as int8 under a scale per 256 (exact when every block is within three
 * exponents of its super-block's top); 0 when it is not */
static int mxfp4_row_decode(const me_block_mxfp4 *w, long K, int8_t *wq, float *cs) {
    const long nsb = K / 256;
    if (K > 8192)
        return 0;
    for (long sb = 0; sb < nsb; sb++) {
        const me_block_mxfp4 *wb = w + sb * 8;
        int emax = wb[0].e;
        for (int i = 1; i < 8; i++)
            emax = wb[i].e > emax ? wb[i].e : emax;
        for (int i = 0; i < 8; i++) {
            const int sh = emax - wb[i].e;
            if (sh > 3 || wb[i].e < 2)
                return 0;
            _mm256_store_si256((__m256i *)(wq + 256 * sb + 32 * i), mxfp4_decode(wb[i].qs, lut_sh[3 - sh]));
        }
        cs[sb] = emax >= 5 ? e8m0_half[emax - 3] : ldexpf(1.0f, emax - 131);
    }
    return 1;
}
#endif

/* The same product with each row decoded once: a row whose blocks all sit within three
 * exponents of their super-block's largest (every row of this checkpoint's experts - measured)
 * becomes int8 under one scale per 256, and then every token tile is the Q8S walk, two rows
 * at a time sharing the activation loads. A row that does not fit takes me_mm_mxfp4s, which
 * is exact for any row. */
void me_mm_mxfp4r(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                  const float *d, int T, float *y, long ldy) {
    e8m0_init();
    const long nsb = K / 256;
#if defined(__AVX2__)
    lut_sh_init();
    int8_t wa[8192] __attribute__((aligned(32))), wb2[8192] __attribute__((aligned(32)));
    float ca[32], cb[32];
    long r = r0;
    while (r < r1) {
        const me_block_mxfp4 *w0 = (const me_block_mxfp4 *)((const uint8_t *)W + (size_t)r * row_bytes);
        if (!mxfp4_row_decode(w0, K, wa, ca)) {
            me_mm_mxfp4s(W, row_bytes, r, r + 1, K, q, d, T, y, ldy);
            r++;
            continue;
        }
        int two = 0;
        if (r + 1 < r1 && T >= 4) {
            const me_block_mxfp4 *w1 = (const me_block_mxfp4 *)((const uint8_t *)W + (size_t)(r + 1) * row_bytes);
            two = mxfp4_row_decode(w1, K, wb2, cb);
        }
        int t0 = 0;
        if (two) {
            for (; t0 + 4 <= T; t0 += 4) {
                __m256 fl[8];
                for (int i = 0; i < 8; i++)
                    fl[i] = _mm256_setzero_ps();
                const int8_t *x0 = q + (size_t)t0 * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
                const float *d0 = d + (size_t)t0 * nsb;
                for (long sb = 0; sb < nsb; sb++) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0;
                    const long o = 256 * sb;
                    for (int j = 0; j < 256; j += 32) {
                        const __m256i va = _mm256_load_si256((const __m256i *)(wa + o + j));
                        const __m256i vb = _mm256_load_si256((const __m256i *)(wb2 + o + j));
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(x0 + o + j));
                        a0 = dpb(a0, va, xv); c0 = dpb(c0, vb, xv);
                        xv = _mm256_loadu_si256((const __m256i *)(x1 + o + j));
                        a1 = dpb(a1, va, xv); c1 = dpb(c1, vb, xv);
                        xv = _mm256_loadu_si256((const __m256i *)(x2 + o + j));
                        a2 = dpb(a2, va, xv); c2 = dpb(c2, vb, xv);
                        xv = _mm256_loadu_si256((const __m256i *)(x3 + o + j));
                        a3 = dpb(a3, va, xv); c3 = dpb(c3, vb, xv);
                    }
                    const float sa = ca[sb], sbb = cb[sb];
                    fl[0] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[sb]), _mm256_cvtepi32_ps(a0), fl[0]);
                    fl[1] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[nsb + sb]), _mm256_cvtepi32_ps(a1), fl[1]);
                    fl[2] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[2 * nsb + sb]), _mm256_cvtepi32_ps(a2), fl[2]);
                    fl[3] = _mm256_fmadd_ps(_mm256_set1_ps(sa * d0[3 * nsb + sb]), _mm256_cvtepi32_ps(a3), fl[3]);
                    fl[4] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[sb]), _mm256_cvtepi32_ps(c0), fl[4]);
                    fl[5] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[nsb + sb]), _mm256_cvtepi32_ps(c1), fl[5]);
                    fl[6] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[2 * nsb + sb]), _mm256_cvtepi32_ps(c2), fl[6]);
                    fl[7] = _mm256_fmadd_ps(_mm256_set1_ps(sbb * d0[3 * nsb + sb]), _mm256_cvtepi32_ps(c3), fl[7]);
                }
                for (int i = 0; i < 4; i++) {
                    y[(size_t)(t0 + i) * ldy + r] = hsum8(fl[i]);
                    y[(size_t)(t0 + i) * ldy + r + 1] = hsum8(fl[4 + i]);
                }
            }
        }
        /* what is left: the tail tokens of a pair, or a lone row's every token */
        for (int rr = 0; rr < (two ? 2 : 1); rr++) {
            const int8_t *wq = rr ? wb2 : wa;
            const float *cs = rr ? cb : ca;
            int t1 = t0;
            for (; t1 + 4 <= T; t1 += 4) {
                __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
                const int8_t *x0 = q + (size_t)t1 * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
                const float *d0 = d + (size_t)t1 * nsb;
                for (long sb = 0; sb < nsb; sb++) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                    const long o = 256 * sb;
                    for (int j = 0; j < 256; j += 32) {
                        const __m256i wv = _mm256_load_si256((const __m256i *)(wq + o + j));
                        a0 = dpb(a0, wv, _mm256_loadu_si256((const __m256i *)(x0 + o + j)));
                        a1 = dpb(a1, wv, _mm256_loadu_si256((const __m256i *)(x1 + o + j)));
                        a2 = dpb(a2, wv, _mm256_loadu_si256((const __m256i *)(x2 + o + j)));
                        a3 = dpb(a3, wv, _mm256_loadu_si256((const __m256i *)(x3 + o + j)));
                    }
                    const float c = cs[sb];
                    f0 = _mm256_fmadd_ps(_mm256_set1_ps(c * d0[sb]), _mm256_cvtepi32_ps(a0), f0);
                    f1 = _mm256_fmadd_ps(_mm256_set1_ps(c * d0[nsb + sb]), _mm256_cvtepi32_ps(a1), f1);
                    f2 = _mm256_fmadd_ps(_mm256_set1_ps(c * d0[2 * nsb + sb]), _mm256_cvtepi32_ps(a2), f2);
                    f3 = _mm256_fmadd_ps(_mm256_set1_ps(c * d0[3 * nsb + sb]), _mm256_cvtepi32_ps(a3), f3);
                }
                y[(size_t)(t1 + 0) * ldy + r + rr] = hsum8(f0);
                y[(size_t)(t1 + 1) * ldy + r + rr] = hsum8(f1);
                y[(size_t)(t1 + 2) * ldy + r + rr] = hsum8(f2);
                y[(size_t)(t1 + 3) * ldy + r + rr] = hsum8(f3);
            }
            for (; t1 < T; t1++) {
                __m256 f0 = _mm256_setzero_ps();
                const int8_t *x0 = q + (size_t)t1 * K;
                for (long sb = 0; sb < nsb; sb++) {
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0;
                    const long o = 256 * sb;
                    for (int j = 0; j < 256; j += 64) {
                        a0 = dpb(a0, _mm256_load_si256((const __m256i *)(wq + o + j)), _mm256_loadu_si256((const __m256i *)(x0 + o + j)));
                        a1 = dpb(a1, _mm256_load_si256((const __m256i *)(wq + o + j + 32)), _mm256_loadu_si256((const __m256i *)(x0 + o + j + 32)));
                    }
                    f0 = _mm256_fmadd_ps(_mm256_set1_ps(cs[sb] * d[(size_t)t1 * nsb + sb]), _mm256_cvtepi32_ps(_mm256_add_epi32(a0, a1)), f0);
                }
                y[(size_t)t1 * ldy + r + rr] = hsum8(f0);
            }
        }
        r += two ? 2 : 1;
    }
#else
    me_mm_mxfp4s(W, row_bytes, r0, r1, K, q, d, T, y, ldy);
#endif
}

/* reference: the MXFP4 row's exact values against the per-256 operand */
double me_dot_mxfp4s_ref(const void *row, const int8_t *q, const float *d, long K) {
    e8m0_init();
    const me_block_mxfp4 *w = (const me_block_mxfp4 *)row;
    double s = 0;
    for (long b = 0; b < K / 32; b++) {
        long si = 0;
        for (int j = 0; j < 16; j++) {
            si += (long)q[32 * b + j] * kv_mxfp4[w[b].qs[j] & 0xf];
            si += (long)q[32 * b + j + 16] * kv_mxfp4[w[b].qs[j] >> 4];
        }
        s += (double)e8m0_half[w[b].e] * d[b / 8] * (double)si;
    }
    return s;
}

/* ----------------------------------------------------------- float walks */

#if defined(__AVX2__)
static inline __m256 ld_bf16(const uint16_t *p) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}

/* R weight rows by NT token rows, the accumulators in registers: R*NT + R <= 16. */
#define ME_FTILE(NAME, WT, LOADW, R, NT)                                                            \
    static inline void NAME(const WT *const *w, const float *const *x, long K, float *const *y) {  \
        __m256 acc[R][NT];                                                                          \
        for (int i = 0; i < R; i++)                                                                 \
            for (int j = 0; j < NT; j++)                                                            \
                acc[i][j] = _mm256_setzero_ps();                                                    \
        for (long k = 0; k < K; k += 8) {                                                           \
            __m256 wv[R];                                                                           \
            for (int i = 0; i < R; i++)                                                             \
                wv[i] = LOADW(w[i] + k);                                                            \
            for (int j = 0; j < NT; j++) {                                                          \
                const __m256 xv = _mm256_loadu_ps(x[j] + k);                                        \
                for (int i = 0; i < R; i++)                                                         \
                    acc[i][j] = _mm256_fmadd_ps(wv[i], xv, acc[i][j]);                              \
            }                                                                                       \
        }                                                                                           \
        for (int i = 0; i < R; i++)                                                                 \
            for (int j = 0; j < NT; j++)                                                            \
                y[j][i] = hsum8(acc[i][j]);                                                         \
    }

ME_FTILE(bf16_t3x4, uint16_t, ld_bf16, 3, 4)
ME_FTILE(bf16_t1x4, uint16_t, ld_bf16, 1, 4)
ME_FTILE(bf16_t3x1, uint16_t, ld_bf16, 3, 1)
ME_FTILE(bf16_t1x1, uint16_t, ld_bf16, 1, 1)
ME_FTILE(f32_t3x4, float, _mm256_loadu_ps, 3, 4)
ME_FTILE(f32_t1x4, float, _mm256_loadu_ps, 1, 4)
ME_FTILE(f32_t3x1, float, _mm256_loadu_ps, 3, 1)
ME_FTILE(f32_t1x1, float, _mm256_loadu_ps, 1, 1)

#define ME_FWALK(NAME, WT, T3x4, T1x4, T3x1, T1x1)                                                  \
    void NAME(const void *W, size_t row_bytes, long r0, long r1, long K, const float *x, long ldx, \
              int T, float *y, long ldy) {                                                         \
        long r = r0;                                                                                \
        for (; r < r1; r += 3) {                                                                    \
            const int R = r1 - r >= 3 ? 3 : 1;                                                      \
            for (int i = 0; i < 3 && r + i < r1; i += (R == 3 ? 3 : 1)) {                           \
                const long rr = r + i;                                                              \
                const WT *w[3] = {(const WT *)((const uint8_t *)W + (size_t)rr * row_bytes),        \
                                  (const WT *)((const uint8_t *)W + (size_t)(rr + 1) * row_bytes),  \
                                  (const WT *)((const uint8_t *)W + (size_t)(rr + 2) * row_bytes)}; \
                int t = 0;                                                                          \
                for (; t + 4 <= T; t += 4) {                                                        \
                    const float *xs[4] = {x + (size_t)t * ldx, x + (size_t)(t + 1) * ldx,           \
                                          x + (size_t)(t + 2) * ldx, x + (size_t)(t + 3) * ldx};    \
                    float *ys[4] = {y + (size_t)t * ldy + rr, y + (size_t)(t + 1) * ldy + rr,       \
                                    y + (size_t)(t + 2) * ldy + rr, y + (size_t)(t + 3) * ldy + rr};\
                    if (R == 3)                                                                     \
                        T3x4(w, xs, K, ys);                                                         \
                    else                                                                            \
                        T1x4(w, xs, K, ys);                                                         \
                }                                                                                   \
                for (; t < T; t++) {                                                                \
                    const float *xs[1] = {x + (size_t)t * ldx};                                     \
                    float *ys[1] = {y + (size_t)t * ldy + rr};                                      \
                    if (R == 3)                                                                     \
                        T3x1(w, xs, K, ys);                                                         \
                    else                                                                            \
                        T1x1(w, xs, K, ys);                                                         \
                }                                                                                   \
                if (R == 3)                                                                         \
                    break;                                                                          \
            }                                                                                       \
            if (R != 3)                                                                             \
                break;                                                                              \
        }                                                                                           \
    }

ME_FWALK(me_mm_bf16_avx, uint16_t, bf16_t3x4, bf16_t1x4, bf16_t3x1, bf16_t1x1)
ME_FWALK(me_mm_f32_avx, float, f32_t3x4, f32_t1x4, f32_t3x1, f32_t1x1)
#endif

/* BF16 rows against activations already rounded to bf16 (me_bf16a_row). K % 8 == 0. */
void me_mm_bf16(const void *W, size_t row_bytes, long r0, long r1, long K, const float *xb,
                long ldx, int T, float *y, long ldy) {
#if defined(__AVX2__)
    me_mm_bf16_avx(W, row_bytes, r0, r1, K, xb, ldx, T, y, ldy);
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++)
            y[(size_t)t * ldy + r] = (float)me_dot_bf16_ref2(
                (const uint16_t *)((const uint8_t *)W + (size_t)r * row_bytes), xb + (size_t)t * ldx, K);
#endif
}

/* F32 rows against f32 activations. K % 8 == 0. */
void me_mm_f32(const void *W, size_t row_bytes, long r0, long r1, long K, const float *x,
               long ldx, int T, float *y, long ldy) {
#if defined(__AVX2__)
    me_mm_f32_avx(W, row_bytes, r0, r1, K, x, ldx, T, y, ldy);
#else
    for (long r = r0; r < r1; r++)
        for (int t = 0; t < T; t++) {
            const float *w = (const float *)((const uint8_t *)W + (size_t)r * row_bytes);
            double s = 0;
            for (long k = 0; k < K; k++)
                s += (double)w[k] * x[(size_t)t * ldx + k];
            y[(size_t)t * ldy + r] = (float)s;
        }
#endif
}

/* -------------------------------------------------------------- references */

double me_dot_mxfp4_ref(const void *row, const int8_t *q, const float *d, long K) {
    e8m0_init();
    const me_block_mxfp4 *w = (const me_block_mxfp4 *)row;
    double s = 0;
    for (long b = 0; b < K / 32; b++) {
        long si = 0;
        for (int j = 0; j < 16; j++) {
            si += (long)q[32 * b + j] * kv_mxfp4[w[b].qs[j] & 0xf];
            si += (long)q[32 * b + j + 16] * kv_mxfp4[w[b].qs[j] >> 4];
        }
        s += (double)e8m0_half[w[b].e] * d[b] * (double)si;
    }
    return s;
}

double me_dot_q8a_q8_0_ref(const void *row, const int8_t *q, const float *d, long K) {
    const me_block_q8_0 *w = (const me_block_q8_0 *)row;
    double s = 0;
    for (long b = 0; b < K / 32; b++) {
        long si = 0;
        for (int j = 0; j < 32; j++)
            si += (long)q[32 * b + j] * w[b].qs[j];
        s += (double)f16_to_f32(w[b].d.d) * d[b] * (double)si;
    }
    return s;
}

double me_dot_bf16_ref2(const uint16_t *w, const float *xb, long K) {
    double s = 0;
    for (long k = 0; k < K; k++) {
        uint32_t u = (uint32_t)w[k] << 16;
        float f;
        memcpy(&f, &u, 4);
        s += (double)f * xb[k];
    }
    return s;
}

void me_dequant_mxfp4(const void *row, float *dst, long K) {
    e8m0_init();
    const me_block_mxfp4 *w = (const me_block_mxfp4 *)row;
    for (long b = 0; b < K / 32; b++) {
        const float s = e8m0_half[w[b].e];
        for (int j = 0; j < 16; j++) {
            dst[32 * b + j] = s * kv_mxfp4[w[b].qs[j] & 0xf];
            dst[32 * b + j + 16] = s * kv_mxfp4[w[b].qs[j] >> 4];
        }
    }
}

/* Q8_0 from bf16, ggml's quantize_row_q8_0_ref on the widened row: what llama-quantize
 * wrote into UD-Q4_K_XL's dense tensors, byte for byte (docs/ARCH.md §6, checked on two
 * tensors). roundf, not round-to-even: the reference quantiser is the scalar one. */
void me_q8_0_from_bf16(const uint16_t *src, void *dst, long K) {
    me_block_q8_0 *y = (me_block_q8_0 *)dst;
    for (long b = 0; b < K / 32; b++) {
        float x[32], amax = 0;
        for (int j = 0; j < 32; j++) {
            uint32_t u = (uint32_t)src[32 * b + j] << 16;
            memcpy(&x[j], &u, 4);
            amax = fmaxf(amax, fabsf(x[j]));
        }
        const float dd = amax / 127.f, id = dd ? 1.0f / dd : 0.0f;
        y[b].d.d = f32_to_f16(dd);
        for (int j = 0; j < 32; j++)
            y[b].qs[j] = (int8_t)roundf(x[j] * id);
    }
}
