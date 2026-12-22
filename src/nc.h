/* nemochonk internals: the kernels of src/kern_mx.c and the pieces src/nc.c shares with
 * its benches. The public surface stays include/me.h (me_forward_*). */
#ifndef ME_NC_H
#define ME_NC_H

#include "me.h"

#include <stddef.h>
#include <stdint.h>

/* --- scalars */
float me_e8m0_half(uint8_t e);
float me_f16_to_f32(uint16_t h);
uint16_t me_f32_to_f16(float f);

/* --- activation operands */
/* Q8_0 activations: q[K] int8, d[K/32] block scales (already through fp16). */
void me_q8a_row(const float *restrict x, long K, int8_t *restrict q, float *restrict d);
void me_q8a_rows(const float *x, long ldx, long T, long K, int8_t *q, float *d);
/* bf16-rounded activations, kept in f32. */
void me_bf16a_row(const float *restrict x, long K, float *restrict xb);

/* --- matrix walks: rows [r0,r1) of W against T token rows; y[t*ldy + r] */
void me_mm_mxfp4(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                 const float *d, int T, float *y, long ldy);
void me_mm_iq4nl(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                 const float *d, int T, float *y, long ldy);
double me_dot_iq4nl_ref(const void *row, const int8_t *q, const float *d, long K);
void me_mm_q8_0(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                const float *d, int T, float *y, long ldy);
void me_mm_bf16(const void *W, size_t row_bytes, long r0, long r1, long K, const float *xb,
                long ldx, int T, float *y, long ldy);
void me_mm_f32(const void *W, size_t row_bytes, long r0, long r1, long K, const float *x,
               long ldx, int T, float *y, long ldy);

/* --- Q8S: int8, one f32 scale per 256 (the load-time copies' format) */
#define ME_Q8S 200 /* not a GGUF type: this engine's own */
void me_q8s_row(const float *restrict x, long K, int8_t *restrict q, float *restrict d);
void me_q8s_from_bf16(const uint16_t *src, void *dst, long K);
void me_q8s_from_q8_0(const void *src, void *dst, long K);
double me_dot_q8s_ref(const void *row, const int8_t *q, const float *d, long K);
void me_mm_q8s(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
               const float *d, int T, float *y, long ldy);

void me_mm_mxfp4s(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                  const float *d, int T, float *y, long ldy);
void me_mm_mxfp4r(const void *W, size_t row_bytes, long r0, long r1, long K, const int8_t *q,
                  const float *d, int T, float *y, long ldy);
double me_dot_mxfp4s_ref(const void *row, const int8_t *q, const float *d, long K);

/* --- references and conversions */
double me_dot_mxfp4_ref(const void *row, const int8_t *q, const float *d, long K);
double me_dot_q8a_q8_0_ref(const void *row, const int8_t *q, const float *d, long K);
double me_dot_bf16_ref2(const uint16_t *w, const float *xb, long K);
void me_dequant_mxfp4(const void *row, float *dst, long K);
void me_q8_0_from_bf16(const uint16_t *src, void *dst, long K);

#endif
