/* The nemochonk kernels (src/kern_mx.c) against their scalar references, then at the
 * shapes a decode step and a prompt chunk hand them, on the pool.
 *
 *   ./bin/me-bench-mx            correctness + speed
 *   ./bin/me-bench-mx --check    correctness only (make test)
 */
#include "nc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}
static float frand(void) { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0) * 2 - 1); }
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int fails;
static void check(const char *what, double worst, double tol) {
    printf("  %-46s worst rel %.2e  %s\n", what, worst, worst <= tol ? "ok" : "FAIL");
    if (!(worst <= tol))
        fails++;
}

/* ggml's x86 quantize_row_q8_0, spelled out the slow way. */
static void q8a_ref(const float *x, long K, int8_t *q, float *d) {
    for (long b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(x[32 * b + j]));
        d[b] = me_f16_to_f32(me_f32_to_f16(amax / 127.f));
        const float id = amax ? 127.f / amax : 0.f;
        for (int j = 0; j < 32; j++)
            q[32 * b + j] = (int8_t)nearbyintf(x[32 * b + j] * id);
    }
}

typedef struct {
    int kind; /* 0 mxfp4, 1 q8_0, 2 bf16, 3 f32, 4 q8s, 5 mxfp4 x per-256 */
    const void *W;
    size_t rb;
    long rows, K;
    const int8_t *q;
    const float *d, *x;
    int T;
    float *y;
} job;

static void run(void *a, int tid, int nth) {
    job *j = a;
    long per = (j->rows + nth - 1) / nth, r0 = tid * per, r1 = r0 + per > j->rows ? j->rows : r0 + per;
    if (r0 >= r1)
        return;
    switch (j->kind) {
    case 0: me_mm_mxfp4(j->W, j->rb, r0, r1, j->K, j->q, j->d, j->T, j->y, j->rows); break;
    case 1: me_mm_q8_0(j->W, j->rb, r0, r1, j->K, j->q, j->d, j->T, j->y, j->rows); break;
    case 2: me_mm_bf16(j->W, j->rb, r0, r1, j->K, j->x, j->K, j->T, j->y, j->rows); break;
    case 3: me_mm_f32(j->W, j->rb, r0, r1, j->K, j->x, j->K, j->T, j->y, j->rows); break;
    case 4: me_mm_q8s(j->W, j->rb, r0, r1, j->K, j->q, j->d, j->T, j->y, j->rows); break;
    case 5: me_mm_mxfp4r(j->W, j->rb, r0, r1, j->K, j->q, j->d, j->T, j->y, j->rows); break;
    }
}

static void *mkw(int kind, long rows, long K, size_t *rb) {
    const long nb = K / 32;
    *rb = kind == 0 ? nb * 17 : kind == 1 ? nb * 34 : kind == 2 ? K * 2 : kind == 4 ? K / 256 * 260 : K * 4;
    uint8_t *w = aligned_alloc(64, (*rb * rows + 63) / 64 * 64);
    for (long r = 0; r < rows; r++) {
        uint8_t *p = w + *rb * r;
        if (kind == 0) {
            for (long b = 0; b < nb; b++) {
                p[17 * b] = (uint8_t)(118 + rnd() % 8);
                for (int i = 0; i < 16; i++)
                    p[17 * b + 1 + i] = (uint8_t)rnd();
            }
        } else if (kind == 1) {
            for (long b = 0; b < nb; b++) {
                uint16_t h = me_f32_to_f16(0.001f + 0.01f * (frand() + 1));
                memcpy(p + 34 * b, &h, 2);
                for (int i = 0; i < 32; i++)
                    p[34 * b + 2 + i] = (uint8_t)(int8_t)(rnd() % 255 - 127);
            }
        } else if (kind == 2) {
            for (long k = 0; k < K; k++) {
                float f = frand() * 0.05f;
                uint32_t u;
                memcpy(&u, &f, 4);
                ((uint16_t *)p)[k] = (uint16_t)(u >> 16);
            }
        } else if (kind == 4) {
            for (long b = 0; b < K / 256; b++) {
                float dd = 0.001f;
                memcpy(p + 260 * b, &dd, 4);
                for (int i = 0; i < 256; i++)
                    p[260 * b + 4 + i] = (uint8_t)(int8_t)(rnd() % 255 - 127);
            }
        } else {
            for (long k = 0; k < K; k++)
                ((float *)p)[k] = frand() * 0.05f;
        }
    }
    return w;
}

static const char *kname[] = {"MXFP4", "Q8_0", "BF16", "F32", "Q8S", "MXFP4r"};

static void correctness(void) {
    printf("correctness against scalar references\n");
    /* activation quantiser */
    {
        const long K = 4096;
        float *x = malloc(K * 4), d1[128], d2[128];
        int8_t *q1 = malloc(K), *q2 = malloc(K);
        double worst = 0;
        for (int rep = 0; rep < 50; rep++) {
            for (long k = 0; k < K; k++)
                x[k] = frand() * (rep % 7 + 1) * (k % 97 == 0 ? 30 : 1);
            if (rep == 3)
                memset(x, 0, 32 * 4); /* an all-zero block */
            me_q8a_row(x, K, q1, d1);
            q8a_ref(x, K, q2, d2);
            for (long k = 0; k < K; k++)
                if (q1[k] != q2[k])
                    worst = 1;
            for (long b = 0; b < K / 32; b++)
                if (d1[b] != d2[b])
                    worst = 1;
        }
        check("q8_0 activations == ggml quantize_row_q8_0", worst, 0);
        free(x);
        free(q1);
        free(q2);
    }
    /* bf16 rounding */
    {
        float x[1000], xb[1000];
        double worst = 0;
        for (int i = 0; i < 1000; i++)
            x[i] = frand() * 1e3f;
        x[5] = 1.00390625f; /* exactly half an ulp of bf16 above 1: ties to even, 1.0 */
        me_bf16a_row(x, 1000, xb);
        for (int i = 0; i < 1000; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            u &= 0xffff0000u;
            float r;
            memcpy(&r, &u, 4);
            if (r != xb[i])
                worst = 1;
        }
        if (xb[5] != 1.0f)
            worst = 1;
        check("bf16 activations round to nearest even", worst, 0);
    }
    /* matrix walks: every T from 1 to 9, odd row counts */
    for (int kind = 0; kind < 4; kind++) {
        const long rows = 13, K = kind == 0 ? 768 : 3072;
        size_t rb;
        void *W = mkw(kind, rows, K, &rb);
        double worst = 0;
        for (int T = 1; T <= 9; T++) {
            float *x = malloc(sizeof(float) * K * T), *xb = malloc(sizeof(float) * K * T);
            int8_t *q = malloc(K * T);
            float *d = malloc(sizeof(float) * (K / 32) * T), *y = calloc(rows * T, 4);
            for (long i = 0; i < K * T; i++)
                x[i] = frand();
            me_q8a_rows(x, K, T, K, q, d);
            for (int t = 0; t < T; t++)
                me_bf16a_row(x + t * K, K, xb + t * K);
            /* a ragged range [1, rows-1) proves the walk honours both ends */
            if (kind == 0) me_mm_mxfp4(W, rb, 1, rows - 1, K, q, d, T, y, rows);
            if (kind == 1) me_mm_q8_0(W, rb, 1, rows - 1, K, q, d, T, y, rows);
            if (kind == 2) me_mm_bf16(W, rb, 1, rows - 1, K, xb, K, T, y, rows);
            if (kind == 3) me_mm_f32(W, rb, 1, rows - 1, K, x, K, T, y, rows);
            for (int t = 0; t < T; t++)
                for (long r = 0; r < rows; r++) {
                    const uint8_t *row = (const uint8_t *)W + rb * r;
                    double ref = 0, mag = 0;
                    if (kind == 0) ref = me_dot_mxfp4_ref(row, q + t * K, d + t * (K / 32), K);
                    if (kind == 1) ref = me_dot_q8a_q8_0_ref(row, q + t * K, d + t * (K / 32), K);
                    if (kind == 2) ref = me_dot_bf16_ref2((const uint16_t *)row, xb + t * K, K);
                    if (kind == 3)
                        for (long k = 0; k < K; k++)
                            ref += (double)((const float *)row)[k] * x[t * K + k];
                    /* scale of the terms, so a cancelling sum is judged fairly */
                    float wf[4096];
                    if (kind == 0) me_dequant_mxfp4(row, wf, K);
                    for (long k = 0; k < K; k++) {
                        double w = kind == 0 ? wf[k]
                                 : kind == 1 ? me_f16_to_f32(((const me_block_q8_0 *)row)[k / 32].d.d) *
                                                   ((const me_block_q8_0 *)row)[k / 32].qs[k % 32]
                                 : kind == 2 ? (double)me_f16_to_f32(0) + ({
                                       uint32_t u = (uint32_t)((const uint16_t *)row)[k] << 16;
                                       float f;
                                       memcpy(&f, &u, 4);
                                       f;
                                   })
                                             : ((const float *)row)[k];
                        mag += fabs(w * x[t * K + k]);
                    }
                    const double got = y[t * rows + r];
                    if (r == 0 || r == rows - 1) {
                        if (got != 0)
                            worst = 1; /* wrote outside its range */
                        continue;
                    }
                    const double e = fabs(got - ref) / (mag + 1e-30);
                    if (e > worst)
                        worst = e;
                }
            free(x);
            free(xb);
            free(q);
            free(d);
            free(y);
        }
        char what[64];
        snprintf(what, sizeof what, "%s walk, T=1..9, ragged rows", kname[kind]);
        check(what, worst, 1e-6);
        free(W);
    }
}

static void iq4_check(void) {
    const long rows = 11, K = 3072, nb = K / 32;
    size_t rb;
    void *Wq = mkw(1, rows, K, &rb);
    me_block_iq4_nl *W4 = malloc(sizeof(me_block_iq4_nl) * rows * nb);
    me_quant_iq4_nl_q8_0((const me_block_q8_0 *)Wq, W4, (size_t)rows * nb);
    float *x = malloc(4 * K * 3), d[96 * 3], y[33];
    int8_t *q = malloc(K * 3);
    for (long i = 0; i < K * 3; i++)
        x[i] = frand();
    me_q8a_rows(x, K, 3, K, q, d);
    me_mm_iq4nl(W4, nb * sizeof(me_block_iq4_nl), 0, rows, K, q, d, 3, y, rows);
    double worst = 0;
    for (int t = 0; t < 3; t++)
        for (long r = 0; r < rows; r++) {
            const double ref = me_dot_iq4nl_ref((const uint8_t *)W4 + r * nb * sizeof(me_block_iq4_nl), q + t * K, d + t * nb, K);
            const double e = fabs(y[t * rows + r] - ref) / (fabs(ref) + 1e-3);
            if (e > worst)
                worst = e;
        }
    check("IQ4_NL walk (draft head copy)", worst, 1e-4);
    free(Wq); free(W4); free(x); free(q);
}

static void q8s_check(void) {
    const long rows = 13, K = 3072, nb = K / 256;
    uint16_t *wb = malloc(2 * rows * K);
    for (long i = 0; i < rows * K; i++) {
        float f = frand() * 0.05f;
        uint32_t u;
        memcpy(&u, &f, 4);
        wb[i] = (uint16_t)(u >> 16);
    }
    uint8_t *W = malloc(260 * nb * rows);
    for (long r = 0; r < rows; r++)
        me_q8s_from_bf16(wb + r * K, W + r * 260 * nb, K);
    double worst = 0, qerr = 0, qn = 0;
    for (int T = 1; T <= 9; T++) {
        float *x = malloc(4 * K * T), *d = malloc(4 * nb * T), *y = calloc(rows * T, 4);
        int8_t *q = malloc(K * T);
        for (long i = 0; i < K * T; i++)
            x[i] = frand();
        for (int t = 0; t < T; t++)
            me_q8s_row(x + t * K, K, q + t * K, d + t * nb);
        me_mm_q8s(W, 260 * nb, 0, rows, K, q, d, T, y, rows);
        for (int t = 0; t < T; t++)
            for (long r = 0; r < rows; r++) {
                const double ref = me_dot_q8s_ref(W + r * 260 * nb, q + t * K, d + t * nb, K);
                double mag = 0, exact = 0;
                for (long k = 0; k < K; k++) {
                    uint32_t u = (uint32_t)wb[r * K + k] << 16;
                    float wf;
                    memcpy(&wf, &u, 4);
                    mag += fabs(wf * x[t * K + k]);
                    exact += (double)wf * x[t * K + k];
                }
                const double e = fabs(y[t * rows + r] - ref) / (mag + 1e-30);
                if (e > worst)
                    worst = e;
                qerr += (y[t * rows + r] - exact) * (y[t * rows + r] - exact);
                qn += exact * exact;
            }
        free(x); free(d); free(y); free(q);
    }
    check("Q8S walk against its reference, T=1..9", worst, 1e-6);
    printf("  Q8S quantisation error of a dot product (weights and activations): %.2e relative RMS\n", sqrt(qerr / qn));
    free(wb); free(W);
}

static void mxfp4s_check(void) {
    for (int spread = 0; spread < 2; spread++) {
        const long rows = 9, K = 4096, nsb = K / 256;
        size_t rb;
        uint8_t *W = mkw(0, rows, K, &rb);
        if (spread) /* exponents far apart inside a super-block: the per-block path */
            for (long r = 0; r < rows; r++)
                for (long b = 0; b < K / 32; b++)
                    W[r * rb + 17 * b] = (uint8_t)(110 + (rnd() % 20));
        double worst = 0;
        for (int T = 1; T <= 9; T++) {
            float *x = malloc(4 * K * T), *d = malloc(4 * nsb * T), *y = calloc(rows * T, 4);
            int8_t *q = malloc(K * T);
            for (long i = 0; i < K * T; i++)
                x[i] = frand();
            for (int t = 0; t < T; t++)
                me_q8s_row(x + t * K, K, q + t * K, d + t * nsb);
            if (spread == 0)
                me_mm_mxfp4r(W, rb, 0, rows, K, q, d, T, y, rows);
            else
                me_mm_mxfp4s(W, rb, 0, rows, K, q, d, T, y, rows);
            for (int t = 0; t < T; t++)
                for (long r = 0; r < rows; r++) {
                    const double ref = me_dot_mxfp4s_ref(W + r * rb, q + t * K, d + t * nsb, K);
                    float wf[4096];
                    me_dequant_mxfp4(W + r * rb, wf, K);
                    double mag = 0;
                    for (long k2 = 0; k2 < K; k2++)
                        mag += fabs(wf[k2] * x[t * K + k2]);
                    const double e = fabs(y[t * rows + r] - ref) / (mag + 1e-30);
                    if (e > worst)
                        worst = e;
                }
            free(x); free(d); free(y); free(q);
        }
        check(spread ? "MXFP4 x per-256 walk, exponents spread" : "MXFP4 row-decoded walk, T=1..9", worst, 1e-6);
        free(W);
    }
}

static void speed(int nth) {
    printf("\nspeed on %d threads (best of 5)\n", nth);
    printf("  %-6s %-22s %4s %10s %10s %9s\n", "type", "shape (rows x K)", "T", "ms", "GB/s", "GMAC/s");
    struct {
        int kind;
        long rows, K;
        int T;
        const char *what;
    } S[] = {
        {0, 4096 * 10, 768, 1, "10 experts up"},  {0, 768 * 10, 4096, 1, "10 experts down"},
        {2, 9216, 3072, 1, "GDP attn_k"},         {1, 9216, 3072, 1, "GDP attn_k as Q8_0"},
        {2, 262144, 3072, 1, "output head"},      {1, 262144, 3072, 1, "output head Q8_0"},
        {3, 512, 3072, 1, "router F32"},          {2, 9216, 3072, 64, "GDP attn_k, chunk"},
        {1, 9216, 3072, 64, "attn_k Q8_0, chunk"}, {4, 9216, 3072, 64, "attn_k Q8S, chunk"},
        {4, 262144, 3072, 1, "output head Q8S"}, {0, 4096, 768, 12, "one expert up, 12 tok"},
        {5, 4096, 768, 12, "same, per-256 walk"}, {0, 768, 4096, 40, "one expert down, 40 tok"},
        {5, 768, 4096, 40, "same, per-256 walk"},
        {0, 4096 * 8, 768, 40, "8 experts up, 40 tok"}, {5, 4096 * 8, 768, 40, "same, per-256 walk"},
        {0, 768 * 8, 4096, 40, "8 experts down, 40 tok"}, {5, 768 * 8, 4096, 40, "same, per-256 walk"},
    };
    for (size_t i = 0; i < sizeof S / sizeof S[0]; i++) {
        size_t rb;
        void *W = mkw(S[i].kind == 5 ? 0 : S[i].kind, S[i].rows, S[i].K, &rb);
        if (S[i].kind == 5) /* the checkpoint's experts: every block within 3 exponents of its super-block's top */
            for (long r = 0; r < S[i].rows; r++)
                for (long b = 0; b < S[i].K / 32; b++)
                    ((uint8_t *)W)[r * rb + 17 * b] = (uint8_t)(120 + rnd() % 3);
        const long K = S[i].K;
        const int T = S[i].T;
        float *x = malloc(sizeof(float) * K * T), *xb = malloc(sizeof(float) * K * T);
        int8_t *q = malloc(K * T);
        float *d = malloc(sizeof(float) * (K / 32) * T), *y = malloc(sizeof(float) * S[i].rows * T);
        for (long k = 0; k < K * T; k++)
            x[k] = frand();
        if (S[i].kind == 4 || S[i].kind == 5)
            for (int t = 0; t < T; t++)
                me_q8s_row(x + t * K, K, q + t * K, d + t * (K / 256));
        else
            me_q8a_rows(x, K, T, K, q, d);
        for (int t = 0; t < T; t++)
            me_bf16a_row(x + t * K, K, xb + t * K);
        job j = {S[i].kind, W, rb, S[i].rows, K, q, d, S[i].kind == 2 ? xb : x, T, y};
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now();
            me_pool_run(run, &j, nth);
            double t1 = now() - t0;
            if (t1 < best)
                best = t1;
        }
        char shape[40];
        snprintf(shape, sizeof shape, "%ld x %ld", S[i].rows, K);
        printf("  %-6s %-22s %4d %10.3f %10.1f %9.1f   %s\n", kname[S[i].kind], shape, T, best * 1e3,
               rb * S[i].rows / best / 1e9, (double)S[i].rows * K * T / best / 1e9, S[i].what);
        free(W);
        free(x);
        free(xb);
        free(q);
        free(d);
        free(y);
    }
}

int main(int argc, char **argv) {
    int only_check = argc > 1 && !strcmp(argv[1], "--check");
    correctness();
    iq4_check();
    q8s_check();
    mxfp4s_check();
    if (!only_check) {
        int n = getenv("MX_THREADS") ? atoi(getenv("MX_THREADS")) : me_pool_recommended();
        me_pool_init(n, NULL, 0);
        speed(me_pool_size());
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
