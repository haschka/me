/* The nemochonk forward pass (docs/ARCH.md §5), behind the me_forward_* contract that
 * src/engine.c drives.
 *
 * One routine runs every shape the engine asks for: a chunk of T rows, each row a token
 * of some sequence at some position. A prompt is chunks of one sequence; a decode step is
 * a chunk of one; a speculative window is a chunk whose recurrent state is checkpointed at
 * every row boundary; a batched step is a chunk of rows from different sequences. The
 * attention is NoPE, so a position is only ever a causal limit and a cache address.
 *
 * Weights are walked in the form the file stores them (exact, the reference) or, for the
 * dense BF16 matrices, from Q8_0 copies made at open (ME_DENSE=q8): the bytes UD-Q4_K_XL
 * ships, half the traffic of a decode step. The experts are always the file's MXFP4.
 */
#include "nc.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define NC_MAXL 48
#define NC_NS 3         /* hyper-connection streams */
#define NC_TOPK_MAX 16  /* routed experts per token, at most */
#define NC_RB 64        /* rows per dynamic work block in a dense walk */
#define NC_TG 16        /* token rows per kernel call inside a block */
#define NC_RING 4096    /* trunk hidden rows kept for the draft head's catch-up */

/* ------------------------------------------------------------------ weights */

typedef struct {
    me_type type;
    const void *w;
    size_t rb;   /* bytes per row */
    long rows, K;
    size_t estride; /* bytes per expert (3-D tensors) */
    void *own;      /* a load-time copy this pass owns */
    size_t own_bytes;
} nc_mat;

typedef struct {
    int recr, attn, ffn_dense, moe;
    /* hyper-connections */
    const float *hc_attn_read, *hc_attn_write, *hc_attn_mix;
    const float *hc_ffn_read, *hc_ffn_write, *hc_ffn_mix, *hc_moe_read;
    const float *attn_norm, *ffn_norm, *pre_exp_norm;
    /* GDP */
    nc_mat wq, wk, wv, wg, wo, wbeta, walpha;
    const float *conv_w, *ssm_a, *dt_b, *ssm_norm;
    /* MQA */
    nc_mat aq, ak, av, ao, iqb, ik, iproj;
    const float *iq_nw, *iq_nb, *ik_nw, *ik_nb;
    int aslot; /* index among attention layers */
    int rslot; /* index among recurrent layers */
    /* FFN */
    nc_mat up, down;
    /* MoE */
    nc_mat router, ldown, lup, eup, edown, sup, sdown;
    const float *eb, *routed_norm;
    int n_used;
} nc_layer;

/* ------------------------------------------------------------------ state */

typedef struct {
    long pos;
    uint32_t *ids;
    float *gdp;    /* nrecr x H x V x D */
    float *conv;   /* nrecr x 3 x C */
    uint16_t *kc, *vc; /* nattn x ctx x 256, f16 */
    float *ikc;        /* nattn x ctx x 128 */
} nc_seq;

struct me_state {
    size_t gdp_b, conv_b, n_ctx;
    long pos;
    float *buf;
    uint32_t *ids;
};

struct me_ckpt {
    int rows, kept;
    long pos;
    size_t stride; /* gdp + conv, one boundary */
    float *buf;
};

typedef struct {
    float m[16], l[16];
    float acc[16 * 256];
} nc_part;

struct me_forward {
    me_model *m;
    int n_threads;
    /* shape */
    int nl, d, vocab, nh, hd, ih, id, itopk;
    int H, D, V, R, C; /* GDP heads, key dim, value dim, householder steps, conv channels */
    int n_expert, lat, nff_exp, nff;
    float eps_rms, eps_ln, w_scale;
    int nrecr, nattn;
    nc_layer L[NC_MAXL];
    const void *embd; /* token_embd, BF16 */
    nc_mat out;
    const float *out_norm, *head_read;
    int dense_q8, head_q8;
    /* the draft head (a nextn block in its own file): an attention + MoE block whose
     * attention cache is one more slot of every sequence's caches */
    int has_mtp;
    nc_layer M;
    const void *m_embd; /* its token_embd, Q8_0 */
    nc_mat m_out, m_eh;
    const float *m_enorm, *m_hnorm, *m_shnorm;
    int nslot;        /* attention cache slots: the trunk's, plus the head's */
    float *hring;     /* the trunk's head input by position, seq 0, NC_RING of them */
    long mtp_done;    /* positions whose head cache rows are the true ones */
    float *mx, *mres, *mh;
    int mtp_on;       /* catch-up runs (off for the scorer) */
    /* sequences */
    int n_seq;
    long n_ctx; /* per sequence */
    nc_seq S[ME_MAX_SEQ];
    /* scratch, sized for ME_CHUNK_MAX rows */
    int Tmax;
    float *st;     /* T x 3 x d streams */
    float *x, *xr, *x2, *y, *hfin;
    float *P;      /* T x proj width */
    float *cv;     /* T x C conv out */
    float *o;      /* T x H*V */
    float *gt;     /* T x H decay */
    float *bt;     /* T x H*R beta */
    float *hbuf;   /* T x max(nff, nff_exp) */
    float *ffo;    /* T x d */
    float *lat_in, *lat_out; /* T x lat */
    float *eh;     /* T*topk x nff_exp */
    float *eo;     /* T*topk x lat */
    int8_t *q8;   float *q8d;  /* activation operand, T x Kmax */
    int8_t *q8b;  float *q8bd; /* the experts' latent operand, one row per slot */
    int8_t *q8e;  float *q8ed; /* the experts' down operand, one row per slot */
    int8_t *qs8;  float *qs8d; /* the Q8S operand (per-256 scales) */
    float *xb;    /* bf16 operand, T x Kmax */
    float *lg;    /* router logits T x n_expert */
    int *sel;     float *selw;  /* T x topk */
    float *isc;   /* indexer scores, ctx */
    int *isel;    /* selected cells per row: T x itopk */
    nc_part *parts;
    int nparts;
    /* this chunk */
    int T;
    int rseq[ME_CHUNK_MAX];
    long rpos[ME_CHUNK_MAX];
    me_ckpt *ck;
    float *lgc; int lgc_rows, lgc_cap; /* window logits */
    int win_rows;
    me_forward_diag dg;
    double t_mm, t_exp, t_rec, t_attn, t_conv; /* profile: dense walks, expert walks, recurrence, attention, activation conversion */
    me_progress_cb prog; void *prog_user;
    void (*progf)(void *, long, long); void *progf_user;
    /* The prompt in flight, while one is: progf reports tokens of it, layer by layer,
     * and nothing else does - a speculation window is a multi-row pass too, and it is
     * the answer being written, not a prompt being read. pf_cum is where each layer
     * ends, in ten-thousandths of the last chunk's time, so a layer with 512 experts
     * moves the bar further than one with no feed-forward at all. */
    long pf_base, pf_total;
    int pf_have;
    int pf_cum[NC_MAXL];
    unsigned variant;
    int profile;
};

static double nowd(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ elementwise */

static void rmsnorm(const float *x, const float *w, float *out, long n, float eps) {
    double s = 0;
    for (long i = 0; i < n; i++)
        s += (double)x[i] * x[i];
    const float sc = 1.0f / sqrtf((float)(s / n) + eps);
    for (long i = 0; i < n; i++)
        out[i] = x[i] * sc * (w ? w[i] : 1.0f);
}

static void layernorm(const float *x, const float *w, const float *b, float *out, long n, float eps) {
    double mu = 0;
    for (long i = 0; i < n; i++)
        mu += x[i];
    mu /= n;
    double v = 0;
    for (long i = 0; i < n; i++)
        v += (x[i] - mu) * (x[i] - mu);
    v /= n;
    const float sc = 1.0f / sqrtf((float)v + eps);
    for (long i = 0; i < n; i++)
        out[i] = (float)(x[i] - mu) * sc * w[i] + b[i];
}

static inline float siluf(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
/* relu(16 tanh(x/16))^2: upstream's build_relu_clamp, then the square */
static inline float relu2c(float x) {
    if (x <= 0)
        return 0;
    const float c = 16.0f * tanhf(x * (1.0f / 16.0f));
    return c * c;
}

/* ------------------------------------------------------------------ dense walks */

typedef struct {
    const nc_mat *m;
    float *y;
    long ldy;
    long r0; /* first row of this segment in the job's row space */
} nc_seg;

typedef struct {
    nc_seg seg[10];
    int nseg;
    long rows; /* total */
    int T;
    const float *x; long ldx; long K;
    const int8_t *q; const float *qd;
    const int8_t *qs; const float *qsd;
    const float *xb;
    atomic_long next;
    long rb;
} nc_job;

static void mm_block(const nc_job *j, const nc_seg *s, long a, long b) {
    const nc_mat *m = s->m;
    for (int t0 = 0; t0 < j->T; t0 += NC_TG) {
        const int tn = j->T - t0 < NC_TG ? j->T - t0 : NC_TG;
        float *y = s->y + (size_t)t0 * s->ldy;
        switch ((int)m->type) {
        case ME_MXFP4:
            me_mm_mxfp4(m->w, m->rb, a, b, j->K, j->q + (size_t)t0 * j->K, j->qd + (size_t)t0 * (j->K / 32), tn, y, s->ldy);
            break;
        case ME_Q8_0:
            me_mm_q8_0(m->w, m->rb, a, b, j->K, j->q + (size_t)t0 * j->K, j->qd + (size_t)t0 * (j->K / 32), tn, y, s->ldy);
            break;
        case ME_Q8S:
            me_mm_q8s(m->w, m->rb, a, b, j->K, j->qs + (size_t)t0 * j->K, j->qsd + (size_t)t0 * (j->K / 256), tn, y, s->ldy);
            break;
        case ME_IQ4_NL:
            me_mm_iq4nl(m->w, m->rb, a, b, j->K, j->q + (size_t)t0 * j->K, j->qd + (size_t)t0 * (j->K / 32), tn, y, s->ldy);
            break;
        case ME_BF16:
            me_mm_bf16(m->w, m->rb, a, b, j->K, j->xb + (size_t)t0 * j->K, j->K, tn, y, s->ldy);
            break;
        case ME_F32:
            me_mm_f32(m->w, m->rb, a, b, j->K, j->x + (size_t)t0 * j->ldx, j->ldx, tn, y, s->ldy);
            break;
        default:
            break;
        }
    }
}

static void mm_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_job *j = arg;
    for (;;) {
        const long a = atomic_fetch_add_explicit(&j->next, j->rb, memory_order_relaxed);
        if (a >= j->rows)
            return;
        long b = a + j->rb < j->rows ? a + j->rb : j->rows;
        /* a block may straddle segments */
        for (int i = 0; i < j->nseg && a < b; i++) {
            const nc_seg *s = &j->seg[i];
            const long s0 = s->r0, s1 = s->r0 + s->m->rows;
            const long lo = a > s0 ? a : s0, hi = b < s1 ? b : s1;
            if (lo < hi)
                mm_block(j, s, lo - s0, hi - s0);
        }
    }
}

typedef struct {
    const float *x; long ldx; long K; int T;
    int8_t *q; float *qd; float *xb;
    int want_q, want_b;
    int8_t *qs; float *qsd;
    int want_s;
} nc_conv_job;

static void conv_task(void *arg, int tid, int nth) {
    nc_conv_job *c = arg;
    for (int t = tid; t < c->T; t += nth) {
        if (c->want_q)
            me_q8a_row(c->x + (size_t)t * c->ldx, c->K, c->q + (size_t)t * c->K, c->qd + (size_t)t * (c->K / 32));
        if (c->want_b)
            me_bf16a_row(c->x + (size_t)t * c->ldx, c->K, c->xb + (size_t)t * c->K);
        if (c->want_s)
            me_q8s_row(c->x + (size_t)t * c->ldx, c->K, c->qs + (size_t)t * c->K, c->qsd + (size_t)t * (c->K / 256));
    }
}

/* y_i = M_i x for every segment, one operand shared by all of them. */
static void mm_run(me_forward *f, const float *x, long ldx, int T, const nc_mat *const *ms,
                   float *const *ys, const long *ldys, int n, int8_t *qbuf, float *qdbuf) {
    nc_job j;
    memset(&j, 0, sizeof j);
    const long K = ms[0]->K;
    int want_q = 0, want_b = 0, want_s = 0;
    long rows = 0;
    for (int i = 0; i < n; i++) {
        j.seg[i] = (nc_seg){ms[i], ys[i], ldys[i], rows};
        rows += ms[i]->rows;
        if (ms[i]->type == ME_MXFP4 || ms[i]->type == ME_Q8_0 || ms[i]->type == ME_IQ4_NL)
            want_q = 1;
        if (ms[i]->type == ME_BF16)
            want_b = 1;
        if ((int)ms[i]->type == ME_Q8S)
            want_s = 1;
    }
    const double tm0 = f->profile ? nowd() : 0;
    nc_conv_job c = {x, ldx, K, T, qbuf, qdbuf, f->xb, want_q, want_b, f->qs8, f->qs8d, want_s};
    if (want_q || want_b || want_s) {
        if (T * K < 65536)
            conv_task(&c, 0, 1);
        else
            me_pool_run(conv_task, &c, f->n_threads);
    }
    j.nseg = n;
    j.rows = rows;
    j.T = T;
    j.x = x;
    j.ldx = ldx;
    j.K = K;
    j.q = qbuf;
    j.qd = qdbuf;
    j.qs = f->qs8;
    j.qsd = f->qs8d;
    j.xb = f->xb;
    /* Blocks small enough that the slowest core is never the last one holding a big one,
     * large enough that a decode step is not all atomics. */
    long rb = T > 1 ? NC_RB : (rows / (f->n_threads * 8) + 7) / 8 * 8;
    if (rb < 8)
        rb = 8;
    if (rb > 256)
        rb = 256;
    j.rb = rb;
    atomic_init(&j.next, 0);
    const double tm1 = f->profile ? nowd() : 0;
    me_pool_run(mm_task, &j, f->n_threads);
    if (f->profile) {
        f->t_conv += tm1 - tm0;
        f->t_mm += nowd() - tm1;
    }
}

static void mm1(me_forward *f, const float *x, long ldx, int T, const nc_mat *m, float *y, long ldy) {
    const nc_mat *ms[1] = {m};
    float *ys[1] = {y};
    long l[1] = {ldy};
    mm_run(f, x, ldx, T, ms, ys, l, 1, f->q8, f->q8d);
}

/* ------------------------------------------------------------------ binding */

static const me_tensor *tget(me_model *m, const char *fmt, int il) {
    char nm[ME_MAX_NAME];
    snprintf(nm, sizeof nm, fmt, il);
    return me_tensor_by_name(m, nm);
}

static int bind(me_model *m, nc_mat *o, const char *fmt, int il, long K, long rows, long ne2,
                char *err, size_t errn) {
    const me_tensor *t = tget(m, fmt, il);
    char nm[ME_MAX_NAME];
    snprintf(nm, sizeof nm, fmt, il);
    if (!t) {
        snprintf(err, errn, "missing tensor %s", nm);
        return -1;
    }
    if ((long)t->ne[0] != K || (long)t->ne[1] != rows || (ne2 && (long)t->ne[2] != ne2)) {
        snprintf(err, errn, "%s has shape %llu x %llu x %llu, expected %ld x %ld x %ld", nm,
                 (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                 (unsigned long long)t->ne[2], K, rows, ne2 ? ne2 : 1);
        return -1;
    }
    const me_type_info *ti = me_type_info_of(t->type);
    if (!ti || (t->type != ME_BF16 && t->type != ME_F32 && t->type != ME_Q8_0 && t->type != ME_MXFP4)) {
        snprintf(err, errn, "%s: type %d is not one this engine walks", nm, (int)t->type);
        return -1;
    }
    memset(o, 0, sizeof *o);
    o->type = t->type;
    o->w = me_tensor_data(m, t);
    o->K = K;
    o->rows = rows;
    o->rb = (size_t)K / ti->block_ne * ti->block_sz;
    o->estride = o->rb * (size_t)rows;
    return 0;
}

static const float *vecf(me_model *m, const char *fmt, int il, long n, char *err, size_t errn) {
    const me_tensor *t = tget(m, fmt, il);
    char nm[ME_MAX_NAME];
    snprintf(nm, sizeof nm, fmt, il);
    if (!t || t->type != ME_F32) {
        snprintf(err, errn, "missing or non-F32 tensor %s", nm);
        return NULL;
    }
    uint64_t ne = t->ne[0] * (t->ndim > 1 ? t->ne[1] : 1);
    if ((long)ne != n) {
        snprintf(err, errn, "%s has %llu values, expected %ld", nm, (unsigned long long)ne, n);
        return NULL;
    }
    return me_tensor_data(m, t);
}

/* BF16 -> Q8_0 copy of a matrix, over the pool. */
typedef struct {
    const nc_mat *src;
    void *dst;
    size_t drb;
    atomic_long next;
} nc_cpy_job;

static void cpy_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_cpy_job *j = arg;
    for (;;) {
        long a = atomic_fetch_add(&j->next, 256);
        if (a >= j->src->rows)
            return;
        long b = a + 256 < j->src->rows ? a + 256 : j->src->rows;
        for (long r = a; r < b; r++)
            me_q8_0_from_bf16((const uint16_t *)((const uint8_t *)j->src->w + (size_t)r * j->src->rb),
                              (uint8_t *)j->dst + (size_t)r * j->drb, j->src->K);
    }
}

static size_t g_copy_bytes;

typedef struct {
    const nc_mat *src;
    void *dst;
    size_t drb;
    atomic_long next;
} nc_cpy8s_job;

static void cpy8s_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_cpy8s_job *j = arg;
    for (;;) {
        long a = atomic_fetch_add(&j->next, 256);
        if (a >= j->src->rows)
            return;
        long b = a + 256 < j->src->rows ? a + 256 : j->src->rows;
        for (long r = a; r < b; r++) {
            const void *sr = (const uint8_t *)j->src->w + (size_t)r * j->src->rb;
            void *dr = (uint8_t *)j->dst + (size_t)r * j->drb;
            if (j->src->type == ME_BF16)
                me_q8s_from_bf16(sr, dr, j->src->K);
            else
                me_q8s_from_q8_0(sr, dr, j->src->K);
        }
    }
}

/* a Q8S copy (int8, a scale per 256) of a BF16 or Q8_0 matrix */
static int to_q8s(me_forward *f, nc_mat *m) {
    if ((m->type != ME_BF16 && m->type != ME_Q8_0) || m->K % 256)
        return 0;
    const size_t drb = (size_t)m->K / 256 * 260, n = drb * (size_t)m->rows;
    void *buf = me_alloc_huge(n);
    if (!buf)
        return -1;
    nc_cpy8s_job j = {m, buf, drb, 0};
    atomic_init(&j.next, 0);
    me_pool_run(cpy8s_task, &j, f->n_threads);
    if (m->own)
        me_free_huge(m->own, m->own_bytes);
    m->type = (me_type)ME_Q8S;
    m->w = buf;
    m->rb = drb;
    m->own = buf;
    m->own_bytes = n;
    g_copy_bytes += n;
    return 0;
}

static int to_q8(me_forward *f, nc_mat *m) {
    if (m->type != ME_BF16 || m->K % 32)
        return 0;
    const size_t drb = (size_t)m->K / 32 * 34, n = drb * (size_t)m->rows;
    void *buf = me_alloc_huge(n);
    if (!buf)
        return -1;
    nc_cpy_job j = {m, buf, drb, 0};
    atomic_init(&j.next, 0);
    me_pool_run(cpy_task, &j, f->n_threads);
    m->type = ME_Q8_0;
    m->w = buf;
    m->rb = drb;
    m->own = buf;
    m->own_bytes = n;
    g_copy_bytes += n;
    return 0;
}

static int geti(me_model *m, const char *key, long long *v) { return me_model_get_int(m, key, v); }

static int arr_at(me_model *m, const char *key, int i, long long *v) {
    const long long *a;
    size_t n;
    if (me_model_get_arr_int(m, key, &a, &n) == 0) {
        if ((size_t)i >= n)
            return -1;
        *v = a[i];
        return 0;
    }
    return me_model_get_int(m, key, v);
}

static void *zalloc(size_t n) {
    void *p = me_alloc_huge(n ? n : 64);
    if (p)
        memset(p, 0, n ? n : 64);
    return p;
}

static void seq_free(me_forward *f, nc_seq *s) {
    const size_t ctx = (size_t)f->n_ctx;
    me_free_huge(s->ids, ctx * 4);
    me_free_huge(s->gdp, (size_t)f->nrecr * f->H * f->V * f->D * 4);
    me_free_huge(s->conv, (size_t)f->nrecr * 3 * f->C * 4);
    me_free_huge(s->kc, (size_t)f->nslot * ctx * f->hd * 2);
    me_free_huge(s->vc, (size_t)f->nslot * ctx * f->hd * 2);
    me_free_huge(s->ikc, (size_t)f->nslot * ctx * f->id * 4);
    memset(s, 0, sizeof *s);
}

static const char *envs(const char *k) {
    const char *v = getenv(k);
    return v && *v ? v : NULL;
}

me_forward *me_forward_open(me_model *m, const me_forward_opts *o, char *err, size_t errn) {
    char e2[256] = {0};
    if (!err) {
        err = e2;
        errn = sizeof e2;
    }
    const char *arch = NULL;
    if (me_model_get_str(m, "general.architecture", &arch) || !arch || strcmp(arch, "nemochonk")) {
        snprintf(err, errn, "architecture %s is not nemochonk", arch ? arch : "(none)");
        return NULL;
    }
    me_forward *f = calloc(1, sizeof *f);
    if (!f)
        return NULL;
    f->m = m;
    f->n_threads = o && o->n_threads > 0 ? o->n_threads : me_pool_size();
    if (f->n_threads < 1)
        f->n_threads = 1;
    long long v;
    double dv;
#define NEED(key, dst)                                                                             \
    do {                                                                                           \
        if (geti(m, "nemochonk." key, &v)) {                                                       \
            snprintf(err, errn, "missing nemochonk." key);                                         \
            goto fail;                                                                             \
        }                                                                                          \
        dst = (int)v;                                                                              \
    } while (0)
    NEED("block_count", f->nl);
    NEED("embedding_length", f->d);
    NEED("attention.head_count", f->nh);
    NEED("attention.key_length", f->hd);
    NEED("attention.indexer.head_count", f->ih);
    NEED("attention.indexer.key_length", f->id);
    NEED("attention.indexer.top_k", f->itopk);
    NEED("ssm.group_count", f->H);
    NEED("ssm.state_size", f->D);
    NEED("ssm.inner_size", f->V);
    NEED("expert_count", f->n_expert);
    NEED("moe_latent_size", f->lat);
    NEED("hyper_connection.count", v);
    if (v != NC_NS) {
        snprintf(err, errn, "hyper_connection.count %lld, this engine knows 3", v);
        goto fail;
    }
#undef NEED
    if (me_model_get_float(m, "nemochonk.attention.layer_norm_rms_epsilon", &dv)) goto fail;
    f->eps_rms = (float)dv;
    f->eps_ln = me_model_get_float(m, "nemochonk.attention.layer_norm_epsilon", &dv) ? 1e-6f : (float)dv;
    f->w_scale = me_model_get_float(m, "nemochonk.expert_weights_scale", &dv) ? 1.0f : (float)dv;
    {
        const char *bs = NULL;
        if (me_model_get_str(m, "nemochonk.router_bias_space", &bs) || !bs || strcmp(bs, "score")) {
            snprintf(err, errn, "router_bias_space %s: only 'score' is implemented", bs ? bs : "(none)");
            goto fail;
        }
    }
    f->V /= f->H; /* value width per head */
    f->R = 3;     /* householder steps, upstream's constant */
    f->C = f->H * (f->D + f->R * (f->D + f->V));
    f->vocab = 0;
    if (f->nl > NC_MAXL || f->nh > 16 || f->hd != 256 || f->D != 128 || f->V > 128 ||
        f->ih * f->id > 1024) {
        snprintf(err, errn, "shape outside what this build was written for");
        goto fail;
    }
    {
        const me_tensor *te = me_tensor_by_name(m, "token_embd.weight");
        if (!te || te->type != ME_BF16 || (long)te->ne[0] != f->d) {
            snprintf(err, errn, "token_embd.weight must be BF16 %d wide", f->d);
            goto fail;
        }
        f->vocab = (int)te->ne[1];
        f->embd = me_tensor_data(m, te);
    }
    if (bind(m, &f->out, "output.weight", 0, f->d, f->vocab, 0, err, errn)) goto fail;
    if (!(f->out_norm = vecf(m, "output_norm.weight", 0, f->d, err, errn))) goto fail;
    if (!(f->head_read = vecf(m, "hc_head_read.weight", 0, NC_NS, err, errn))) goto fail;

    for (int il = 0; il < f->nl; il++) {
        nc_layer *L = &f->L[il];
        long long kvh = 0, nff = 0, nffe = 0;
        arr_at(m, "nemochonk.attention.head_count_kv", il, &kvh);
        arr_at(m, "nemochonk.feed_forward_length", il, &nff);
        arr_at(m, "nemochonk.expert_feed_forward_length", il, &nffe);
        L->recr = kvh == 0;
        L->attn = !L->recr;
        L->ffn_dense = nff > 0;
        L->moe = nffe > 0;
        const int d = f->d;
#define VF(dst, fmt, n) if (!(L->dst = vecf(m, fmt, il, n, err, errn))) goto fail
#define BM(dst, fmt, K, rows, e) if (bind(m, &L->dst, fmt, il, K, rows, e, err, errn)) goto fail
        VF(attn_norm, "blk.%d.attn_norm.weight", d);
        VF(hc_attn_read, "blk.%d.hc_attn_read.weight", NC_NS);
        VF(hc_attn_write, "blk.%d.hc_attn_write.weight", NC_NS);
        VF(hc_attn_mix, "blk.%d.hc_attn_mix.weight", NC_NS * NC_NS);
        if (L->recr) {
            const int H = f->H, D = f->D, Vv = f->V, R = f->R;
            BM(wq, "blk.%d.attn_q.weight", d, H * D, 0);
            BM(wk, "blk.%d.attn_k.weight", d, H * D * R, 0);
            BM(wv, "blk.%d.attn_v.weight", d, H * Vv * R, 0);
            BM(wg, "blk.%d.attn_gate.weight", d, H * Vv, 0);
            BM(wo, "blk.%d.attn_output.weight", H * Vv, d, 0);
            BM(wbeta, "blk.%d.ssm_beta.weight", d, H * R, 0);
            BM(walpha, "blk.%d.ssm_alpha.weight", d, H, 0);
            VF(conv_w, "blk.%d.ssm_conv1d.weight", 4L * f->C);
            VF(ssm_a, "blk.%d.ssm_a.weight", H);
            VF(dt_b, "blk.%d.ssm_dt.bias", H);
            VF(ssm_norm, "blk.%d.ssm_norm.weight", H * Vv);
            L->rslot = f->nrecr++;
        } else {
            BM(aq, "blk.%d.attn_q.weight", d, f->nh * f->hd, 0);
            BM(ak, "blk.%d.attn_k.weight", d, f->hd, 0);
            BM(av, "blk.%d.attn_v.weight", d, f->hd, 0);
            BM(ao, "blk.%d.attn_output.weight", f->nh * f->hd, d, 0);
            BM(iqb, "blk.%d.indexer.attn_q_b.weight", d, f->ih * f->id, 0);
            BM(ik, "blk.%d.indexer.attn_k.weight", d, f->id, 0);
            BM(iproj, "blk.%d.indexer.proj.weight", d, f->ih, 0);
            VF(iq_nw, "blk.%d.indexer.q_norm.weight", d);
            VF(iq_nb, "blk.%d.indexer.q_norm.bias", d);
            VF(ik_nw, "blk.%d.indexer.k_norm.weight", f->id);
            VF(ik_nb, "blk.%d.indexer.k_norm.bias", f->id);
            L->aslot = f->nattn++;
        }
        if (L->ffn_dense || L->moe) {
            VF(ffn_norm, "blk.%d.ffn_norm.weight", d);
            VF(hc_ffn_read, "blk.%d.hc_ffn_read.weight", NC_NS);
            VF(hc_ffn_write, "blk.%d.hc_ffn_write.weight", NC_NS);
            VF(hc_ffn_mix, "blk.%d.hc_ffn_mix.weight", NC_NS * NC_NS);
        }
        if (L->ffn_dense) {
            BM(up, "blk.%d.ffn_up.weight", d, nff, 0);
            BM(down, "blk.%d.ffn_down.weight", nff, d, 0);
            if (nff > f->nff)
                f->nff = (int)nff;
        }
        if (L->moe) {
            long long nu = 0;
            if (arr_at(m, "nemochonk.expert_used_count", il, &nu) || nu < 1 || nu > NC_TOPK_MAX) {
                snprintf(err, errn, "layer %d: expert_used_count %lld", il, nu);
                goto fail;
            }
            L->n_used = (int)nu;
            VF(hc_moe_read, "blk.%d.hc_moe_read.weight", NC_NS);
            VF(pre_exp_norm, "blk.%d.ffn_pre_exp_norm.weight", d);
            VF(eb, "blk.%d.exp_probs_b.bias", f->n_expert);
            VF(routed_norm, "blk.%d.ffn_routed_norm.weight", f->lat);
            BM(router, "blk.%d.ffn_gate_inp.weight", d, f->n_expert, 0);
            BM(ldown, "blk.%d.ffn_latent_down.weight", d, f->lat, 0);
            BM(lup, "blk.%d.ffn_latent_up.weight", f->lat, d, 0);
            BM(eup, "blk.%d.ffn_up_exps.weight", f->lat, nffe, f->n_expert);
            BM(edown, "blk.%d.ffn_down_exps.weight", nffe, f->lat, f->n_expert);
            BM(sup, "blk.%d.ffn_up_shexp.weight", d, nffe, 0);
            BM(sdown, "blk.%d.ffn_down_shexp.weight", nffe, d, 0);
            if (L->eup.type != ME_MXFP4 && L->eup.type != ME_Q8_0) {
                snprintf(err, errn, "layer %d: experts must be MXFP4 or Q8_0", il);
                goto fail;
            }
            if (nffe > f->nff_exp)
                f->nff_exp = (int)nffe;
        }
#undef VF
#undef BM
    }

    /* the draft head */
    if (o && o->mtp_model) {
        me_model *mm = o->mtp_model;
        long long nn = 0, nb = 0;
        const char *ma = NULL;
        if (me_model_get_str(mm, "general.architecture", &ma) || !ma || strcmp(ma, "nemochonk") ||
            geti(mm, "nemochonk.nextn_predict_layers", &nn) || nn != 1 ||
            geti(mm, "nemochonk.block_count", &nb) || nb != f->nl + 1) {
            snprintf(err, errn, "the draft head is not a nemochonk nextn block for this trunk");
            goto fail;
        }
        const int il = f->nl, d = f->d;
        nc_layer *L = &f->M;
        L->attn = 1;
        L->moe = 1;
        me_model *m0 = m;
        m = mm; /* the macros below read `m` */
#define VF(dst, fmt, n) if (!(L->dst = vecf(m, fmt, il, n, err, errn))) goto fail
#define BM(dst, fmt, K, rows, e) if (bind(m, &L->dst, fmt, il, K, rows, e, err, errn)) goto fail
        VF(attn_norm, "blk.%d.attn_norm.weight", d);
        BM(aq, "blk.%d.attn_q.weight", d, f->nh * f->hd, 0);
        BM(ak, "blk.%d.attn_k.weight", d, f->hd, 0);
        BM(av, "blk.%d.attn_v.weight", d, f->hd, 0);
        BM(ao, "blk.%d.attn_output.weight", f->nh * f->hd, d, 0);
        BM(iqb, "blk.%d.indexer.attn_q_b.weight", d, f->ih * f->id, 0);
        BM(ik, "blk.%d.indexer.attn_k.weight", d, f->id, 0);
        BM(iproj, "blk.%d.indexer.proj.weight", d, f->ih, 0);
        VF(iq_nw, "blk.%d.indexer.q_norm.weight", d);
        VF(iq_nb, "blk.%d.indexer.q_norm.bias", d);
        VF(ik_nw, "blk.%d.indexer.k_norm.weight", f->id);
        VF(ik_nb, "blk.%d.indexer.k_norm.bias", f->id);
        VF(ffn_norm, "blk.%d.ffn_norm.weight", d);
        VF(eb, "blk.%d.exp_probs_b.bias", f->n_expert);
        VF(routed_norm, "blk.%d.ffn_routed_norm.weight", f->lat);
        BM(router, "blk.%d.ffn_gate_inp.weight", d, f->n_expert, 0);
        BM(ldown, "blk.%d.ffn_latent_down.weight", d, f->lat, 0);
        BM(lup, "blk.%d.ffn_latent_up.weight", f->lat, d, 0);
        BM(eup, "blk.%d.ffn_up_exps.weight", f->lat, f->nff_exp, f->n_expert);
        BM(edown, "blk.%d.ffn_down_exps.weight", f->nff_exp, f->lat, f->n_expert);
        BM(sup, "blk.%d.ffn_up_shexp.weight", d, f->nff_exp, 0);
        BM(sdown, "blk.%d.ffn_down_shexp.weight", f->nff_exp, d, 0);
#undef VF
#undef BM
        {
            const me_tensor *pn = tget(m, "blk.%d.ffn_pre_exp_norm.weight", il);
            L->pre_exp_norm = pn && pn->type == ME_F32 ? me_tensor_data(m, pn) : NULL;
        }
        long long nu = 10;
        arr_at(m, "nemochonk.expert_used_count", il, &nu);
        L->n_used = (int)nu;
        if (bind(m, &f->m_eh, "blk.%d.nextn.eh_proj.weight", il, 2L * d, d, 0, err, errn)) goto fail;
        if (!(f->m_enorm = vecf(m, "blk.%d.nextn.enorm.weight", il, d, err, errn))) goto fail;
        if (!(f->m_hnorm = vecf(m, "blk.%d.nextn.hnorm.weight", il, d, err, errn))) goto fail;
        if (!(f->m_shnorm = vecf(m, "blk.%d.nextn.shared_head_norm.weight", il, d, err, errn))) goto fail;
        if (bind(m, &f->m_out, "output.weight", 0, d, f->vocab, 0, err, errn)) goto fail;
        const me_tensor *te = me_tensor_by_name(m, "token_embd.weight");
        if (!te || te->type != ME_Q8_0 || (long)te->ne[0] != d || (long)te->ne[1] != f->vocab) {
            snprintf(err, errn, "the draft head's token_embd must be Q8_0 %d x %d", d, f->vocab);
            goto fail;
        }
        f->m_embd = me_tensor_data(m, te);
        /* The draft's vocabulary projection is most of what a draft reads (0.8 GiB at
         * Q8_0); a 4-bit copy halves it. A draft's precision moves only its accept rate,
         * never the output (every token is verified by the trunk). ME_DRAFT_HEAD=q8 keeps
         * the file's bytes. */
        {
            const char *dh = envs("ME_DRAFT_HEAD");
            if (!(dh && !strcmp(dh, "q8")) && f->m_out.type == ME_Q8_0) {
                const size_t nbk = (size_t)d / 32, drb = nbk * sizeof(me_block_iq4_nl);
                void *buf = me_alloc_huge(drb * (size_t)f->vocab);
                if (buf) {
                    for (long r = 0; r < f->vocab; r++)
                        me_quant_iq4_nl_q8_0((const me_block_q8_0 *)((const uint8_t *)f->m_out.w + (size_t)r * f->m_out.rb),
                                             (me_block_iq4_nl *)((uint8_t *)buf + (size_t)r * drb), nbk);
                    f->m_out.type = ME_IQ4_NL;
                    f->m_out.w = buf;
                    f->m_out.rb = drb;
                    f->m_out.own = buf;
                    f->m_out.own_bytes = drb * (size_t)f->vocab;
                }
            }
        }
        L->aslot = f->nattn; /* one slot past the trunk's */
        m = m0;
        f->has_mtp = 1;
        f->mtp_on = 1;
    }
    f->nslot = f->nattn + f->has_mtp;

    /* The dense matrices' load-time copies (ME_DENSE): q8s (default) is int8 with a scale
     * per 256 - the format the chunk kernels are fastest on and a decode step reads least
     * of; q8 is Q8_0, the bytes UD-Q4_K_XL ships; bf16 walks the file's own bytes. */
    {
        const char *ds = envs("ME_DENSE"), *hs = envs("ME_HEAD");
        f->dense_q8 = ds && !strcmp(ds, "bf16") ? 0 : ds && !strcmp(ds, "q8") ? 1 : 2;
        f->head_q8 = hs ? (!strcmp(hs, "q8s") ? 2 : !strcmp(hs, "q8") ? 1 : 0) : f->dense_q8;
        g_copy_bytes = 0;
        for (int il = 0; il < f->nl && f->dense_q8; il++) {
            nc_layer *L = &f->L[il];
            nc_mat *ms[] = {&L->wq, &L->wk, &L->wv, &L->wg, &L->wo, &L->aq, &L->ak, &L->av,
                            &L->ao, &L->iqb, &L->ik, &L->up, &L->down, &L->ldown, &L->lup,
                            &L->sup, &L->sdown, &L->wbeta, &L->walpha};
            for (size_t i = 0; i < sizeof ms / sizeof ms[0]; i++)
                if (ms[i]->w && (f->dense_q8 == 2 ? to_q8s(f, ms[i]) : to_q8(f, ms[i]))) {
                    snprintf(err, errn, "out of memory for the dense copies");
                    goto fail;
                }
        }
        if (f->head_q8 && (f->head_q8 == 2 ? to_q8s(f, &f->out) : to_q8(f, &f->out))) {
            snprintf(err, errn, "out of memory for the head's copy");
            goto fail;
        }
        if (f->has_mtp && f->dense_q8 == 2) {
            /* the draft head's dense matrices are Q8_0 in its file: the same copies */
            nc_layer *L = &f->M;
            nc_mat *ms[] = {&L->aq, &L->ak, &L->av, &L->ao, &L->iqb, &L->ik, &L->ldown, &L->lup,
                            &L->sup, &L->sdown, &f->m_eh};
            for (size_t i = 0; i < sizeof ms / sizeof ms[0]; i++)
                if (ms[i]->w && to_q8s(f, ms[i])) {
                    snprintf(err, errn, "out of memory for the draft head's copies");
                    goto fail;
                }
        }
    }

    /* sequences */
    f->n_seq = o && o->n_seq > 1 ? o->n_seq : 1;
    if (f->n_seq > ME_MAX_SEQ)
        f->n_seq = ME_MAX_SEQ;
    long ctx = o && o->n_ctx > 0 ? o->n_ctx : 1048576;
    f->n_ctx = ctx / f->n_seq;
    for (int s = 0; s < f->n_seq; s++) {
        nc_seq *q = &f->S[s];
        const size_t c = (size_t)f->n_ctx;
        q->ids = zalloc(c * 4);
        q->gdp = zalloc((size_t)f->nrecr * f->H * f->V * f->D * 4);
        q->conv = zalloc((size_t)f->nrecr * 3 * f->C * 4);
        q->kc = zalloc((size_t)f->nslot * c * f->hd * 2);
        q->vc = zalloc((size_t)f->nslot * c * f->hd * 2);
        q->ikc = zalloc((size_t)f->nslot * c * f->id * 4);
        if (!q->ids || !q->gdp || !q->conv || !q->kc || !q->vc || !q->ikc) {
            snprintf(err, errn, "out of memory for %ld cells of context", f->n_ctx);
            goto fail;
        }
    }

    /* scratch */
    {
        const int T = f->Tmax = ME_CHUNK_MAX;
        const int d = f->d;
        const long pw = (long)f->H * (f->D + f->R * (f->D + f->V)) + f->H * f->V + f->H * f->R + f->H;
        long kmax = d;
        if (f->nff > kmax) kmax = f->nff;
        if (f->nff_exp > kmax) kmax = f->nff_exp;
        if ((long)f->H * f->V > kmax) kmax = (long)f->H * f->V;
        if ((long)f->nh * f->hd > kmax) kmax = (long)f->nh * f->hd;
        const long pw2 = pw > (long)f->nh * f->hd + 2 * f->hd + f->ih * f->id + f->id + 8
                             ? pw : (long)f->nh * f->hd + 2 * f->hd + f->ih * f->id + f->id + 8;
        int topk = 1; /* the most experts any layer (or the draft head) routes a token to */
        for (int il = 0; il < f->nl; il++)
            if (f->L[il].n_used > topk)
                topk = f->L[il].n_used;
        if (f->has_mtp && f->M.n_used > topk)
            topk = f->M.n_used;
        f->st = zalloc((size_t)T * NC_NS * d * 4);
        f->x = zalloc((size_t)T * d * 4);
        f->xr = zalloc((size_t)T * d * 4);
        f->x2 = zalloc((size_t)T * d * 4);
        f->y = zalloc((size_t)T * d * 4);
        f->ffo = zalloc((size_t)T * d * 4);
        f->hfin = zalloc((size_t)T * d * 4);
        f->P = zalloc((size_t)T * pw2 * 4);
        f->cv = zalloc((size_t)T * f->C * 4);
        f->o = zalloc((size_t)T * kmax * 4);
        f->gt = zalloc((size_t)T * f->H * 4);
        f->bt = zalloc((size_t)T * f->H * f->R * 4);
        f->hbuf = zalloc((size_t)T * kmax * 4);
        f->lat_in = zalloc((size_t)T * f->lat * 4);
        f->lat_out = zalloc((size_t)T * f->lat * 4);
        f->eh = zalloc((size_t)T * topk * (f->nff_exp ? f->nff_exp : 1) * 4);
        f->eo = zalloc((size_t)T * topk * f->lat * 4);
        f->q8 = zalloc((size_t)T * kmax);
        f->q8d = zalloc((size_t)T * kmax / 32 * 4);
        f->q8b = zalloc((size_t)T * topk * (f->nff_exp > f->lat ? f->nff_exp : f->lat));
        f->q8bd = zalloc((size_t)T * topk * (f->nff_exp > f->lat ? f->nff_exp : f->lat) / 32 * 4);
        f->q8e = zalloc((size_t)T * topk * (f->nff_exp ? f->nff_exp : 32));
        f->q8ed = zalloc((size_t)T * topk * (f->nff_exp ? f->nff_exp : 32) / 32 * 4);
        f->qs8 = zalloc((size_t)T * kmax);
        f->qs8d = zalloc((size_t)T * kmax / 256 * 4 + 64);
        f->xb = zalloc((size_t)T * kmax * 4);
        f->lg = zalloc((size_t)T * f->n_expert * 4);
        f->sel = zalloc((size_t)T * NC_TOPK_MAX * sizeof(int)); /* indexed t * NC_TOPK_MAX + k */
        f->selw = zalloc((size_t)T * NC_TOPK_MAX * 4);
        f->isc = zalloc((size_t)(f->n_ctx + 64) * 2 * 4 * (f->n_threads + 1));
        f->isel = zalloc((size_t)T * f->itopk * sizeof(int));
        if (f->has_mtp) {
            f->hring = zalloc((size_t)NC_RING * d * 4);
            f->mx = zalloc((size_t)T * d * 4);
            f->mres = zalloc((size_t)T * d * 4);
            f->mh = zalloc((size_t)T * d * 4);
            if (!f->hring || !f->mx || !f->mres || !f->mh) {
                snprintf(err, errn, "out of memory for the draft head");
                goto fail;
            }
        }
        f->nparts = T + 4 * f->n_threads;
        f->parts = zalloc((size_t)f->nparts * sizeof(nc_part));
        if (!f->st || !f->x || !f->P || !f->cv || !f->o || !f->hbuf || !f->eh || !f->eo || !f->q8 ||
            !f->xb || !f->isc || !f->isel || !f->parts || !f->q8b || !f->q8bd || !f->lg || !f->q8e || !f->q8ed || !f->qs8 || !f->qs8d) {
            snprintf(err, errn, "out of memory for the forward pass's scratch");
            goto fail;
        }
    }
    me_forward_reset(f);
    return f;
fail:
    me_forward_close(f);
    return NULL;
}

void me_forward_close(me_forward *f) {
    if (!f)
        return;
    for (int il = 0; il < f->nl; il++) {
        nc_layer *L = &f->L[il];
        nc_mat *ms[] = {&L->wq, &L->wk, &L->wv, &L->wg, &L->wo, &L->aq, &L->ak, &L->av,
                        &L->ao, &L->iqb, &L->ik, &L->up, &L->down, &L->ldown, &L->lup,
                        &L->sup, &L->sdown, &L->wbeta, &L->walpha};
        for (size_t i = 0; i < sizeof ms / sizeof ms[0]; i++)
            if (ms[i]->own)
                me_free_huge(ms[i]->own, ms[i]->own_bytes);
    }
    if (f->out.own)
        me_free_huge(f->out.own, f->out.own_bytes);
    if (f->m_out.own)
        me_free_huge(f->m_out.own, f->m_out.own_bytes);
    {
        nc_layer *L = &f->M;
        nc_mat *ms[] = {&L->aq, &L->ak, &L->av, &L->ao, &L->iqb, &L->ik, &L->ldown, &L->lup,
                        &L->sup, &L->sdown, &f->m_eh};
        for (size_t i = 0; i < sizeof ms / sizeof ms[0]; i++)
            if (ms[i]->own)
                me_free_huge(ms[i]->own, ms[i]->own_bytes);
    }
    for (int s = 0; s < f->n_seq; s++)
        seq_free(f, &f->S[s]);
    /* scratch is process-lifetime in practice; me_free_huge needs sizes we no longer
     * track here, so it is returned to the OS at exit */
    free(f->lgc);
    free(f);
}

void me_forward_reset(me_forward *f) {
    if (!f)
        return;
    for (int s = 0; s < f->n_seq; s++)
        me_forward_reset_seq(f, s);
}

int me_forward_reset_seq(me_forward *f, int s) {
    if (!f || s < 0 || s >= f->n_seq)
        return -1;
    nc_seq *q = &f->S[s];
    memset(q->gdp, 0, (size_t)f->nrecr * f->H * f->V * f->D * 4);
    memset(q->conv, 0, (size_t)f->nrecr * 3 * f->C * 4);
    q->pos = 0;
    if (s == 0)
        f->mtp_done = 0;
    return 0;
}

/* ------------------------------------------------------------------ parallel rows */

typedef void (*nc_rows_fn)(me_forward *f, void *ctx, int t0, int t1);
typedef struct {
    me_forward *f;
    void *ctx;
    nc_rows_fn fn;
    int n;
} nc_pfor;

static void pfor_task(void *arg, int tid, int nth) {
    nc_pfor *p = arg;
    const int per = (p->n + nth - 1) / nth, a = per * tid, b = a + per < p->n ? a + per : p->n;
    if (a < b)
        p->fn(p->f, p->ctx, a, b);
}

/* fn over [0, n), split across the pool once there is enough of it to split */
static void pfor(me_forward *f, int n, nc_rows_fn fn, void *ctx) {
    if (n < 4) {
        fn(f, ctx, 0, n);
        return;
    }
    nc_pfor p = {f, ctx, fn, n};
    me_pool_run(pfor_task, &p, f->n_threads);
}

/* ------------------------------------------------------------------ hyper-connections */

/* x[t] = rmsnorm(sum_s w[s] S[t][s]) * norm */
typedef struct {
    me_forward *f;
    const float *w, *norm;
    float *out;
} nc_read_job;

static void read_task(void *arg, int tid, int nth) {
    nc_read_job *j = arg;
    me_forward *f = j->f;
    const int d = f->d;
    for (int t = tid; t < f->T; t += nth) {
        const float *s = f->st + (size_t)t * NC_NS * d;
        float *o = j->out + (size_t)t * d;
        for (int e = 0; e < d; e++)
            o[e] = j->w[0] * s[e] + j->w[1] * s[d + e] + j->w[2] * s[2 * d + e];
        rmsnorm(o, j->norm, o, d, f->eps_rms);
    }
}

static void hc_read(me_forward *f, const float *w, const float *norm, float *out) {
    nc_read_job j = {f, w, norm, out};
    if (f->T == 1)
        read_task(&j, 0, 1);
    else
        me_pool_run(read_task, &j, f->n_threads);
}

/* S'[i] = sum_j mix[i][j] S[j] + w[i] u */
typedef struct {
    me_forward *f;
    const float *mix, *w, *u;
} nc_write_job;

static void write_task(void *arg, int tid, int nth) {
    nc_write_job *j = arg;
    me_forward *f = j->f;
    const int d = f->d;
    const float *M = j->mix, *w = j->w;
    for (int t = tid; t < f->T; t += nth) {
        float *s = f->st + (size_t)t * NC_NS * d;
        const float *u = j->u + (size_t)t * d;
        for (int e = 0; e < d; e++) {
            const float a = s[e], b = s[d + e], c = s[2 * d + e], x = u[e];
            s[e] = M[0] * a + M[1] * b + M[2] * c + w[0] * x;
            s[d + e] = M[3] * a + M[4] * b + M[5] * c + w[1] * x;
            s[2 * d + e] = M[6] * a + M[7] * b + M[8] * c + w[2] * x;
        }
    }
}

static void hc_write(me_forward *f, const float *mix, const float *w, const float *u) {
    nc_write_job j = {f, mix, w, u};
    if (f->T == 1)
        write_task(&j, 0, 1);
    else
        me_pool_run(write_task, &j, f->n_threads);
}

/* ------------------------------------------------------------------ GDP */

/* Causal depthwise conv over the chunk, SiLU, then the per-head L2 norm of q and the r
 * keys. Channels in parallel; each sequence's ring is read before it is overwritten,
 * because a chunk's rows of one sequence are consecutive. */
typedef struct {
    me_forward *f;
    const nc_layer *L;
    long ldp;
    atomic_int next;
} nc_gdp_job;

static void conv_task2(void *arg, int tid, int nth) {
    nc_gdp_job *j = arg;
    me_forward *f = j->f;
    const int C = f->C, T = f->T;
    const long per = (C + nth - 1) / nth;
    const long c0 = per * tid, c1 = c0 + per < C ? c0 + per : C;
    const float *W = j->L->conv_w;
    const int qkv = f->H * f->D + f->H * f->D * f->R + f->H * f->V * f->R;
    (void)qkv;
    int t = 0;
    while (t < T) {
        const int s = f->rseq[t];
        int t1 = t;
        while (t1 < T && f->rseq[t1] == s)
            t1++;
        float *ring = f->S[s].conv + (size_t)j->L->rslot * 3 * C;
        for (long c = c0; c < c1; c++) {
            float h0 = ring[c], h1 = ring[C + c], h2 = ring[2 * C + c];
            const float w0 = W[c * 4], w1 = W[c * 4 + 1], w2 = W[c * 4 + 2], w3 = W[c * 4 + 3];
            for (int r = t; r < t1; r++) {
                const float in = f->P[(size_t)r * j->ldp + c];
                const float out = w0 * h0 + w1 * h1 + w2 * h2 + w3 * in;
                f->cv[(size_t)r * C + c] = siluf(out);
                h0 = h1;
                h1 = h2;
                h2 = in;
                if (f->ck && r < t1 - 1 && s == 0) {
                    /* the ring after row r, for a rewind to boundary r+1 */
                    float *cb = f->ck->buf + (size_t)r * f->ck->stride +
                                (size_t)f->nrecr * f->H * f->V * f->D +
                                (size_t)j->L->rslot * 3 * C;
                    cb[c] = h0;
                    cb[C + c] = h1;
                    cb[2 * C + c] = h2;
                }
            }
            ring[c] = h0;
            ring[C + c] = h1;
            ring[2 * C + c] = h2;
        }
        t = t1;
    }
}

static void norm_task(void *arg, int tid, int nth) {
    nc_gdp_job *j = arg;
    me_forward *f = j->f;
    const int H = f->H, D = f->D, R = f->R;
    const long n = (long)f->T * H * (1 + R);
    for (long i = tid; i < n; i += nth) {
        const int t = (int)(i / (H * (1 + R)));
        const int k = (int)(i % (H * (1 + R))); /* 0..H-1: q heads, then R*H keys */
        float *v = f->cv + (size_t)t * f->C + (size_t)k * D;
        double s = 0;
        for (int e = 0; e < D; e++)
            s += (double)v[e] * v[e];
        const float sc = 1.0f / sqrtf((float)s + 1e-6f);
        for (int e = 0; e < D; e++)
            v[e] *= sc;
    }
}

/* One state row, j of head h, through every row of the chunk: its 128 floats live in
 * sixteen registers for the whole walk, because no other row of the state takes part in
 * its update (delta_j = (v_j - M_j.k) beta, M_j += delta_j k, o_j = M_j.q). */
static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

#define NC_REC_ROWS 16 /* state rows per work item */
#define NC_REC_TB 32   /* tokens per block: one block's q/k/v stays in L2 for a row group */

static void rec_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_gdp_job *j = arg;
    me_forward *f = j->f;
    const int H = f->H, D = f->D, Vv = f->V, R = f->R, C = f->C, T = f->T;
    const int groups = (Vv + NC_REC_ROWS - 1) / NC_REC_ROWS;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t gb = (size_t)H * Vv * D;
    for (;;) {
        const int it = atomic_fetch_add(&j->next, 1);
        if (it >= H * groups)
            return;
        const int h = it / groups, j0 = (it % groups) * NC_REC_ROWS;
        const int j1 = j0 + NC_REC_ROWS < Vv ? j0 + NC_REC_ROWS : Vv;
        int t = 0;
        while (t < T) {
            const int s = f->rseq[t];
            int t1 = t;
            while (t1 < T && f->rseq[t1] == s)
                t1++;
            for (int tb = t; tb < t1; tb += NC_REC_TB) {
                const int te = tb + NC_REC_TB < t1 ? tb + NC_REC_TB : t1;
                for (int jv = j0; jv < j1; jv++) {
                    float *M = f->S[s].gdp + (size_t)j->L->rslot * gb + ((size_t)h * Vv + jv) * D;
                    __m256 r[16];
                    for (int e = 0; e < 16; e++)
                        r[e] = _mm256_loadu_ps(M + 8 * e);
                    for (int row = tb; row < te; row++) {
                        const float *cv = f->cv + (size_t)row * C;
                        const float *q = cv + (size_t)h * D;
                        const __m256 dec = _mm256_set1_ps(expf(f->gt[(size_t)row * H + h]));
                        for (int e = 0; e < 16; e++)
                            r[e] = _mm256_mul_ps(r[e], dec);
                        for (int st = 0; st < R; st++) {
                            const float *k = cv + (size_t)H * D + (size_t)st * H * D + (size_t)h * D;
                            const float vj = cv[(size_t)H * D * (1 + R) + (size_t)st * H * Vv + (size_t)h * Vv + jv];
                            const float beta = f->bt[(size_t)row * H * R + (size_t)st * H + h];
                            __m256 a0 = _mm256_mul_ps(r[0], _mm256_loadu_ps(k));
                            __m256 a1 = _mm256_mul_ps(r[1], _mm256_loadu_ps(k + 8));
                            for (int e = 2; e < 16; e += 2) {
                                a0 = _mm256_fmadd_ps(r[e], _mm256_loadu_ps(k + 8 * e), a0);
                                a1 = _mm256_fmadd_ps(r[e + 1], _mm256_loadu_ps(k + 8 * e + 8), a1);
                            }
                            const float delta = (vj - hsum(_mm256_add_ps(a0, a1))) * beta;
                            const __m256 dv = _mm256_set1_ps(delta);
                            for (int e = 0; e < 16; e++)
                                r[e] = _mm256_fmadd_ps(dv, _mm256_loadu_ps(k + 8 * e), r[e]);
                        }
                        __m256 a0 = _mm256_mul_ps(r[0], _mm256_loadu_ps(q));
                        __m256 a1 = _mm256_mul_ps(r[1], _mm256_loadu_ps(q + 8));
                        for (int e = 2; e < 16; e += 2) {
                            a0 = _mm256_fmadd_ps(r[e], _mm256_loadu_ps(q + 8 * e), a0);
                            a1 = _mm256_fmadd_ps(r[e + 1], _mm256_loadu_ps(q + 8 * e + 8), a1);
                        }
                        f->o[(size_t)row * H * Vv + (size_t)h * Vv + jv] = hsum(_mm256_add_ps(a0, a1)) * scale;
                        if (f->ck && s == 0 && row < t1 - 1) {
                            float *cb = f->ck->buf + (size_t)row * f->ck->stride +
                                        (size_t)j->L->rslot * gb + ((size_t)h * Vv + jv) * D;
                            for (int e = 0; e < 16; e++)
                                _mm256_storeu_ps(cb + 8 * e, r[e]);
                        }
                    }
                    for (int e = 0; e < 16; e++)
                        _mm256_storeu_ps(M + 8 * e, r[e]);
                }
            }
            t = t1;
        }
    }
}

/* o *= silu(gate); per-head rmsnorm * ssm_norm */
static void gate_task(void *arg, int tid, int nth) {
    nc_gdp_job *j = arg;
    me_forward *f = j->f;
    const int H = f->H, Vv = f->V;
    const long gofs = (long)f->H * (f->D + f->R * (f->D + f->V));
    for (long i = tid; i < (long)f->T * H; i += nth) {
        const int t = (int)(i / H), h = (int)(i % H);
        float *o = f->o + (size_t)t * H * Vv + (size_t)h * Vv;
        const float *g = f->P + (size_t)t * j->ldp + gofs + (size_t)h * Vv;
        for (int e = 0; e < Vv; e++)
            o[e] *= siluf(g[e]);
        rmsnorm(o, j->L->ssm_norm + (size_t)h * Vv, o, Vv, f->eps_rms);
    }
}

static void gdp_layer(me_forward *f, const nc_layer *L) {
    const int H = f->H, D = f->D, Vv = f->V, R = f->R, T = f->T;
    const long qkv = (long)f->C;
    const long ldp = qkv + (long)H * Vv + (long)H * R + H;
    /* one walk of the six projections that read x */
    const nc_mat *ms[6] = {&L->wq, &L->wk, &L->wv, &L->wg, &L->wbeta, &L->walpha};
    float *ys[6] = {f->P, f->P + (size_t)H * D, f->P + (size_t)H * D * (1 + R), f->P + qkv,
                    f->P + qkv + (size_t)H * Vv, f->P + qkv + (size_t)H * Vv + (size_t)H * R};
    long ld[6] = {ldp, ldp, ldp, ldp, ldp, ldp};
    mm_run(f, f->x, f->d, T, ms, ys, ld, 6, f->q8, f->q8d);
    /* beta and the decay */
    for (int t = 0; t < T; t++) {
        const float *p = f->P + (size_t)t * ldp;
        for (int i = 0; i < H * R; i++)
            f->bt[(size_t)t * H * R + i] = sigmf(p[qkv + (size_t)H * Vv + i]);
        for (int h = 0; h < H; h++)
            f->gt[(size_t)t * H + h] = softplusf(p[qkv + (size_t)H * Vv + (size_t)H * R + h] + L->dt_b[h]) * L->ssm_a[h];
    }
    nc_gdp_job j = {f, L, ldp, 0};
    me_pool_run(conv_task2, &j, f->n_threads);
    if ((long)T * H * (1 + R) < 256)
        norm_task(&j, 0, 1);
    else
        me_pool_run(norm_task, &j, f->n_threads);
    const double tr0 = f->profile ? nowd() : 0;
    atomic_init(&j.next, 0);
    me_pool_run(rec_task, &j, f->n_threads);
    if (f->profile)
        f->t_rec += nowd() - tr0;
    if ((long)T * H < 64)
        gate_task(&j, 0, 1);
    else
        me_pool_run(gate_task, &j, f->n_threads);
    mm1(f, f->o, (long)H * Vv, T, &L->wo, f->y, f->d);
}

/* ------------------------------------------------------------------ MQA + indexer */

static inline void f16_store(uint16_t *dst, const float *src, int n) {
    for (int i = 0; i < n; i += 8)
        _mm_storeu_si128((__m128i *)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), 0));
}


typedef struct {
    me_forward *f;
    const nc_layer *L;
    long ldp;
    /* indexer / attention plan */
    int nitems;
    int item_row[ME_CHUNK_MAX + 256];
    long item_lo[ME_CHUNK_MAX + 256], item_hi[ME_CHUNK_MAX + 256];
    int row_first[ME_CHUNK_MAX], row_n[ME_CHUNK_MAX];
    int row_sparse[ME_CHUNK_MAX];
    atomic_int next;
} nc_attn_job;

/* offsets inside P for an attention layer */
#define AQ(f) 0L
#define AK(f) ((long)(f)->nh * (f)->hd)
#define AV(f) (AK(f) + (f)->hd)
#define AIK(f) (AV(f) + (f)->hd)
#define AIW(f) (AIK(f) + (f)->id)
#define AIQ(f) (AIW(f) + 8)

/* indexer scores of one row over the cells [lo, hi) of its sequence */
static void idx_scores(me_forward *f, const nc_attn_job *j, int t, long lo, long hi, float *sc) {
    const float *p = f->P + (size_t)t * j->ldp;
    const float *qi = p + AIQ(f), *wi = p + AIW(f);
    const int ih = f->ih, id = f->id;
    const float *K = f->S[f->rseq[t]].ikc + (size_t)j->L->aslot * f->n_ctx * id;
    for (long c = lo; c < hi; c++) {
        const float *k = K + (size_t)c * id;
        float s = 0;
        for (int h = 0; h < ih; h++) {
            const float *q = qi + (size_t)h * id;
            __m256 a = _mm256_setzero_ps();
            for (int e = 0; e < id; e += 8)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q + e), _mm256_loadu_ps(k + e), a);
            const float qk = hsum(a);
            s += (qk > 0 ? qk : 0) * wi[h];
        }
        sc[c] = s;
    }
}

/* the k-th largest of v[0..n) (v is permuted): three-way quickselect, because the
 * indexer's scores go through a ReLU and long runs of exact zeros are the common case */
static float kth_largest(float *v, long n, long k) {
    long lo = 0, hi = n; /* the answer is in v[lo..hi) at descending rank k-1 */
    long want = k - 1;
    uint64_t rs = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
    for (;;) {
        if (hi - lo <= 1)
            return v[lo];
        rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
        const float pv = v[lo + (long)(rs % (uint64_t)(hi - lo))];
        /* [lo, gt) > pv, [gt, i) == pv, (lt, hi) < pv */
        long gt = lo, i = lo, lt = hi - 1;
        while (i <= lt) {
            if (v[i] > pv) {
                float t = v[gt]; v[gt] = v[i]; v[i] = t;
                gt++; i++;
            } else if (v[i] < pv) {
                float t = v[lt]; v[lt] = v[i]; v[i] = t;
                lt--;
            } else {
                i++;
            }
        }
        if (want < gt)
            hi = gt;
        else if (want < i)
            return pv;
        else
            lo = i;
    }
}

/* the k largest of sc[0..n), indices into sel (order irrelevant; ties: the earliest) */
static void topk_sel(const float *sc, long n, int k, int *sel, float *tmp) {
    memcpy(tmp, sc, (size_t)n * sizeof *tmp);
    const float th = kth_largest(tmp, n, k);
    long above = 0;
    for (long c = 0; c < n; c++)
        above += sc[c] > th;
    long eq = k - above;
    int m = 0;
    for (long c = 0; c < n && m < k; c++) {
        if (sc[c] > th)
            sel[m++] = (int)c;
        else if (sc[c] == th && eq > 0) {
            sel[m++] = (int)c;
            eq--;
        }
    }
}

static void idx_task(void *arg, int tid, int nth) {
    (void)nth;
    nc_attn_job *j = arg;
    me_forward *f = j->f;
    float *sc = f->isc + (size_t)tid * 2 * (f->n_ctx + 64);
    float *tmp = sc + f->n_ctx + 64;
    for (;;) {
        const int t = atomic_fetch_add(&j->next, 1);
        if (t >= f->T)
            return;
        if (!j->row_sparse[t])
            continue;
        const long n = f->rpos[t] + 1;
        idx_scores(f, j, t, 0, n, sc);
        topk_sel(sc, n, f->itopk, f->isel + (size_t)t * f->itopk, tmp);
    }
}

/* one partial: the cells [lo, hi) of row t's list, every head, a flash-style running max */
static void attn_part(me_forward *f, const nc_attn_job *j, int t, long lo, long hi, nc_part *P) {
    const int nh = f->nh, hd = f->hd;
    const float *q = f->P + (size_t)t * j->ldp + AQ(f);
    const nc_seq *S = &f->S[f->rseq[t]];
    const uint16_t *Kc = S->kc + (size_t)j->L->aslot * f->n_ctx * hd;
    const uint16_t *Vc = S->vc + (size_t)j->L->aslot * f->n_ctx * hd;
    const int *sel = j->row_sparse[t] ? f->isel + (size_t)t * f->itopk : NULL;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nh; h++) {
        P->m[h] = -INFINITY;
        P->l[h] = 0;
    }
    memset(P->acc, 0, sizeof(float) * nh * hd);
    enum { BLK = 32 };
    float s[BLK][16];
    for (long c0 = lo; c0 < hi; c0 += BLK) {
        const int nb = hi - c0 < BLK ? (int)(hi - c0) : BLK;
        float bm[16];
        for (int h = 0; h < nh; h++)
            bm[h] = -INFINITY;
        for (int b = 0; b < nb; b++) {
            const long cell = sel ? sel[c0 + b] : c0 + b;
            const uint16_t *k = Kc + (size_t)cell * hd;
            __m256 kv[32];
            for (int e = 0; e < 32; e++)
                kv[e] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + 8 * e)));
            for (int h = 0; h < nh; h++) {
                const float *qh = q + (size_t)h * hd;
                __m256 a0 = _mm256_mul_ps(kv[0], _mm256_loadu_ps(qh));
                __m256 a1 = _mm256_mul_ps(kv[1], _mm256_loadu_ps(qh + 8));
                for (int e = 2; e < 32; e += 2) {
                    a0 = _mm256_fmadd_ps(kv[e], _mm256_loadu_ps(qh + 8 * e), a0);
                    a1 = _mm256_fmadd_ps(kv[e + 1], _mm256_loadu_ps(qh + 8 * e + 8), a1);
                }
                const float v = hsum(_mm256_add_ps(a0, a1)) * scale;
                s[b][h] = v;
                if (v > bm[h])
                    bm[h] = v;
            }
        }
        for (int h = 0; h < nh; h++) {
            const float mn = bm[h] > P->m[h] ? bm[h] : P->m[h];
            const float corr = expf(P->m[h] - mn);
            if (corr != 1.0f) {
                P->l[h] *= corr;
                const __m256 cv = _mm256_set1_ps(corr);
                float *a = P->acc + (size_t)h * hd;
                for (int e = 0; e < hd; e += 8)
                    _mm256_storeu_ps(a + e, _mm256_mul_ps(_mm256_loadu_ps(a + e), cv));
            }
            P->m[h] = mn;
            for (int b = 0; b < nb; b++) {
                s[b][h] = expf(s[b][h] - mn);
                P->l[h] += s[b][h];
            }
        }
        for (int b = 0; b < nb; b++) {
            const long cell = sel ? sel[c0 + b] : c0 + b;
            const uint16_t *v = Vc + (size_t)cell * hd;
            __m256 vv[32];
            for (int e = 0; e < 32; e++)
                vv[e] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + 8 * e)));
            for (int h = 0; h < nh; h++) {
                const __m256 pw = _mm256_set1_ps(s[b][h]);
                float *a = P->acc + (size_t)h * hd;
                for (int e = 0; e < 32; e++)
                    _mm256_storeu_ps(a + 8 * e, _mm256_fmadd_ps(pw, vv[e], _mm256_loadu_ps(a + 8 * e)));
            }
        }
    }
}

static void attn_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_attn_job *j = arg;
    me_forward *f = j->f;
    for (;;) {
        const int it = atomic_fetch_add(&j->next, 1);
        if (it >= j->nitems)
            return;
        attn_part(f, j, j->item_row[it], j->item_lo[it], j->item_hi[it], &f->parts[it]);
    }
}

typedef struct {
    const nc_layer *L;
    long ldp;
} nc_attn_rows;

static void attn_qnorm_rows(me_forward *f, void *ctx, int t0, int t1) {
    const nc_attn_rows *a = ctx;
    for (int t = t0; t < t1; t++)
        layernorm(f->x + (size_t)t * f->d, a->L->iq_nw, a->L->iq_nb, f->hbuf + (size_t)t * f->d, f->d, f->eps_ln);
}

static void attn_store_rows(me_forward *f, void *ctx, int t0, int t1) {
    const nc_attn_rows *a = ctx;
    const nc_layer *L = a->L;
    const int hd = f->hd, id = f->id;
    const float iws = 1.0f / sqrtf((float)(f->ih * id));
    for (int t = t0; t < t1; t++) {
        float *p = f->P + (size_t)t * a->ldp;
        for (int h = 0; h < f->ih; h++)
            p[AIW(f) + h] *= iws;
        layernorm(p + AIK(f), L->ik_nw, L->ik_nb, p + AIK(f), id, f->eps_ln);
        /* the row's cells */
        nc_seq *S = &f->S[f->rseq[t]];
        const long c = f->rpos[t];
        f16_store(S->kc + ((size_t)L->aslot * f->n_ctx + c) * hd, p + AK(f), hd);
        f16_store(S->vc + ((size_t)L->aslot * f->n_ctx + c) * hd, p + AV(f), hd);
        memcpy(S->ikc + ((size_t)L->aslot * f->n_ctx + c) * id, p + AIK(f), (size_t)id * 4);
    }
}

static void attn_combine_rows(me_forward *f, void *ctx, int t0, int t1);

static void attn_layer(me_forward *f, const nc_layer *L) {
    const int T = f->T, d = f->d, nh = f->nh, hd = f->hd, id = f->id;
    const long ldp = AIQ(f) + (long)f->ih * id;
    /* projections of x: q, k, v, the indexer's key and weights */
    {
        const nc_mat *ms[4] = {&L->aq, &L->ak, &L->av, &L->ik};
        float *ys[4] = {f->P + AQ(f), f->P + AK(f), f->P + AV(f), f->P + AIK(f)};
        long ld[4] = {ldp, ldp, ldp, ldp};
        mm_run(f, f->x, d, T, ms, ys, ld, 4, f->q8, f->q8d);
        mm1(f, f->x, d, T, &L->iproj, f->P + AIW(f), ldp);
    }
    /* the indexer's query reads the layer-normed input */
    {
        nc_attn_rows ar = {L, ldp};
        pfor(f, T, attn_qnorm_rows, &ar);
        mm1(f, f->hbuf, d, T, &L->iqb, f->P + AIQ(f), ldp);
        pfor(f, T, attn_store_rows, &ar);
    }
    nc_attn_job *j = calloc(1, sizeof *j);
    j->f = f;
    j->L = L;
    j->ldp = ldp;
    int any_sparse = 0;
    for (int t = 0; t < T; t++) {
        j->row_sparse[t] = f->rpos[t] + 1 > f->itopk;
        any_sparse |= j->row_sparse[t];
    }
    const double ta0 = f->profile ? nowd() : 0;
    if (any_sparse) {
        atomic_init(&j->next, 0);
        me_pool_run(idx_task, j, f->n_threads);
    }
    /* split each row's cell list so that every thread has work */
    long total = 0;
    for (int t = 0; t < T; t++)
        total += j->row_sparse[t] ? f->itopk : f->rpos[t] + 1;
    const long cap = ME_CHUNK_MAX + 256 < f->nparts ? ME_CHUNK_MAX + 256 : f->nparts;
    long chunk = total / (4L * f->n_threads) + 1;
    if (chunk < 64)
        chunk = 64;
    int ni = 0;
    for (int t = 0; t < T; t++) {
        const long n = j->row_sparse[t] ? f->itopk : f->rpos[t] + 1;
        long pieces = (n + chunk - 1) / chunk;
        if (ni + pieces > cap - (T - t - 1))
            pieces = cap - (T - t - 1) - ni;
        if (pieces < 1)
            pieces = 1;
        j->row_first[t] = ni;
        j->row_n[t] = (int)pieces;
        for (long p = 0; p < pieces; p++) {
            j->item_row[ni] = t;
            j->item_lo[ni] = n * p / pieces;
            j->item_hi[ni] = n * (p + 1) / pieces;
            ni++;
        }
    }
    j->nitems = ni;
    atomic_init(&j->next, 0);
    me_pool_run(attn_task, j, f->n_threads);
    if (f->profile)
        f->t_attn += nowd() - ta0;
    /* combine the partials of every row and head into o */
    pfor(f, T, attn_combine_rows, j);
    free(j);
    mm1(f, f->o, (long)nh * hd, T, &L->ao, f->y, d);
}

static void attn_combine_rows(me_forward *f, void *ctx, int t0, int t1) {
    const nc_attn_job *j = ctx;
    const int nh = f->nh, hd = f->hd;
    for (int t = t0; t < t1; t++) {
        float *out = f->o + (size_t)t * nh * hd;
        for (int h = 0; h < nh; h++) {
            float m = -INFINITY;
            for (int p = 0; p < j->row_n[t]; p++) {
                const nc_part *P = &f->parts[j->row_first[t] + p];
                if (P->m[h] > m)
                    m = P->m[h];
            }
            float l = 0;
            float *o = out + (size_t)h * hd;
            memset(o, 0, sizeof(float) * hd);
            for (int p = 0; p < j->row_n[t]; p++) {
                const nc_part *P = &f->parts[j->row_first[t] + p];
                if (P->l[h] == 0)
                    continue;
                const float c = expf(P->m[h] - m);
                l += P->l[h] * c;
                for (int e = 0; e < hd; e++)
                    o[e] += P->acc[(size_t)h * hd + e] * c;
            }
            const float il = l > 0 ? 1.0f / l : 0;
            for (int e = 0; e < hd; e++)
                o[e] *= il;
        }
    }
}

/* ------------------------------------------------------------------ FFN */

static void act_task_body(float *h, long n) {
    for (long i = 0; i < n; i++)
        h[i] = relu2c(h[i]);
}

typedef struct {
    float *h;
    long n;
} nc_act_job;

static void act_task(void *arg, int tid, int nth) {
    nc_act_job *j = arg;
    const long per = (j->n + nth - 1) / nth;
    const long a = per * tid, b = a + per < j->n ? a + per : j->n;
    if (a < b)
        act_task_body(j->h + a, b - a);
}

static void act(me_forward *f, float *h, long n) {
    nc_act_job j = {h, n};
    if (n < 32768)
        act_task_body(h, n);
    else
        me_pool_run(act_task, &j, f->n_threads);
}

static void dense_ffn(me_forward *f, const nc_layer *L) {
    const int T = f->T;
    const long nff = L->up.rows;
    mm1(f, f->x2, f->d, T, &L->up, f->hbuf, nff);
    act(f, f->hbuf, (long)T * nff);
    mm1(f, f->hbuf, nff, T, &L->down, f->ffo, f->d);
}

/* --- the routed experts */

typedef struct {
    me_forward *f;
    const nc_layer *L;
    int ne;               /* active experts */
    int eid[ME_CHUNK_MAX * NC_TOPK_MAX];
    int efirst[ME_CHUNK_MAX * NC_TOPK_MAX + 1]; /* into slots */
    int slots[ME_CHUNK_MAX * NC_TOPK_MAX];      /* t*topk + k, grouped by expert */
    int sinv[ME_CHUNK_MAX * NC_TOPK_MAX];       /* (t*topk + k) -> its slot */
    long nblk_up, nblk_dn, rb_up, rb_dn;
    atomic_long next;
    int phase;
    int wide; /* a prompt chunk: per-256 operands and rows decoded once (me_mm_mxfp4r) */
} nc_moe_job;

static void moe_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    nc_moe_job *j = arg;
    me_forward *f = j->f;
    const nc_layer *L = j->L;
    const long F = L->eup.rows, lat = f->lat;
    const long nb = j->phase == 0 ? j->nblk_up : j->nblk_dn;
    const long rb = j->phase == 0 ? j->rb_up : j->rb_dn;
    const long per_e = (j->phase == 0 ? F : lat + rb - 1) / rb;
    (void)per_e;
    const long bpe = j->phase == 0 ? (F + rb - 1) / rb : (lat + rb - 1) / rb;
    for (;;) {
        const long it = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (it >= nb)
            return;
        const int ei = (int)(it / bpe);
        const long r0 = (it % bpe) * rb;
        const int e = j->eid[ei], s0 = j->efirst[ei], ns = j->efirst[ei + 1] - s0;
        if (j->phase == 0) {
            const long r1 = r0 + rb < F ? r0 + rb : F;
            /* the expert's token rows, gathered: slots s0..s0+ns of q8b are its operands */
            const void *W = (const uint8_t *)L->eup.w + (size_t)e * L->eup.estride;
            float *y = f->eh + (size_t)s0 * F;
            if (L->eup.type == ME_MXFP4 && j->wide)
                me_mm_mxfp4r(W, L->eup.rb, r0, r1, lat, f->q8b + (size_t)s0 * lat, f->q8bd + (size_t)s0 * (lat / 256), ns, y, F);
            else if (L->eup.type == ME_MXFP4)
                me_mm_mxfp4(W, L->eup.rb, r0, r1, lat, f->q8b + (size_t)s0 * lat, f->q8bd + (size_t)s0 * (lat / 32), ns, y, F);
            else
                me_mm_q8_0(W, L->eup.rb, r0, r1, lat, f->q8b + (size_t)s0 * lat, f->q8bd + (size_t)s0 * (lat / 32), ns, y, F);
        } else {
            const long r1 = r0 + rb < lat ? r0 + rb : lat;
            const void *W = (const uint8_t *)L->edown.w + (size_t)e * L->edown.estride;
            float *y = f->eo + (size_t)s0 * lat;
            if (L->edown.type == ME_MXFP4 && j->wide)
                me_mm_mxfp4r(W, L->edown.rb, r0, r1, F, f->q8e + (size_t)s0 * F, f->q8ed + (size_t)s0 * (F / 256), ns, y, lat);
            else if (L->edown.type == ME_MXFP4)
                me_mm_mxfp4(W, L->edown.rb, r0, r1, F, f->q8e + (size_t)s0 * F, f->q8ed + (size_t)s0 * (F / 32), ns, y, lat);
            else
                me_mm_q8_0(W, L->edown.rb, r0, r1, F, f->q8e + (size_t)s0 * F, f->q8ed + (size_t)s0 * (F / 32), ns, y, lat);
        }
    }
}

typedef struct {
    me_forward *f;
    long F;
    int n;
    int wide;
} nc_eact_job;

static void eact_task(void *arg, int tid, int nth) {
    nc_eact_job *j = arg;
    me_forward *f = j->f;
    for (int s = tid; s < j->n; s += nth) {
        float *h = f->eh + (size_t)s * j->F;
        act_task_body(h, j->F);
        if (j->wide)
            me_q8s_row(h, j->F, f->q8e + (size_t)s * j->F, f->q8ed + (size_t)s * (j->F / 256));
        else
            me_q8a_row(h, j->F, f->q8e + (size_t)s * j->F, f->q8ed + (size_t)s * (j->F / 32));
    }
}

static void moe_route_rows(me_forward *f, void *ctx, int t0, int t1) {
    const nc_layer *L = ctx;
    const int NE = f->n_expert, K = L->n_used;
    float sb[1024];
    for (int t = t0; t < t1; t++) {
        float *lg = f->lg + (size_t)t * NE;
        for (int e = 0; e < NE; e++) {
            lg[e] = sigmf(lg[e]);
            sb[e] = lg[e] + L->eb[e];
        }
        int *sel = f->sel + (size_t)t * NC_TOPK_MAX;
        float *w = f->selw + (size_t)t * NC_TOPK_MAX;
        for (int k = 0; k < K; k++) {
            int best = 0;
            for (int e = 1; e < NE; e++)
                if (sb[e] > sb[best])
                    best = e;
            sel[k] = best;
            w[k] = lg[best];
            sb[best] = -INFINITY;
        }
        float sum = 0;
        for (int k = 0; k < K; k++)
            sum += w[k];
        if (sum < 6.103515625e-5f)
            sum = 6.103515625e-5f;
        for (int k = 0; k < K; k++)
            w[k] = w[k] / sum * f->w_scale;
    }
}

static void moe_group(me_forward *f, const nc_layer *L, nc_moe_job *j) {
    const int T = f->T, NE = f->n_expert, K = L->n_used;
    int cnt[1024], at[1024];
    memset(cnt, 0, sizeof(int) * NE);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++)
            cnt[f->sel[(size_t)t * NC_TOPK_MAX + k]]++;
    int ne = 0, acc = 0;
    for (int e = 0; e < NE; e++)
        if (cnt[e]) {
            j->eid[ne] = e;
            j->efirst[ne] = acc;
            at[e] = acc;
            acc += cnt[e];
            ne++;
        }
    j->efirst[ne] = acc;
    j->ne = ne;
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            const int e = f->sel[(size_t)t * NC_TOPK_MAX + k];
            j->sinv[t * NC_TOPK_MAX + k] = at[e];
            j->slots[at[e]++] = t * NC_TOPK_MAX + k;
        }
}

static void moe_gather_slots(me_forward *f, void *ctx, int s0, int s1) {
    const nc_moe_job *j = ctx;
    const int lat = f->lat;
    for (int s = s0; s < s1; s++) {
        const int t = j->slots[s] / NC_TOPK_MAX;
        if (j->wide)
            me_q8s_row(f->lat_in + (size_t)t * lat, lat, f->q8b + (size_t)s * lat, f->q8bd + (size_t)s * (lat / 256));
        else
            me_q8a_row(f->lat_in + (size_t)t * lat, lat, f->q8b + (size_t)s * lat, f->q8bd + (size_t)s * (lat / 32));
    }
}

static void moe_sum_rows(me_forward *f, void *ctx, int t0, int t1) {
    const nc_moe_job *j = ctx;
    const nc_layer *L = j->L;
    const int lat = f->lat, K = L->n_used;
    for (int t = t0; t < t1; t++) {
        float *lo = f->lat_out + (size_t)t * lat;
        memset(lo, 0, sizeof(float) * lat);
        for (int k = 0; k < K; k++) {
            const float w = f->selw[(size_t)t * NC_TOPK_MAX + k];
            const float *eo = f->eo + (size_t)j->sinv[t * NC_TOPK_MAX + k] * lat;
            for (int e = 0; e < lat; e++)
                lo[e] += w * eo[e];
        }
        rmsnorm(lo, L->routed_norm, lo, lat, f->eps_rms);
    }
}

static void add_y_rows(me_forward *f, void *ctx, int t0, int t1) {
    (void)ctx;
    const size_t a = (size_t)t0 * f->d, b = (size_t)t1 * f->d;
    for (size_t i = a; i < b; i++)
        f->ffo[i] += f->y[i];
}

static void moe_ffn(me_forward *f, const nc_layer *L) {
    const int T = f->T, d = f->d, lat = f->lat, NE = f->n_expert;
    /* router logits and the latent from the routed input xr */
    mm1(f, f->xr, d, T, &L->router, f->lg, NE);
    mm1(f, f->xr, d, T, &L->ldown, f->lat_in, lat);
    /* routing: sigmoid, top-K on sigmoid + bias, weights the unbiased sigmoids, normalised */
    pfor(f, T, moe_route_rows, (void *)L);
    /* group the T*K slots by expert */
    nc_moe_job *j = malloc(sizeof *j);
    j->f = f;
    j->L = L;
    /* a prompt chunk walks its experts row-decoded (several tokens share each row); a step
     * or a verify window keeps the per-32 operand, where the walk is the bus anyway */
    j->wide = T >= 16 && L->eup.type == ME_MXFP4 && f->lat % 256 == 0 && L->eup.rows % 256 == 0;
    moe_group(f, L, j);
    const int nsl = j->efirst[j->ne];
    /* the latent operand, one row per slot */
    pfor(f, nsl, moe_gather_slots, j);
    const long F = L->eup.rows;
    j->rb_up = T == 1 ? 128 : 512;
    j->rb_dn = T == 1 ? 64 : 256;
    j->nblk_up = (long)j->ne * ((F + j->rb_up - 1) / j->rb_up);
    j->nblk_dn = (long)j->ne * ((lat + j->rb_dn - 1) / j->rb_dn);
    j->phase = 0;
    atomic_init(&j->next, 0);
    const double te0 = f->profile ? nowd() : 0;
    me_pool_run(moe_task, j, f->n_threads);
    nc_eact_job ea = {f, F, nsl, j->wide};
    me_pool_run(eact_task, &ea, f->n_threads);
    j->phase = 1;
    atomic_init(&j->next, 0);
    me_pool_run(moe_task, j, f->n_threads);
    if (f->profile)
        f->t_exp += nowd() - te0;
    /* weighted sum per token, the routed norm */
    pfor(f, T, moe_sum_rows, j);
    free(j);
    /* shared expert on x2, latent back up, summed */
    const long Fs = L->sup.rows;
    mm1(f, f->x2, d, T, &L->sup, f->hbuf, Fs);
    act(f, f->hbuf, (long)T * Fs);
    mm1(f, f->hbuf, Fs, T, &L->sdown, f->ffo, d);
    mm1(f, f->lat_out, lat, T, &L->lup, f->y, d);
    pfor(f, T, add_y_rows, NULL);
}

/* ------------------------------------------------------------------ the chunk */

static void embed_rows(me_forward *f, const int *tok, const float *const *emb) {
    const int d = f->d;
    for (int t = 0; t < f->T; t++) {
        float *s = f->st + (size_t)t * NC_NS * d;
        if (emb && emb[t]) {
            /* an image row: the tower's output is the row's embedding */
            for (int i = 0; i < d; i++)
                s[i] = s[d + i] = s[2 * d + i] = emb[t][i];
            continue;
        }
        const uint16_t *e = (const uint16_t *)f->embd + (size_t)tok[t] * d;
        for (int i = 0; i < d; i++) {
            uint32_t u = (uint32_t)e[i] << 16;
            float v;
            memcpy(&v, &u, 4);
            s[i] = s[d + i] = s[2 * d + i] = v;
        }
    }
}

static int count_nonfinite(const float *x, long n) {
    int bad = 0;
    for (long i = 0; i < n; i++)
        bad += !isfinite(x[i]);
    return bad;
}

static void prof(me_forward *f, int st, double *t0) {
    if (!f->profile)
        return;
    const double t = nowd();
    f->dg.stage_seconds[st] += t - *t0;
    *t0 = t;
}

/* Run T rows. Positions come from each row's sequence. */
static void mtp_catchup(me_forward *f, long upto);

static int run_rows_emb(me_forward *f, const int *tok, const int *seq, int T, const float *const *emb) {
    if (T < 1 || T > f->Tmax)
        return -1;
    f->T = T;
    for (int t = 0; t < T; t++) {
        const int s = seq ? seq[t] : 0;
        if (s < 0 || s >= f->n_seq || tok[t] < 0 || tok[t] >= f->vocab)
            return -1;
        f->rseq[t] = s;
    }
    {
        long next[ME_MAX_SEQ];
        for (int s = 0; s < f->n_seq; s++)
            next[s] = f->S[s].pos;
        for (int t = 0; t < T; t++) {
            const int s = f->rseq[t];
            if (next[s] >= f->n_ctx) {
                f->dg.over_ctx++;
                return -3;
            }
            f->rpos[t] = next[s]++;
        }
    }
    const double tstart = nowd();
    double t0 = tstart;
    const int pf_on = f->progf && f->pf_total > 0 && T > 1;
    double pf_t[NC_MAXL + 1];
    embed_rows(f, tok, emb);
    prof(f, ME_ST_EMBED, &t0);
    if (pf_on)
        pf_t[0] = nowd();
    for (int il = 0; il < f->nl; il++) {
        const nc_layer *L = &f->L[il];
        hc_read(f, L->hc_attn_read, L->attn_norm, f->x);
        if (L->moe)
            hc_read(f, L->hc_moe_read, L->pre_exp_norm, f->xr);
        if (L->recr)
            gdp_layer(f, L);
        else
            attn_layer(f, L);
        prof(f, ME_ST_BLOCK_CORE, &t0);
        hc_write(f, L->hc_attn_mix, L->hc_attn_write, f->y);
        prof(f, ME_ST_HC_ATTN, &t0);
        if (L->ffn_dense || L->moe) {
            hc_read(f, L->hc_ffn_read, L->ffn_norm, f->x2);
            if (L->moe)
                moe_ffn(f, L);
            else
                dense_ffn(f, L);
            prof(f, ME_ST_MOE, &t0);
            hc_write(f, L->hc_ffn_mix, L->hc_ffn_write, f->ffo);
            prof(f, ME_ST_HC_FFN, &t0);
        }
        if (pf_on) {
            pf_t[il + 1] = nowd();
            const long part = f->pf_have ? (long)T * f->pf_cum[il] / 10000
                                         : (long)T * (long)(il + 1) / (long)f->nl;
            f->progf(f->progf_user, f->pf_base + part, f->pf_total);
        }
    }
    if (pf_on) {
        const double span = pf_t[f->nl] - pf_t[0];
        if (span > 0.0) {
            for (int il = 0; il < f->nl; il++)
                f->pf_cum[il] = (int)((pf_t[il + 1] - pf_t[0]) / span * 10000.0 + 0.5);
            f->pf_cum[f->nl - 1] = 10000;
            f->pf_have = 1;
        }
    }
    /* the head's input, every row */
    hc_read(f, f->head_read, f->out_norm, f->hfin);
    prof(f, ME_ST_HEAD, &t0);
    for (int t = 0; t < T; t++) {
        nc_seq *S = &f->S[f->rseq[t]];
        S->ids[f->rpos[t]] = (uint32_t)tok[t];
        S->pos = f->rpos[t] + 1;
        if (f->has_mtp && f->rseq[t] == 0)
            memcpy(f->hring + (size_t)(f->rpos[t] % NC_RING) * f->d, f->hfin + (size_t)t * f->d,
                   (size_t)f->d * 4);
    }
    f->win_rows = T;
    f->lgc_rows = 0;
    f->dg.steps += 1;
    if (f->has_mtp && f->n_seq == 1) {
        /* the rows a window will rewind past are caught up again from where it stands */
        const double tm = nowd();
        mtp_catchup(f, f->S[0].pos);
        f->dg.stage_seconds[ME_ST_PLE] += nowd() - tm;
    }
    const int bad = count_nonfinite(f->hfin, (long)T * f->d);
    f->dg.nonfinite += bad;
    f->dg.step_seconds = nowd() - tstart;
    return bad ? -2 : 0;
}

static int run_rows(me_forward *f, const int *tok, const int *seq, int T) {
    return run_rows_emb(f, tok, seq, T, NULL);
}

/* logits of rows [r0, r0+n) of the last chunk */
static int head_rows(me_forward *f, int r0, int n, float *out) {
    double t0 = nowd();
    mm1(f, f->hfin + (size_t)r0 * f->d, f->d, n, &f->out, out, f->vocab);
    prof(f, ME_ST_LMHEAD, &t0);
    float mx = 0;
    for (long i = 0; i < (long)n * f->vocab; i++)
        if (fabsf(out[i]) > mx)
            mx = fabsf(out[i]);
    if (mx > f->dg.max_abs_logits)
        f->dg.max_abs_logits = mx;
    return count_nonfinite(out, (long)n * f->vocab) ? -2 : 0;
}

/* ------------------------------------------------------------------ the draft head */

/* T rows of the nextn block (upstream build_mtp): row t is token tok[t] at position
 * pos[t], paired with h_in row t (the trunk's head input one position earlier, or the
 * head's own output when chaining). Writes the head's cache slot at pos[t]; h_out and
 * logits are optional. The trunk's chunk state (T, rows, hfin) is left as it was. */
static int mtp_rows(me_forward *f, const int *tok, const long *pos, const float *h_in, int T,
                    float *h_out, float *logits) {
    if (!f->has_mtp || T < 1 || T > f->Tmax)
        return -1;
    const int d = f->d;
    const int sT = f->T, swin = f->win_rows;
    int srs[ME_CHUNK_MAX];
    long srp[ME_CHUNK_MAX];
    memcpy(srs, f->rseq, sizeof(int) * (size_t)sT);
    memcpy(srp, f->rpos, sizeof(long) * (size_t)sT);
    f->T = T;
    for (int t = 0; t < T; t++) {
        f->rseq[t] = 0;
        f->rpos[t] = pos[t];
    }
    /* [enorm(embed) | hnorm(h)] -> eh_proj */
    float *cat = f->hbuf;
    for (int t = 0; t < T; t++) {
        const me_block_q8_0 *e = (const me_block_q8_0 *)((const uint8_t *)f->m_embd +
                                                          (size_t)tok[t] * (d / 32) * 34);
        float *c = cat + (size_t)t * 2 * d;
        for (int b = 0; b < d / 32; b++) {
            const float sc = me_f16_to_f32(e[b].d.d);
            for (int j = 0; j < 32; j++)
                c[32 * b + j] = sc * e[b].qs[j];
        }
        rmsnorm(c, f->m_enorm, c, d, f->eps_rms);
        rmsnorm(h_in + (size_t)t * d, f->m_hnorm, c + d, d, f->eps_rms);
    }
    mm1(f, cat, 2L * d, T, &f->m_eh, f->mx, d);
    const nc_layer *L = &f->M;
    for (int t = 0; t < T; t++)
        rmsnorm(f->mx + (size_t)t * d, L->attn_norm, f->x + (size_t)t * d, d, f->eps_rms);
    attn_layer(f, L);
    for (long i = 0; i < (long)T * d; i++)
        f->mres[i] = f->mx[i] + f->y[i];
    for (int t = 0; t < T; t++) {
        rmsnorm(f->mres + (size_t)t * d, L->ffn_norm, f->x2 + (size_t)t * d, d, f->eps_rms);
        if (L->pre_exp_norm)
            rmsnorm(f->mx + (size_t)t * d, L->pre_exp_norm, f->xr + (size_t)t * d, d, f->eps_rms);
        else
            memcpy(f->xr + (size_t)t * d, f->x2 + (size_t)t * d, (size_t)d * 4);
    }
    moe_ffn(f, L);
    if (h_out || logits) {
        float *ho = h_out ? h_out : f->mh;
        for (int t = 0; t < T; t++) {
            float *r = f->mres + (size_t)t * d;
            const float *a = f->ffo + (size_t)t * d;
            for (int e = 0; e < d; e++)
                r[e] += a[e];
            rmsnorm(r, f->m_shnorm, ho + (size_t)t * d, d, f->eps_rms);
        }
        if (logits)
            mm1(f, ho, d, T, &f->m_out, logits, f->vocab);
    }
    f->T = sT;
    f->win_rows = swin;
    memcpy(f->rseq, srs, sizeof(int) * (size_t)sT);
    memcpy(f->rpos, srp, sizeof(long) * (size_t)sT);
    return 0;
}

/* the head's cache rows for positions [mtp_done, upto) of sequence 0, from the true
 * tokens and the trunk's own hidden rows: the catch-up llama.cpp's MTP context does after
 * every target batch (common/speculative.cpp, process()) */
static void mtp_catchup(me_forward *f, long upto) {
    if (!f->has_mtp || !f->mtp_on)
        return;
    nc_seq *S = &f->S[0];
    if (f->mtp_done > upto)
        f->mtp_done = upto;
    if (upto - f->mtp_done > NC_RING - 1)
        f->mtp_done = upto - (NC_RING - 1); /* rows older than the ring were lost */
    int tok[ME_CHUNK_MAX];
    long pos[ME_CHUNK_MAX];
    float *h = f->eo; /* T x d of scratch the head's own walk does not touch before reading */
    while (f->mtp_done < upto) {
        int T = (int)(upto - f->mtp_done < f->Tmax ? upto - f->mtp_done : f->Tmax);
        /* the head's walk needs its own scratch for h: use mh, sized T x d */
        h = f->mh;
        for (int t = 0; t < T; t++) {
            const long p = f->mtp_done + t;
            tok[t] = (int)S->ids[p];
            pos[t] = p;
            if (p == 0)
                memset(h + (size_t)t * f->d, 0, (size_t)f->d * 4);
            else
                memcpy(h + (size_t)t * f->d, f->hring + (size_t)((p - 1) % NC_RING) * f->d, (size_t)f->d * 4);
        }
        /* mh is the input here, so the outputs go nowhere */
        if (mtp_rows(f, tok, pos, h, T, NULL, NULL))
            return;
        f->mtp_done += T;
    }
}

/* ------------------------------------------------------------------ entry points */

int me_forward_step(me_forward *f, int token, float *logits_out) {
    return me_forward_step_seq(f, 0, token, logits_out);
}

int me_forward_step_seq(me_forward *f, int s, int token, float *logits_out) {
    if (!f)
        return -1;
    int seq[1] = {s};
    int rc = run_rows(f, &token, seq, 1);
    if (rc)
        return rc;
    return logits_out ? head_rows(f, 0, 1, logits_out) : 0;
}

static int prefill_emb(me_forward *f, int s, const int *tokens, long n, float *logits_out,
                       const float *const *emb);

int me_forward_prefill_seq(me_forward *f, int s, const int *tokens, long n, float *logits_out) {
    return prefill_emb(f, s, tokens, n, logits_out, NULL);
}

static int prefill_emb(me_forward *f, int s, const int *tokens, long n, float *logits_out,
                       const float *const *emb) {
    if (!f || !tokens || n < 1 || s < 0 || s >= f->n_seq)
        return -1;
    int seq[ME_CHUNK_MAX];
    for (int i = 0; i < ME_CHUNK_MAX; i++)
        seq[i] = s;
    const int W = f->Tmax;
    for (long done = 0; done < n;) {
        const int T = (int)(n - done < W ? n - done : W);
        f->pf_base = done;
        f->pf_total = n;
        int rc = run_rows_emb(f, tokens + done, seq, T, emb ? emb + done : NULL);
        f->pf_total = 0;
        if (rc)
            return rc;
        done += T;
        /* after the chunk, so a hook hears tokens that are fed, and not after the last */
        if (f->prog && done < n && f->prog(f->prog_user, done, n))
            return -4;
    }
    return logits_out ? head_rows(f, f->T - 1, 1, logits_out) : 0;
}

int me_forward_prefill(me_forward *f, const int *tokens, long n, float *logits_out) {
    return me_forward_prefill_seq(f, 0, tokens, n, logits_out);
}

int me_forward_prefill_mm(me_forward *f, int s, const int *tokens, long n,
                          const float *const *row_emb, const int32_t *row_pos, float *logits_out) {
    (void)row_pos; /* NoPE: an image row has no position beyond its place */
    return prefill_emb(f, s, tokens, n, logits_out, row_emb);
}

int me_forward_step_batch(me_forward *f, const int *tokens, int B, float *logits_out) {
    int seq[ME_MAX_SEQ];
    if (!f || B < 1 || B > f->n_seq)
        return -1;
    for (int i = 0; i < B; i++)
        seq[i] = i;
    return me_forward_step_batch_rows(f, tokens, seq, B, logits_out);
}

int me_forward_step_batch_rows(me_forward *f, const int *tokens, const int *rseq, int B,
                               float *logits_out) {
    if (!f || !tokens || !rseq || B < 1 || B > f->Tmax)
        return -1;
    /* rows of one sequence must be consecutive for the recurrences: a stable sort by
     * sequence, and the logits put back in the caller's order */
    int ord[ME_CHUNK_MAX], tk[ME_CHUNK_MAX], sq[ME_CHUNK_MAX], n = 0;
    for (int s = 0; s < f->n_seq; s++)
        for (int i = 0; i < B; i++)
            if (rseq[i] == s) {
                ord[n] = i;
                tk[n] = tokens[i];
                sq[n] = s;
                n++;
            }
    if (n != B)
        return -1;
    int rc = run_rows(f, tk, sq, B);
    if (rc)
        return rc;
    if (!logits_out)
        return 0;
    float *tmp = malloc((size_t)B * f->vocab * sizeof(float));
    if (!tmp)
        return -1;
    rc = head_rows(f, 0, B, tmp);
    for (int r = 0; r < B; r++)
        memcpy(logits_out + (size_t)ord[r] * f->vocab, tmp + (size_t)r * f->vocab, (size_t)f->vocab * 4);
    free(tmp);
    return rc;
}

long me_forward_seq_pos(const me_forward *f, int s) {
    return f && s >= 0 && s < f->n_seq ? f->S[s].pos : -1;
}
int me_forward_n_seq(const me_forward *f) { return f ? f->n_seq : 0; }
int me_forward_mrope(const me_forward *f, int s) {
    (void)f;
    (void)s;
    return 0;
}

long me_forward_vocab(const me_forward *f) { return f ? f->vocab : 0; }
int me_forward_ctx(const me_forward *f) { return f ? (int)f->n_ctx : 0; }
long me_forward_pos(const me_forward *f) { return f ? f->S[0].pos : 0; }
int me_forward_kv_q8(const me_forward *f) {
    (void)f;
    return 0;
}

void me_forward_state_bytes(const me_forward *f, size_t *total, size_t *per_token) {
    if (!f) {
        if (total) *total = 0;
        if (per_token) *per_token = 0;
        return;
    }
    const size_t fixed = (size_t)f->nrecr * f->H * f->V * f->D * 4 + (size_t)f->nrecr * 3 * f->C * 4;
    const size_t pt = (size_t)f->nslot * (2 * f->hd * 2 + f->id * 4) + 4;
    if (total)
        *total = (fixed + pt * f->n_ctx) * f->n_seq;
    if (per_token)
        *per_token = pt;
}

/* --- rewind points */

size_t me_state_size(const me_forward *f) {
    if (!f)
        return 0;
    return (size_t)f->nrecr * f->H * f->V * f->D * 4 + (size_t)f->nrecr * 3 * f->C * 4 +
           (size_t)f->n_ctx * 4;
}

me_state *me_state_new(const me_forward *f) {
    if (!f)
        return NULL;
    me_state *s = calloc(1, sizeof *s);
    if (!s)
        return NULL;
    s->gdp_b = (size_t)f->nrecr * f->H * f->V * f->D * 4;
    s->conv_b = (size_t)f->nrecr * 3 * f->C * 4;
    s->n_ctx = (size_t)f->n_ctx;
    s->buf = malloc(s->gdp_b + s->conv_b);
    s->ids = malloc(s->n_ctx * 4);
    if (!s->buf || !s->ids) {
        me_state_free(s);
        return NULL;
    }
    return s;
}

void me_state_free(me_state *s) {
    if (!s)
        return;
    free(s->buf);
    free(s->ids);
    free(s);
}

long me_state_pos(const me_state *s) { return s ? s->pos : -1; }
const uint32_t *me_state_ids(const me_state *s) { return s ? s->ids : NULL; }
int me_state_set_ids(me_state *s, const int *ids, long n) {
    if (!s || n < 0 || (size_t)n > s->n_ctx)
        return -1;
    for (long i = 0; i < n; i++)
        s->ids[i] = (uint32_t)ids[i];
    return 0;
}

typedef struct {
    char *dst;
    const char *src;
    size_t n;
} nc_copy;

static void copy_task(void *arg, int tid, int nth) {
    nc_copy *c = arg;
    size_t per = (c->n / nth + 63) & ~(size_t)63;
    size_t a = per * tid;
    if (a >= c->n)
        return;
    size_t b = a + per < c->n ? a + per : c->n;
    memcpy(c->dst + a, c->src + a, b - a);
}

static void pcopy(me_forward *f, void *dst, const void *src, size_t n) {
    nc_copy c = {dst, src, n};
    if (n < (1u << 20))
        memcpy(dst, src, n);
    else
        me_pool_run(copy_task, &c, f->n_threads);
}

static int state_ok(const me_forward *f, const me_state *s) {
    return f && s && s->n_ctx == (size_t)f->n_ctx &&
           s->gdp_b == (size_t)f->nrecr * f->H * f->V * f->D * 4 &&
           s->conv_b == (size_t)f->nrecr * 3 * f->C * 4;
}

int me_forward_snapshot(const me_forward *f, me_state *out) {
    if (!state_ok(f, out) || f->n_seq > 1)
        return -1;
    me_forward *ff = (me_forward *)f;
    pcopy(ff, out->buf, f->S[0].gdp, out->gdp_b);
    pcopy(ff, (char *)out->buf + out->gdp_b, f->S[0].conv, out->conv_b);
    memcpy(out->ids, f->S[0].ids, (size_t)f->S[0].pos * 4);
    out->pos = f->S[0].pos;
    return 0;
}

int me_forward_restore(me_forward *f, const me_state *in) {
    if (!state_ok(f, in) || f->n_seq > 1 || in->pos > f->n_ctx)
        return -1;
    pcopy(f, f->S[0].gdp, in->buf, in->gdp_b);
    pcopy(f, f->S[0].conv, (const char *)in->buf + in->gdp_b, in->conv_b);
    memcpy(f->S[0].ids, in->ids, (size_t)in->pos * 4);
    /* the head's rows below the restored position came with the cells (they are a slot
     * of them); its catch-up point cannot be past the position */
    if (f->mtp_done > in->pos)
        f->mtp_done = in->pos;
    f->S[0].pos = in->pos;
    return 0;
}

static size_t cells_walk(me_forward *f, long from, long to, char *buf, int put) {
    const size_t n = (size_t)(to - from), hd = f->hd, id = f->id, C = (size_t)f->n_ctx;
    size_t o = 0;
    nc_seq *S = &f->S[0];
#define MOVE(ptr, bytes)                                                                           \
    do {                                                                                           \
        if (buf) {                                                                                 \
            if (put)                                                                               \
                memcpy((ptr), buf + o, (bytes));                                                   \
            else                                                                                   \
                memcpy(buf + o, (ptr), (bytes));                                                   \
        }                                                                                          \
        o += (bytes);                                                                              \
    } while (0)
    for (int a = 0; a < f->nslot; a++) {
        MOVE(S->kc + ((size_t)a * C + from) * hd, n * hd * 2);
        MOVE(S->vc + ((size_t)a * C + from) * hd, n * hd * 2);
        MOVE(S->ikc + ((size_t)a * C + from) * id, n * id * 4);
    }
    MOVE(S->ids + from, n * 4);
#undef MOVE
    return o;
}

size_t me_forward_cells_bytes(me_forward *f, long from, long to) {
    if (!f || f->n_seq > 1 || from < 0 || to <= from || to > f->n_ctx)
        return 0;
    return cells_walk(f, from, to, NULL, 0);
}
int me_forward_cells_get(me_forward *f, long from, long to, void *buf) {
    if (!me_forward_cells_bytes(f, from, to) || !buf)
        return -1;
    cells_walk(f, from, to, buf, 0);
    return 0;
}
int me_forward_cells_put(me_forward *f, long from, long to, const void *buf) {
    if (!me_forward_cells_bytes(f, from, to) || !buf)
        return -1;
    cells_walk(f, from, to, (char *)buf, 1);
    return 0;
}

long me_forward_hidden(const me_forward *f, float *dst, long n) {
    if (!f || !dst || n < f->d)
        return -1;
    memcpy(dst, f->hfin + (size_t)(f->T - 1) * f->d, (size_t)f->d * 4);
    return f->d;
}

void me_forward_diag_of(const me_forward *f, me_forward_diag *out) {
    if (f && out)
        *out = f->dg;
}

/* --- speculative windows */

me_ckpt *me_ckpt_new(const me_forward *f, int rows) {
    if (!f || rows < 2 || rows > ME_CHUNK_MAX)
        return NULL;
    me_ckpt *c = calloc(1, sizeof *c);
    if (!c)
        return NULL;
    c->rows = rows;
    c->stride = ((size_t)f->nrecr * f->H * f->V * f->D + (size_t)f->nrecr * 3 * f->C);
    c->buf = me_alloc_huge(c->stride * 4 * (size_t)(rows - 1));
    if (!c->buf) {
        free(c);
        return NULL;
    }
    memset(c->buf, 0, c->stride * 4 * (size_t)(rows - 1));
    return c;
}

void me_ckpt_free(me_ckpt *c) {
    if (!c)
        return;
    me_free_huge(c->buf, c->stride * 4 * (size_t)(c->rows - 1));
    free(c);
}

int me_forward_step_window(me_forward *f, const int *tokens, int T, me_ckpt *c) {
    if (!f || !c || !tokens || T < 1 || T > c->rows || f->n_seq > 1)
        return -1;
    c->pos = f->S[0].pos;
    c->kept = T > 1 ? T : 0;
    f->ck = T > 1 ? c : NULL;
    int seq[ME_CHUNK_MAX] = {0};
    const int rc = run_rows(f, tokens, seq, T);
    f->ck = NULL;
    return rc;
}

int me_forward_window_logits(me_forward *f, int rows, float *logits_out) {
    if (!f || !logits_out || rows < 1 || rows > f->win_rows)
        return -1;
    return head_rows(f, 0, rows, logits_out);
}

int me_forward_row_logits(me_forward *f, int row, float *logits_out) {
    if (!f || !logits_out || row < 0 || row >= f->win_rows)
        return -1;
    const size_t V = (size_t)f->vocab;
    if (row >= f->lgc_rows) {
        /* every row of the window at once: one walk of the head instead of one per row */
        if (f->lgc_cap < f->win_rows) {
            free(f->lgc);
            f->lgc = malloc((size_t)f->win_rows * V * 4);
            if (!f->lgc)
                return -1;
            f->lgc_cap = f->win_rows;
        }
        const int rc = head_rows(f, 0, f->win_rows, f->lgc);
        if (rc)
            return rc;
        f->lgc_rows = f->win_rows;
    }
    memcpy(logits_out, f->lgc + (size_t)row * V, V * 4);
    return 0;
}

long me_forward_rewind(me_forward *f, me_ckpt *c, int boundary) {
    if (!f || !c || f->n_seq > 1 || boundary < 1 || boundary >= (c->kept ? c->kept : c->rows))
        return -1;
    const float *src = c->buf + (size_t)(boundary - 1) * c->stride;
    const size_t gb = (size_t)f->nrecr * f->H * f->V * f->D;
    pcopy(f, f->S[0].gdp, src, gb * 4);
    pcopy(f, f->S[0].conv, src + gb, (size_t)f->nrecr * 3 * f->C * 4);
    f->S[0].pos = c->pos + boundary;
    if (f->mtp_done > f->S[0].pos)
        f->mtp_done = f->S[0].pos;
    f->win_rows = boundary;
    if (f->lgc_rows > boundary)
        f->lgc_rows = boundary;
    return f->S[0].pos;
}

int me_ckpt_state(const me_forward *f, const me_ckpt *c, int boundary, me_state *out) {
    if (!state_ok(f, out) || !c || boundary < 1 || boundary >= c->kept)
        return -1;
    const long pos = c->pos + boundary;
    const float *src = c->buf + (size_t)(boundary - 1) * c->stride;
    me_forward *ff = (me_forward *)f;
    pcopy(ff, out->buf, src, out->gdp_b);
    pcopy(ff, (char *)out->buf + out->gdp_b, src + out->gdp_b / 4, out->conv_b);
    memcpy(out->ids, f->S[0].ids, (size_t)pos * 4);
    out->pos = pos;
    return 0;
}

/* ------------------------------------------------------------------ knobs */

void me_forward_set_progress(me_forward *f, me_progress_cb cb, void *user) {
    if (f) {
        f->prog = cb;
        f->prog_user = user;
    }
}
void me_forward_set_progress_fine(me_forward *f, void (*cb)(void *, long, long), void *user) {
    if (f) {
        f->progf = cb;
        f->progf_user = user;
    }
}
unsigned me_forward_variant(const me_forward *f) { return f ? f->variant : 0; }
void me_forward_reconfigure(me_forward *f, unsigned variant, int profile) {
    if (f) {
        f->variant = variant;
        f->profile = profile;
    }
}
int me_forward_dense_q8(const me_forward *f) { return f ? f->dense_q8 : 0; }
int me_forward_head_q8(const me_forward *f) { return f ? f->head_q8 : 0; }
void me_forward_profile_print(const me_forward *f, FILE *o) {
    if (!f)
        return;
    const me_forward_diag *d = &f->dg;
    fprintf(o, "profile: embed %.2f  core %.2f  hc_attn %.2f  ffn %.2f  hc_ffn %.2f  head-in %.2f  lmhead %.2f  mtp %.2f s\n",
            d->stage_seconds[ME_ST_EMBED], d->stage_seconds[ME_ST_BLOCK_CORE], d->stage_seconds[ME_ST_HC_ATTN],
            d->stage_seconds[ME_ST_MOE], d->stage_seconds[ME_ST_HC_FFN], d->stage_seconds[ME_ST_HEAD],
            d->stage_seconds[ME_ST_LMHEAD], d->stage_seconds[ME_ST_PLE]);
    fprintf(o, "profile: dense walks %.2f  operand conversion %.2f  expert walks %.2f  recurrence %.2f  attention %.2f s\n",
            f->t_mm, f->t_conv, f->t_exp, f->t_rec, f->t_attn);
}

size_t me_forward_copy_bytes(const me_forward *f) {
    (void)f;
    return g_copy_bytes;
}

/* The knobs src/engine.c and the server set for the qwen4exp pass. They have no meaning
 * here; the getters answer what this pass does. */
#define NOKNOB(name)                                                                               \
    void me_forward_set_##name(me_forward *f, int on) {                                            \
        (void)f;                                                                                   \
        (void)on;                                                                                  \
    }                                                                                              \
    int me_forward_get_##name(const me_forward *f) {                                               \
        (void)f;                                                                                   \
        return 0;                                                                                  \
    }
NOKNOB(proj_i8)
NOKNOB(flat_i8)
NOKNOB(head_i4)
NOKNOB(moe_i4)
NOKNOB(moe_flat)
NOKNOB(decode_i4)
NOKNOB(multi_i4)
NOKNOB(prefetch)
NOKNOB(step_fuse)
NOKNOB(step_i8)
NOKNOB(chunk_dyn)
NOKNOB(attn_batch)
NOKNOB(rows_par)
NOKNOB(delta_simd)
NOKNOB(moe_dyn)
NOKNOB(decode_tier)
NOKNOB(head_copy)
NOKNOB(head_window)
NOKNOB(walk_threads)
NOKNOB(small_proj_batch)
NOKNOB(exp2_simd)
NOKNOB(moe_grouped)
NOKNOB(moe_tile)
NOKNOB(moe_co)
NOKNOB(head_batch)
NOKNOB(attn_fused)
NOKNOB(mtp_warm)
void me_forward_set_proj_chunk(me_forward *f, size_t bytes) {
    (void)f;
    (void)bytes;
}
size_t me_forward_get_proj_chunk(const me_forward *f) {
    (void)f;
    return 0;
}
void me_forward_set_dyn_kb(me_forward *f, long kb) {
    (void)f;
    (void)kb;
}
long me_forward_get_dyn_kb(const me_forward *f) {
    (void)f;
    return 0;
}
void me_forward_set_chunk(me_forward *f, int width) {
    if (f && width >= 1 && width <= ME_CHUNK_MAX)
        f->Tmax = width;
}
int me_forward_get_chunk(const me_forward *f) { return f ? f->Tmax : 0; }
int me_forward_chunk_max(void) { return ME_CHUNK_MAX; }
void me_forward_probe_set(me_forward *f, const int *layers, int n, float *buf) {
    (void)f;
    (void)layers;
    (void)n;
    (void)buf;
}

/* --- the draft head, as src/engine.c's speculation loop drives it */
int me_forward_has_mtp(const me_forward *f) { return f && f->has_mtp && f->n_seq == 1; }
int me_forward_hc_dim(const me_forward *f) { return f ? f->d : 0; }
long me_forward_row_hidden_hc(const me_forward *f, int row, float *dst) {
    if (!f || row < 0 || row >= f->win_rows || !dst)
        return -1;
    memcpy(dst, f->hfin + (size_t)row * f->d, (size_t)f->d * 4);
    return f->d;
}
/* the trunk's head input at position p: what the head pairs with the token at p+1 */
long me_forward_mtp_hidden(const me_forward *f, long p, float *dst) {
    if (!f || !f->has_mtp || !dst || p < -1 || p >= f->S[0].pos || f->S[0].pos - p > NC_RING)
        return -1;
    if (p < 0)
        memset(dst, 0, (size_t)f->d * 4);
    else
        memcpy(dst, f->hring + (size_t)(p % NC_RING) * f->d, (size_t)f->d * 4);
    return f->d;
}
int me_forward_get_mtp_back(const me_forward *f) {
    (void)f;
    return 1;
}
void me_forward_set_mtp_back(me_forward *f, int back) {
    (void)f;
    (void)back;
}
int me_forward_mtp_row(me_forward *f, int token, long pos, const float *h_in, float *h_out,
                       float *logits) {
    if (!f || !f->has_mtp || pos < 0 || pos >= f->n_ctx)
        return -1;
    mtp_catchup(f, pos < f->S[0].pos ? pos : f->S[0].pos);
    return mtp_rows(f, &token, &pos, h_in, 1, h_out, logits);
}
int me_forward_mtp_rows(me_forward *f, const int *toks, const float *h_in, int T, long pos0,
                        float *h_out, float *logits) {
    if (!f || !f->has_mtp || T < 1 || T > f->Tmax)
        return -1;
    long pos[ME_CHUNK_MAX];
    for (int t = 0; t < T; t++)
        pos[t] = pos0 + t;
    return mtp_rows(f, toks, pos, h_in, T, h_out, logits);
}
void me_forward_set_mtp_enabled(me_forward *f, int on) {
    if (f)
        f->mtp_on = on;
}
