/* The vision tower for NemoChonk: the mmproj's Pixtral encoder (clip.projector_type
 * pixtral, with the Mistral Small 3.1 patch merger), image bytes in, rows of the trunk's
 * width out. The reference is llama.cpp's tools/mtmd (models/pixtral.cpp, the
 * longest-edge preprocessor with OpenCV bicubic), reproduced step by step:
 *
 *   - decode: stb_image (PNG, JPEG, GIF, BMP), WebP through libwebp when present;
 *   - size: the longest edge brought within clip.vision.preproc_image_size (half-to-even
 *     rounding), each edge rounded up to a multiple of patch x merge (28), and the
 *     merged-token cap (2116 by default, llama.cpp's) applied;
 *   - resize: cv2.INTER_CUBIC (a = -0.75) on floats, then the CLIP mean and std;
 *   - 14x14 patches, raster order, embedded by the conv kernel as one matrix product;
 *   - pre-norm, 30 blocks: RMSNorm, q k v, a 2D rotary (rows on the first half of a head,
 *     columns on the second, the frequencies interleaved), full attention, out;
 *     RMSNorm, SwiGLU;
 *   - RMSNorm, the 2x2 unfold (channel, ky, kx), the merger, the GELU projector;
 *   - a row-break row after every merged row but the last (the learned v.token_embd.
 *     img_break), so an image is px * py + py - 1 rows; the engine appends the image's end
 *     mark after them.
 *
 * The matrices run on the trunk's kernels, from Q8_0 copies of the BF16 weights unless
 * ME_DENSE=bf16, as the trunk does. The trunk is NoPE, so an image's rows carry no
 * position: me_vision_grid reports them as one row of nx = rows, ny = 1. */
#define _GNU_SOURCE
#include "me.h"
#include "kern.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wimplicit-fallthrough"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#include "stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

typedef uint8_t *(*webp_decode_fn)(const uint8_t *, size_t, int *, int *);
typedef void (*webp_free_fn)(void *);

static int is_webp(const unsigned char *p, size_t n) {
    return n >= 12 && !memcmp(p, "RIFF", 4) && !memcmp(p + 8, "WEBP", 4);
}

static unsigned char *decode_webp(const unsigned char *p, size_t n, int *w, int *h, char *err,
                                  size_t errn) {
    static void *lib;
    static webp_decode_fn dec;
    static webp_free_fn fre;
    if (!lib) {
        const char *names[] = { "libwebp.so.7", "libwebp.so", NULL };
        for (int i = 0; names[i] && !lib; i++)
            lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (lib) {
            dec = (webp_decode_fn)dlsym(lib, "WebPDecodeRGB");
            fre = (webp_free_fn)dlsym(lib, "WebPFree");
        }
    }
    if (!lib || !dec) {
        snprintf(err, errn, "WebP image: libwebp is not installed on this host; send PNG or JPEG");
        return NULL;
    }
    uint8_t *rgb = dec(p, n, w, h);
    if (!rgb) {
        snprintf(err, errn, "WebP image could not be decoded");
        return NULL;
    }
    size_t bytes = (size_t)*w * (size_t)*h * 3;
    unsigned char *out = malloc(bytes);
    if (out)
        memcpy(out, rgb, bytes);
    if (fre)
        fre(rgb);
    else
        free(rgb);
    if (!out)
        snprintf(err, errn, "out of memory decoding the image");
    return out;
}

int me_vision_decode(const void *bytes, size_t n, unsigned char **rgb, int *w, int *h, char *err,
                     size_t errn) {
    const unsigned char *p = bytes;
    *rgb = NULL;
    if (!p || n < 8 || n > (size_t)INT32_MAX) {
        snprintf(err, errn, "image is empty or too large");
        return -1;
    }
    if (is_webp(p, n)) {
        *rgb = decode_webp(p, n, w, h, err, errn);
        return *rgb ? 0 : -1;
    }
    int nc = 0;
    stbi_uc *d = stbi_load_from_memory(p, (int)n, w, h, &nc, 3);
    if (!d) {
        snprintf(err, errn, "image could not be decoded (%s); PNG, JPEG, GIF, BMP and WebP are read",
                 stbi_failure_reason() ? stbi_failure_reason() : "unknown format");
        return -1;
    }
    *rgb = d; /* stbi_image_free is free() with the default allocator */
    return 0;
}

#include "nc.h"

#include <stdatomic.h>

#define V_TOKENS_DEFAULT 2116 /* llama.cpp's default cap: 46 x 46 x 4 patches, merged 2x2 */

typedef struct {
    me_type type;
    const void *w;
    size_t rb;
    long rows, K;
    void *own;
    size_t own_bytes;
} vmat;

typedef struct {
    vmat q, k, v, o, gate, up, down;
    const float *ln1, *ln2;
} vblock;

struct me_vision {
    me_model *m;
    int d, nh, dh, nff, nl, out_dim, patch, merge, longest, max_tokens;
    float eps, theta;
    float mean[3], std[3];
    float *patch_w; /* [d][592]: the conv kernel, rows padded to a multiple of 8 */
    const float *pre_ln, *in_norm, *img_break;
    vblock *B;
    vmat merger, mm1, mm2;
    int nth;
};

static void vmat_free(vmat *m) {
    if (m->own)
        me_free_huge(m->own, m->own_bytes);
}

static int vbind(me_model *m, vmat *o, const char *name, long K, long rows, int q8, char *err,
                 size_t errn) {
    const me_tensor *t = me_tensor_by_name(m, name);
    if (!t || (long)t->ne[0] != K || (long)t->ne[1] != rows ||
        (t->type != ME_BF16 && t->type != ME_F32 && t->type != ME_Q8_0)) {
        snprintf(err, errn, "mmproj: %s missing or not %ld x %ld", name, K, rows);
        return -1;
    }
    memset(o, 0, sizeof *o);
    o->type = t->type;
    o->w = me_tensor_data(m, t);
    o->K = K;
    o->rows = rows;
    o->rb = t->type == ME_BF16 ? (size_t)K * 2 : t->type == ME_F32 ? (size_t)K * 4 : (size_t)K / 32 * 34;
    if (q8 && t->type == ME_BF16 && K % 256 == 0) {
        /* the trunk's chunk format (src/kern_mx.c, Q8S): int8, a scale per 256 */
        const size_t drb = (size_t)K / 256 * 260;
        void *buf = me_alloc_huge(drb * (size_t)rows);
        if (!buf) {
            snprintf(err, errn, "mmproj: out of memory for the Q8S copies");
            return -1;
        }
        for (long r = 0; r < rows; r++)
            me_q8s_from_bf16((const uint16_t *)((const uint8_t *)o->w + (size_t)r * o->rb),
                             (uint8_t *)buf + (size_t)r * drb, K);
        o->type = (me_type)ME_Q8S;
        o->w = buf;
        o->rb = drb;
        o->own = buf;
        o->own_bytes = drb * (size_t)rows;
    }
    return 0;
}

static const float *vvec(me_model *m, const char *name, long n, char *err, size_t errn) {
    const me_tensor *t = me_tensor_by_name(m, name);
    if (!t || t->type != ME_F32 || (long)(t->ne[0] * (t->ndim > 1 ? t->ne[1] : 1)) != n) {
        snprintf(err, errn, "mmproj: %s missing or not %ld F32 values", name, n);
        return NULL;
    }
    return me_tensor_data(m, t);
}

me_vision *me_vision_open(me_model *m, int max_tokens, char *err, size_t errn) {
    const char *pt = NULL;
    if (me_model_get_str(m, "clip.projector_type", &pt) || !pt || strcmp(pt, "pixtral")) {
        snprintf(err, errn, "mmproj: projector %s is not pixtral", pt ? pt : "(none)");
        return NULL;
    }
    me_vision *v = calloc(1, sizeof *v);
    if (!v)
        return NULL;
    v->m = m;
    long long x;
    double fx;
#define GI(key, dst)                                                                                 \
    do {                                                                                             \
        if (me_model_get_int(m, key, &x)) {                                                          \
            snprintf(err, errn, "mmproj: missing %s", key);                                         \
            goto fail;                                                                               \
        }                                                                                            \
        dst = (int)x;                                                                                \
    } while (0)
    GI("clip.vision.embedding_length", v->d);
    GI("clip.vision.attention.head_count", v->nh);
    GI("clip.vision.feed_forward_length", v->nff);
    GI("clip.vision.block_count", v->nl);
    GI("clip.vision.patch_size", v->patch);
    GI("clip.vision.projection_dim", v->out_dim);
    v->merge = 2;
    if (!me_model_get_int(m, "clip.vision.spatial_merge_size", &x))
        v->merge = (int)x;
    v->longest = 0;
    if (!me_model_get_int(m, "clip.vision.preproc_image_size", &x))
        v->longest = (int)x;
#undef GI
    v->dh = v->d / v->nh;
    v->eps = me_model_get_float(m, "clip.vision.attention.layer_norm_epsilon", &fx) ? 1e-5f : (float)fx;
    v->theta = me_model_get_float(m, "clip.rope.freq_base", &fx) ? 10000.0f : (float)fx;
    {
        const double *a;
        size_t n;
        if (me_model_get_arr_real(m, "clip.vision.image_mean", &a, &n) || n != 3)
            goto bad;
        for (int i = 0; i < 3; i++)
            v->mean[i] = (float)a[i];
        if (me_model_get_arr_real(m, "clip.vision.image_std", &a, &n) || n != 3)
            goto bad;
        for (int i = 0; i < 3; i++)
            v->std[i] = (float)a[i];
    }
    if (v->dh != 128 || v->merge != 2 || v->longest <= 0) {
        snprintf(err, errn, "mmproj: a pixtral tower of this shape is not implemented");
        goto fail;
    }
    {
        /* llama.cpp: the token cap is the longest edge's square unless the default is lower */
        const int side = (v->longest + v->patch * v->merge - 1) / (v->patch * v->merge);
        int cap = side * side;
        int dflt = V_TOKENS_DEFAULT < cap ? V_TOKENS_DEFAULT : cap;
        v->max_tokens = max_tokens > 0 ? (max_tokens < cap ? max_tokens : cap) : dflt;
    }
    const char *ds = getenv("ME_DENSE");
    const int q8 = !(ds && !strcmp(ds, "bf16"));
    {
        const me_tensor *t = me_tensor_by_name(m, "v.patch_embd.weight");
        const int P = v->patch, kk = 3 * P * P;
        if (!t || t->type != ME_F32 || (long)t->ne[0] != P || (long)t->ne[1] != P || t->ne[2] != 3 ||
            (long)t->ne[3] != v->d) {
            snprintf(err, errn, "mmproj: v.patch_embd.weight is not F32 %d x %d x 3 x %d", P, P, v->d);
            goto fail;
        }
        const int kp = (kk + 7) / 8 * 8;
        v->patch_w = calloc((size_t)v->d * kp, sizeof(float));
        if (!v->patch_w)
            goto oom;
        const float *w = me_tensor_data(m, t);
        for (int o = 0; o < v->d; o++)
            memcpy(v->patch_w + (size_t)o * kp, w + (size_t)o * kk, sizeof(float) * kk);
    }
    if (!(v->pre_ln = vvec(m, "v.pre_ln.weight", v->d, err, errn)))
        goto fail;
    if (!(v->in_norm = vvec(m, "mm.input_norm.weight", v->d, err, errn)))
        goto fail;
    if (!(v->img_break = vvec(m, "v.token_embd.img_break", v->out_dim, err, errn)))
        goto fail;
    v->B = calloc((size_t)v->nl, sizeof *v->B);
    if (!v->B)
        goto oom;
    for (int l = 0; l < v->nl; l++) {
        char nm[96];
        vblock *b = &v->B[l];
#define VB(dst, suffix, K, R)                                                                        \
    snprintf(nm, sizeof nm, "v.blk.%d." suffix ".weight", l);                                        \
    if (vbind(m, &b->dst, nm, K, R, q8, err, errn))                                                  \
        goto fail
        VB(q, "attn_q", v->d, v->d);
        VB(k, "attn_k", v->d, v->d);
        VB(v, "attn_v", v->d, v->d);
        VB(o, "attn_out", v->d, v->d);
        VB(gate, "ffn_gate", v->d, v->nff);
        VB(up, "ffn_up", v->d, v->nff);
        VB(down, "ffn_down", v->nff, v->d);
#undef VB
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l);
        if (!(b->ln1 = vvec(m, nm, v->d, err, errn)))
            goto fail;
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l);
        if (!(b->ln2 = vvec(m, nm, v->d, err, errn)))
            goto fail;
    }
    if (vbind(m, &v->merger, "mm.patch_merger.weight", (long)v->d * 4, v->d, 0, err, errn) ||
        vbind(m, &v->mm1, "mm.1.weight", v->d, v->out_dim, q8, err, errn) ||
        vbind(m, &v->mm2, "mm.2.weight", v->out_dim, v->out_dim, q8, err, errn))
        goto fail;
    v->nth = me_pool_size() > 0 ? me_pool_size() : 1;
    return v;
bad:
    snprintf(err, errn, "mmproj: image mean/std missing");
    goto fail;
oom:
    snprintf(err, errn, "mmproj: out of memory");
fail:
    me_vision_close(v);
    return NULL;
}

void me_vision_close(me_vision *v) {
    if (!v)
        return;
    if (v->B)
        for (int l = 0; l < v->nl; l++) {
            vblock *b = &v->B[l];
            vmat_free(&b->q); vmat_free(&b->k); vmat_free(&b->v); vmat_free(&b->o);
            vmat_free(&b->gate); vmat_free(&b->up); vmat_free(&b->down);
        }
    vmat_free(&v->mm1);
    vmat_free(&v->mm2);
    free(v->B);
    free(v->patch_w);
    free(v);
}

int me_vision_dim(const me_vision *v) { return v ? v->out_dim : 0; }
int me_vision_max_tokens(const me_vision *v) { return v ? v->max_tokens : 0; }

/* --------------------------------------------------------------- preprocess */

/* mtmd_image_preprocessor_longest_edge::get_target_size, round-half-even variant */
static void target_size(const me_vision *v, int width, int height, int *ow, int *oh) {
    const int f = v->patch * v->merge;
    const int max_px = v->max_tokens * f * f;
    const double ratio = (double)(width > height ? width : height) / v->longest;
    if (ratio > 1.0) {
        width = (int)nearbyint(width / ratio);
        height = (int)nearbyint(height / ratio);
        if (width < 1) width = 1;
        if (height < 1) height = 1;
    }
    const int le = v->longest < (width > height ? width : height) ? v->longest : (width > height ? width : height);
    const float sw = (float)le / width, sh = (float)le / height;
    const float scale = sw < sh ? sw : sh;
    int w_bar = (int)ceilf(width * scale / (float)f) * f;
    int h_bar = (int)ceilf(height * scale / (float)f) * f;
    if ((long)h_bar * w_bar > max_px) {
        const float beta = sqrtf((float)height * width / max_px);
        h_bar = (int)floorf(height / beta / (float)f) * f;
        w_bar = (int)floorf(width / beta / (float)f) * f;
        if (h_bar < f) h_bar = f;
        if (w_bar < f) w_bar = f;
    }
    if ((long)w_bar * h_bar > max_px) { /* limit_long_edge */
        int *lg = w_bar > h_bar ? &w_bar : &h_bar;
        const int sh2 = w_bar > h_bar ? h_bar : w_bar;
        int nl = max_px / sh2 / f * f;
        *lg = nl > f ? nl : f;
    }
    *ow = w_bar;
    *oh = h_bar;
}

int me_vision_grid(const me_vision *v, int w, int h, int *nx, int *ny) {
    if (!v || w <= 0 || h <= 0)
        return -1;
    int W, H;
    target_size(v, w, h, &W, &H);
    const int f = v->patch * v->merge, px = W / f, py = H / f;
    *nx = px * py + py - 1;
    *ny = 1;
    return 0;
}

/* cv2.INTER_CUBIC on floats (mtmd_image_f32::resize_bicubic_opencv), then normalised */
typedef struct {
    int idx[4];
    float w[4];
} vfilt;

static void filters(int in, int out, vfilt *r) {
    const double scale = (double)in / out;
    const float a = -0.75f;
    for (int i = 0; i < out; i++) {
        const float pos = (float)((i + 0.5) * scale - 0.5);
        const int base = (int)floorf(pos);
        const float x = pos - base, y = 1.0f - x;
        for (int j = 0; j < 4; j++) {
            int k = base + j - 1;
            r[i].idx[j] = k < 0 ? 0 : k > in - 1 ? in - 1 : k;
        }
        r[i].w[0] = a * x * y * y;
        r[i].w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
        r[i].w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
        r[i].w[3] = 1 - r[i].w[0] - r[i].w[1] - r[i].w[2];
    }
}

static float *preprocess(const me_vision *v, const unsigned char *rgb, int w, int h, int W, int H) {
    float *img = malloc(sizeof(float) * 3 * (size_t)W * H); /* CHW, normalised */
    vfilt *cx = malloc(sizeof(vfilt) * W), *cy = malloc(sizeof(vfilt) * H);
    if (!img || !cx || !cy) {
        free(img); free(cx); free(cy);
        return NULL;
    }
    filters(w, W, cx);
    filters(h, H, cy);
    const int same = w == W && h == H;
    for (int yy = 0; yy < H; yy++)
        for (int xx = 0; xx < W; xx++) {
            float c3[3] = {0, 0, 0};
            if (same) {
                for (int c = 0; c < 3; c++)
                    c3[c] = rgb[((size_t)yy * w + xx) * 3 + c];
            } else {
                for (int j = 0; j < 4; j++)
                    for (int i = 0; i < 4; i++) {
                        const unsigned char *p = rgb + ((size_t)cy[yy].idx[j] * w + cx[xx].idx[i]) * 3;
                        const float wt = cx[xx].w[i] * cy[yy].w[j];
                        for (int c = 0; c < 3; c++)
                            c3[c] += p[c] * wt;
                    }
            }
            for (int c = 0; c < 3; c++)
                img[(size_t)c * W * H + (size_t)yy * W + xx] = (c3[c] / 255.0f - v->mean[c]) / v->std[c];
        }
    free(cx);
    free(cy);
    return img;
}

/* --------------------------------------------------------------- the walk */

typedef struct {
    const vmat *m;
    const float *x;
    long ldx;
    float *y;
    long ldy;
    int T;
    const int8_t *q;
    const float *qd, *xb;
    atomic_long next;
} vjob;

static void vmm_task(void *arg, int tid, int nth) {
    (void)tid;
    (void)nth;
    vjob *j = arg;
    const vmat *m = j->m;
    for (;;) {
        const long a = atomic_fetch_add(&j->next, 64);
        if (a >= m->rows)
            return;
        const long b = a + 64 < m->rows ? a + 64 : m->rows;
        for (int t0 = 0; t0 < j->T; t0 += 16) {
            const int tn = j->T - t0 < 16 ? j->T - t0 : 16;
            float *y = j->y + (size_t)t0 * j->ldy;
            if ((int)m->type == ME_Q8S)
                me_mm_q8s(m->w, m->rb, a, b, m->K, j->q + (size_t)t0 * m->K, j->qd + (size_t)t0 * (m->K / 256), tn, y, j->ldy);
            else if (m->type == ME_Q8_0)
                me_mm_q8_0(m->w, m->rb, a, b, m->K, j->q + (size_t)t0 * m->K, j->qd + (size_t)t0 * (m->K / 32), tn, y, j->ldy);
            else if (m->type == ME_BF16)
                me_mm_bf16(m->w, m->rb, a, b, m->K, j->xb + (size_t)t0 * m->K, m->K, tn, y, j->ldy);
            else
                me_mm_f32(m->w, m->rb, a, b, m->K, j->x + (size_t)t0 * j->ldx, j->ldx, tn, y, j->ldy);
        }
    }
}

typedef struct {
    const float *x;
    long ldx, K;
    int T;
    int8_t *q;
    float *qd, *xb;
    int type;
} vconv;

static void vconv_task(void *arg, int tid, int nth) {
    vconv *c = arg;
    for (int t = tid; t < c->T; t += nth) {
        if (c->type == ME_Q8S)
            me_q8s_row(c->x + (size_t)t * c->ldx, c->K, c->q + (size_t)t * c->K, c->qd + (size_t)t * (c->K / 256));
        else if (c->type == ME_Q8_0)
            me_q8a_row(c->x + (size_t)t * c->ldx, c->K, c->q + (size_t)t * c->K, c->qd + (size_t)t * (c->K / 32));
        else if (c->type == ME_BF16)
            me_bf16a_row(c->x + (size_t)t * c->ldx, c->K, c->xb + (size_t)t * c->K);
    }
}

typedef struct {
    int8_t *q;
    float *qd, *xb;
} vops;

/* y[t] = M x[t] for T rows */
static void vmm(me_vision *v, const vmat *m, const float *x, long ldx, int T, float *y, long ldy, vops *o) {
    vconv c = {x, ldx, m->K, T, o->q, o->qd, o->xb, (int)m->type};
    if (m->type != ME_F32)
        me_pool_run(vconv_task, &c, v->nth);
    vjob j = {m, x, ldx, y, ldy, T, o->q, o->qd, o->xb, 0};
    atomic_init(&j.next, 0);
    me_pool_run(vmm_task, &j, v->nth);
}

static void vrms(float *x, const float *w, long n, float eps) {
    double s = 0;
    for (long i = 0; i < n; i++)
        s += (double)x[i] * x[i];
    const float sc = 1.0f / sqrtf((float)(s / n) + eps);
    for (long i = 0; i < n; i++)
        x[i] = x[i] * sc * w[i];
}

typedef struct {
    me_vision *v;
    float *x;
    const float *w;
    long n, d;
    float *out;
} vnorm_job;

static void vnorm_task(void *arg, int tid, int nth) {
    vnorm_job *j = arg;
    for (long t = tid; t < j->n; t += nth) {
        float *o = j->out + (size_t)t * j->d;
        memcpy(o, j->x + (size_t)t * j->d, sizeof(float) * j->d);
        vrms(o, j->w, j->d, j->v->eps);
    }
}

/* the 2D rotary on q or k, in place: [N][d], heads of dh; pairs (2i, 2i+1) */
typedef struct {
    me_vision *v;
    float *x;
    int N, px;
    const float *cs; /* per position: dh/2 cos, then dh/2 sin */
} vrope_job;

static void vrope_task(void *arg, int tid, int nth) {
    vrope_job *j = arg;
    const int dh = j->v->dh, nh = j->v->nh, half = dh / 2;
    for (int n = tid; n < j->N; n += nth) {
        const float *cs = j->cs + (size_t)n * dh;
        float *row = j->x + (size_t)n * j->v->d;
        for (int h = 0; h < nh; h++) {
            float *q = row + h * dh;
            for (int i = 0; i < half; i++) {
                const float c = cs[i], s = cs[half + i];
                const float a = q[2 * i], b = q[2 * i + 1];
                q[2 * i] = a * c - b * s;
                q[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

/* attention per (head, block of queries): scores = Q K^T on the f32 walk, softmax, P V */
typedef struct {
    me_vision *v;
    const float *Q, *K, *Vt; /* Q, K: [nh][N][dh]; Vt: [nh][dh][N] */
    float *out;              /* [N][d] */
    int N;
    float *scr;              /* per thread: QB x N scores */
    atomic_int next;
} vattn_job;

#define V_QB 32

static void vattn_task(void *arg, int tid, int nth) {
    (void)nth;
    vattn_job *j = arg;
    me_vision *v = j->v;
    const int N = j->N, dh = v->dh, nb = (N + V_QB - 1) / V_QB;
    const float scale = 1.0f / sqrtf((float)dh);
    float *sc = j->scr + (size_t)tid * V_QB * ((N + 7) / 8 * 8);
    const long ldsc = (N + 7) / 8 * 8;
    float o[V_QB * 128];
    for (;;) {
        const int it = atomic_fetch_add(&j->next, 1);
        if (it >= nb * v->nh)
            return;
        const int h = it / nb, b0 = (it % nb) * V_QB, qn = N - b0 < V_QB ? N - b0 : V_QB;
        const float *Q = j->Q + ((size_t)h * N + b0) * dh;
        const float *K = j->K + (size_t)h * N * dh;
        const float *Vt = j->Vt + (size_t)h * dh * ldsc;
        me_mm_f32(K, (size_t)dh * 4, 0, N, dh, Q, dh, qn, sc, ldsc);
        for (int t = 0; t < qn; t++) {
            float *r = sc + (size_t)t * ldsc;
            float mx = -INFINITY;
            for (int n = 0; n < N; n++) {
                r[n] *= scale;
                if (r[n] > mx)
                    mx = r[n];
            }
            double s = 0;
            for (int n = 0; n < N; n++) {
                r[n] = expf(r[n] - mx);
                s += r[n];
            }
            const float is = (float)(1.0 / s);
            for (int n = 0; n < N; n++)
                r[n] *= is;
            for (int n = N; n < ldsc; n++)
                r[n] = 0;
        }
        me_mm_f32(Vt, (size_t)ldsc * 4, 0, dh, ldsc, sc, ldsc, qn, o, dh);
        for (int t = 0; t < qn; t++)
            memcpy(j->out + (size_t)(b0 + t) * v->d + h * dh, o + (size_t)t * dh, sizeof(float) * dh);
    }
}

static double vnow(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

long me_vision_encode(me_vision *v, const unsigned char *rgb, int w, int h, float *out,
                      long cap_rows, int *nx, int *ny, int (*progress)(void *, long, long),
                      void *progress_user, me_vision_stats *st) {
    if (!v || !rgb || !out)
        return -1;
    double t0 = vnow();
    int W, H;
    target_size(v, w, h, &W, &H);
    const int P = v->patch, gx = W / P, gy = H / P, N = gx * gy, d = v->d;
    const int f = P * v->merge, px = W / f, py = H / f;
    const long rows = (long)px * py + py - 1;
    if (rows > cap_rows)
        return -1;
    float *img = preprocess(v, rgb, w, h, W, H);
    if (!img)
        return -1;
    if (st) {
        st->width = W;
        st->height = H;
        st->patches = N;
        st->preprocess = vnow() - t0;
    }
    const int kk = 3 * P * P, kp = (kk + 7) / 8 * 8;
    const long Kmax = v->nff > 4L * d ? v->nff : 4L * d;
    const long ldN = (N + 7) / 8 * 8;
    float *pat = calloc((size_t)N * kp, sizeof(float));
    float *x = malloc(sizeof(float) * (size_t)N * d), *xn = malloc(sizeof(float) * (size_t)N * d);
    float *q = malloc(sizeof(float) * (size_t)N * d), *k = malloc(sizeof(float) * (size_t)N * d);
    float *vv = malloc(sizeof(float) * (size_t)N * d), *att = malloc(sizeof(float) * (size_t)N * d);
    float *g = malloc(sizeof(float) * (size_t)N * v->nff), *u = malloc(sizeof(float) * (size_t)N * v->nff);
    float *Qh = malloc(sizeof(float) * (size_t)N * d), *Kh = malloc(sizeof(float) * (size_t)N * d);
    float *Vt = malloc(sizeof(float) * (size_t)ldN * d);
    float *cs = malloc(sizeof(float) * (size_t)N * v->dh);
    float *scr = malloc(sizeof(float) * (size_t)v->nth * V_QB * ldN);
    vops ops = {malloc((size_t)N * Kmax), malloc(sizeof(float) * (size_t)N * Kmax / 32),
                malloc(sizeof(float) * (size_t)N * Kmax)};
    long ret = -1;
    if (!pat || !x || !xn || !q || !k || !vv || !att || !g || !u || !Qh || !Kh || !Vt || !cs || !scr ||
        !ops.q || !ops.qd || !ops.xb)
        goto done;
    /* patches, raster order, (c, ky, kx) inside a patch: the conv kernel's layout */
    for (int yy = 0; yy < gy; yy++)
        for (int xx = 0; xx < gx; xx++) {
            float *pr = pat + ((size_t)yy * gx + xx) * kp;
            for (int c = 0; c < 3; c++)
                for (int ky = 0; ky < P; ky++)
                    for (int kx = 0; kx < P; kx++)
                        pr[(c * P + ky) * P + kx] = img[(size_t)c * W * H + (size_t)(yy * P + ky) * W + xx * P + kx];
        }
    {
        vmat pw = {ME_F32, v->patch_w, (size_t)kp * 4, d, kp, NULL, 0};
        vmm(v, &pw, pat, kp, N, x, d, &ops);
    }
    for (int n = 0; n < N; n++)
        vrms(x + (size_t)n * d, v->pre_ln, d, v->eps);
    if (st)
        st->patch = vnow() - t0 - st->preprocess;
    /* rotary tables: dims [0, 64) rotate with the row, [64, 128) with the column, the
     * column's frequencies shifted by theta^(-2/dh) (ggml's interleave_freq) */
    {
        const int dh = v->dh, half = dh / 2, nq = half / 2; /* 32 pairs per half */
        const float fs = powf(v->theta, -2.0f / dh);
        for (int n = 0; n < N; n++) {
            const int ph = n / gx, pw2 = n % gx;
            float *c = cs + (size_t)n * dh;
            for (int i = 0; i < nq; i++) {
                const float fr = powf(v->theta, -2.0f * i / half);
                const float a1 = ph * fr, a2 = pw2 * fr * fs;
                c[i] = cosf(a1);
                c[half + i] = sinf(a1);
                c[nq + i] = cosf(a2);
                c[half + nq + i] = sinf(a2);
            }
        }
    }
    double tb = vnow(), tatt = 0;
    for (int l = 0; l < v->nl; l++) {
        const vblock *B = &v->B[l];
        vnorm_job nj = {v, x, B->ln1, N, d, xn};
        me_pool_run(vnorm_task, &nj, v->nth);
        vmm(v, &B->q, xn, d, N, q, d, &ops);
        vmm(v, &B->k, xn, d, N, k, d, &ops);
        vmm(v, &B->v, xn, d, N, vv, d, &ops);
        vrope_job rq = {v, q, N, gx, cs}, rk = {v, k, N, gx, cs};
        me_pool_run(vrope_task, &rq, v->nth);
        me_pool_run(vrope_task, &rk, v->nth);
        const double ta = vnow();
        /* per-head layouts for the two walks; V transposed, rows padded to ldN with zeros */
        const int dh = v->dh;
        for (int hh = 0; hh < v->nh; hh++) {
            for (int n = 0; n < N; n++) {
                memcpy(Qh + ((size_t)hh * N + n) * dh, q + (size_t)n * d + hh * dh, sizeof(float) * dh);
                memcpy(Kh + ((size_t)hh * N + n) * dh, k + (size_t)n * d + hh * dh, sizeof(float) * dh);
                for (int e = 0; e < dh; e++)
                    Vt[((size_t)hh * dh + e) * ldN + n] = vv[(size_t)n * d + hh * dh + e];
            }
            for (int e = 0; e < dh; e++)
                for (long n = N; n < ldN; n++)
                    Vt[((size_t)hh * dh + e) * ldN + n] = 0;
        }
        vattn_job aj = {v, Qh, Kh, Vt, att, N, scr, 0};
        atomic_init(&aj.next, 0);
        me_pool_run(vattn_task, &aj, v->nth);
        tatt += vnow() - ta;
        vmm(v, &B->o, att, d, N, xn, d, &ops);
        for (long i = 0; i < (long)N * d; i++)
            x[i] += xn[i];
        vnorm_job nj2 = {v, x, B->ln2, N, d, xn};
        me_pool_run(vnorm_task, &nj2, v->nth);
        vmm(v, &B->gate, xn, d, N, g, v->nff, &ops);
        vmm(v, &B->up, xn, d, N, u, v->nff, &ops);
        for (long i = 0; i < (long)N * v->nff; i++) {
            const float a = g[i];
            g[i] = a / (1.0f + expf(-a)) * u[i];
        }
        vmm(v, &B->down, g, v->nff, N, xn, d, &ops);
        for (long i = 0; i < (long)N * d; i++)
            x[i] += xn[i];
        if (progress && progress(progress_user, l + 1, v->nl))
            goto done;
    }
    if (st) {
        st->blocks = vnow() - tb;
        st->attention = tatt;
    }
    {
        const double tm = vnow();
        for (int n = 0; n < N; n++)
            vrms(x + (size_t)n * d, v->in_norm, d, v->eps);
        /* the 2x2 unfold: merged (Y, X) gathers channel c of patch (2Y+ky, 2X+kx) at c*4+ky*2+kx */
        const int M = px * py;
        float *mg = g; /* M x 4d */
        for (int Y = 0; Y < py; Y++)
            for (int X = 0; X < px; X++) {
                float *r = mg + ((size_t)Y * px + X) * 4 * d;
                for (int ky = 0; ky < 2; ky++)
                    for (int kx = 0; kx < 2; kx++) {
                        const float *s = x + ((size_t)(2 * Y + ky) * gx + 2 * X + kx) * d;
                        for (int c = 0; c < d; c++)
                            r[c * 4 + ky * 2 + kx] = s[c];
                    }
            }
        float *m1 = u, *m2 = q; /* M x d, then M x out */
        vmm(v, &v->merger, mg, 4L * d, M, m1, d, &ops);
        float *p1 = malloc(sizeof(float) * (size_t)M * v->out_dim);
        float *p2 = malloc(sizeof(float) * (size_t)M * v->out_dim);
        if (!p1 || !p2) {
            free(p1); free(p2);
            goto done;
        }
        vmm(v, &v->mm1, m1, d, M, p1, v->out_dim, &ops);
        for (long i = 0; i < (long)M * v->out_dim; i++) {
            const float a = p1[i];
            p1[i] = 0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)));
        }
        vmm(v, &v->mm2, p1, v->out_dim, M, p2, v->out_dim, &ops);
        (void)m2;
        /* rows, a break after each but the last */
        long o = 0;
        for (int Y = 0; Y < py; Y++) {
            memcpy(out + (size_t)o * v->out_dim, p2 + (size_t)Y * px * v->out_dim,
                   sizeof(float) * (size_t)px * v->out_dim);
            o += px;
            if (Y + 1 < py) {
                memcpy(out + (size_t)o * v->out_dim, v->img_break, sizeof(float) * v->out_dim);
                o++;
            }
        }
        free(p1);
        free(p2);
        if (st)
            st->merge = vnow() - tm;
        *nx = (int)rows;
        *ny = 1;
        ret = rows;
    }
done:
    free(img); free(pat); free(x); free(xn); free(q); free(k); free(vv); free(att); free(g); free(u);
    free(Qh); free(Kh); free(Vt); free(cs); free(scr); free(ops.q); free(ops.qd); free(ops.xb);
    return ret;
}
