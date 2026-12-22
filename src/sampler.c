/* Choosing the next token from a vector of 248,320 logits.

   Nothing about this file is bandwidth-bound, and that is exactly why it is
   kept separate: the decode step is 5568 MiB of weight reads, and a sampler
   that sorted the vocabulary would add a tenth of a step of pure CPU to every
   token. So the ordering work is bounded by k, not by n.

   The shape that falls out of that is one pass with a bounded min-heap of the
   current best k, then the nucleus inside those k. top-k is the cheaper filter
   to compute (Qwen's checkpoints ship top_k 20 in general.sampling.*; this one
   ships none, temp 1.0, top_p 1.0 and min_p 0.005), so it runs first and reduces
   the vocabulary to a list that can be sorted by hand. That heap ranks logits
   rather than probabilities, which is exact because exp is monotone and is what
   keeps the vocabulary's exponentials out of the pass entirely (see me_sample).
   min-p - drop candidates below a fraction of the best candidate's probability -
   runs between them, so
   the three filters apply in the order top-k, min-p, nucleus. Renormalising
   after the nucleus cut rather than before is what makes top_p mean "the
   smallest set whose total probability is p" instead of "the smallest set of
   the renormalised distribution", which is a different, sharper cut.

   A temperature of 0 is greedy and deterministic. That is not a convenience:
   it is the only way to run the same prompt twice and compare the two answers,
   which is how the forward pass gets checked at all.

   The generator is splitmix64 - 4 instructions, 64 bits of state, passes
   BigCrush at the level of scrutiny a token sampler needs. It is seeded from
   the request so a client that sends the same seed gets the same text.
*/
#include "me.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

void me_sampler_opts_from_model(me_model *m, me_sampler_opts *o) {
    long long k;
    double d;
    /* A key the file does not carry is a filter its authors did not ask for: off.
     * (qe2's top_k 20 and top_p 0.95 were Qwen's own values; Mistral's card asks for
     * temp 1.0, top_p 1.0, min_p 0.005 and no top-k, which is what this file says.) */
    o->top_k = 0;
    o->top_p = 1.0f;
    o->temp = 1.0f;
    o->min_p = 0.0f;
    o->seed = 0;
    if (!m)
        return;
    if (me_model_get_int(m, "general.sampling.top_k", &k) == 0)
        o->top_k = (int)k;
    if (me_model_get_float(m, "general.sampling.top_p", &d) == 0)
        o->top_p = (float)d;
    if (me_model_get_float(m, "general.sampling.min_p", &d) == 0)
        o->min_p = (float)d;
    if (me_model_get_float(m, "general.sampling.temp", &d) == 0)
        o->temp = (float)d;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* Uniform in [0,1): the top 53 bits of a 64-bit draw. */
static double unit(uint64_t *s) {
    return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    float v;
    int id;
} cand;




/* The two full-vocabulary scans, which at 248,320 entries are the whole cost of
 * a draw and are both pure data-parallel compares. They are written once as
 * vectors and once as the loop they replace, and the loop is the contract: a
 * vocabulary is a float array, so a scan that skipped an entry would change
 * which token comes back rather than how fast it comes back.
 *
 * The floor at -1e30 is part of that contract. It is what reports an
 * all-non-finite vocabulary as no answer at all, and a NaN must be neither the
 * maximum nor able to become one. */
#if defined(__x86_64__)

/* max_ps returns its second operand when either side is NaN, so with the running
 * maximum second a NaN lane is passed over - which is what `v[i] > m` does. */
static float vocab_max(const float *v, long n) {
    __m256 acc = _mm256_set1_ps(-1e30f);
    long i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_max_ps(_mm256_loadu_ps(v + i), acc);
    float t[8];
    _mm256_storeu_ps(t, acc);
    float m = -1e30f;
    for (int j = 0; j < 8; j++)
        if (t[j] > m)
            m = t[j];
    for (; i < n; i++)
        if (v[i] > m)
            m = v[i];
    return m;
}

/* Where the maximum first appears. Greedy has to answer with the earliest of
 * several equal maxima, because that is what a scan that only ever strict-greater
 * compares answers with. */
static long vocab_first(const float *v, long n, float mx) {
    __m256 w = _mm256_set1_ps(mx);
    long i = 0;
    for (; i + 8 <= n; i += 8) {
        unsigned m = (unsigned)_mm256_movemask_ps(
            _mm256_cmp_ps(_mm256_loadu_ps(v + i), w, _CMP_EQ_OQ));
        if (m)
            return i + __builtin_ctz(m);
    }
    for (; i < n; i++)
        if (v[i] == mx)
            return i;
    return -1;
}

#else

static float vocab_max(const float *v, long n) {
    float m = -1e30f;
    for (long i = 0; i < n; i++)
        if (v[i] > m)
            m = v[i];
    return m;
}

static long vocab_first(const float *v, long n, float mx) {
    for (long i = 0; i < n; i++)
        if (v[i] == mx)
            return i;
    return -1;
}

#endif

/* The scratch the candidate list and the probabilities live in. Generation is
 * serialised by the engine (one decode at a time, because it is bandwidth-bound
 * and the MoE scratch is shared), so there is one of these in the process, it
 * grows once to the vocabulary size, and it is never returned. */
static cand *g_cand;
static long g_cand_cap;

/* The distribution a sampled token is drawn from, as (id, probability) pairs summing to 1:
 * temperature, then top-k, min-p and the nucleus, in that order (the order the plain
 * sampler always applied them). Linear in the vocabulary: min-p is a floor relative to the
 * best token, so it is a logit threshold known before anything is sorted, and nothing is
 * sorted at all unless top-k has to cut or the nucleus has to rank. Greedy (temp <= 0) is
 * the argmax with probability 1. Returns the number of pairs, or -1. */
static int cmp_cand_desc(const void *a, const void *b) {
    const cand *x = a, *y = b;
    return x->v < y->v ? 1 : x->v > y->v ? -1 : x->id - y->id;
}

/* the k largest of c[0..n) by v moved to the front (unordered): three-way quickselect */
static void cand_select(cand *c, long n, long k) {
    long lo = 0, hi = n;
    uint64_t rs = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
    while (hi - lo > 1) {
        rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
        const float pv = c[lo + (long)(rs % (uint64_t)(hi - lo))].v;
        long gt = lo, i = lo, lt = hi - 1;
        while (i <= lt) {
            if (c[i].v > pv) { cand t = c[gt]; c[gt] = c[i]; c[i] = t; gt++; i++; }
            else if (c[i].v < pv) { cand t = c[lt]; c[lt] = c[i]; c[i] = t; lt--; }
            else i++;
        }
        if (k <= gt) hi = gt;          /* the cut is inside the greater part */
        else if (k <= i) return;       /* the cut falls among the equal ones */
        else lo = i;
    }
}

long me_sample_dist(const float *logits, long n, const me_sampler_opts *o, int *ids, float *p) {
    if (!logits || n <= 0 || !ids || !p)
        return -1;
    me_sampler_opts d;
    if (o)
        d = *o;
    else {
        d.temp = 1.0f; d.top_k = 0; d.top_p = 1.0f; d.min_p = 0.0f; d.seed = 0;
    }
    const float mx = vocab_max(logits, n);
    if (!(mx > -1e30f))
        return -1;
    if (d.temp <= 0.0f) {
        ids[0] = (int)vocab_first(logits, n, mx);
        p[0] = 1.0f;
        return 1;
    }
    if (g_cand_cap < n) {
        free(g_cand);
        g_cand = (cand *)malloc((size_t)n * sizeof *g_cand);
        g_cand_cap = g_cand ? n : 0;
        if (!g_cand)
            return -1;
    }
    const float inv_t = 1.0f / d.temp;
    /* min-p as a logit floor: p_i / p_max = exp((l_i - mx) / T) >= min_p */
    const float floor_l = d.min_p > 0.0f ? mx + d.temp * logf(d.min_p) : -1e30f;
    long nc = 0;
    long at = 0;
#if defined(__x86_64__)
    const __m256 fl = _mm256_set1_ps(floor_l);
    for (; at + 8 <= n; at += 8) {
        unsigned m = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + at), fl, _CMP_GE_OQ));
        while (m) {
            const long j = at + __builtin_ctz(m);
            m &= m - 1;
            g_cand[nc++] = (cand){logits[j], (int)j};
        }
    }
#endif
    for (; at < n; at++)
        if (logits[at] >= floor_l && logits[at] > -1e30f)
            g_cand[nc++] = (cand){logits[at], (int)at};
    if (!nc)
        return -1;
    /* top-k ranks logits, which is the same ranking as probabilities; the argmax is in it */
    if (d.top_k > 0 && nc > d.top_k) {
        cand_select(g_cand, nc, d.top_k);
        nc = d.top_k;
    }
    for (long i = 0; i < nc; i++)
        g_cand[i].v = expf((g_cand[i].v - mx) * inv_t);
    long keep = nc;
    if (d.top_p < 1.0f && nc > 1) {
        qsort(g_cand, (size_t)nc, sizeof *g_cand, cmp_cand_desc);
        float total = 0.0f, sum = 0.0f;
        for (long i = 0; i < nc; i++)
            total += g_cand[i].v;
        for (long i = 0; i < nc; i++) {
            sum += g_cand[i].v;
            if (sum >= d.top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    double sum = 0;
    for (long i = 0; i < keep; i++)
        sum += g_cand[i].v;
    if (!(sum > 0))
        return -1;
    const float inv = (float)(1.0 / sum);
    for (long i = 0; i < keep; i++) {
        ids[i] = g_cand[i].id;
        p[i] = g_cand[i].v * inv;
    }
    return keep;
}

static int *g_ids;
static float *g_p;
static long g_dcap;

int me_sample(const float *logits, long n, const me_sampler_opts *o, uint64_t *rng) {
    if (!logits || n <= 0)
        return -1;
    if (g_dcap < n) {
        free(g_ids);
        free(g_p);
        g_ids = malloc((size_t)n * sizeof *g_ids);
        g_p = malloc((size_t)n * sizeof *g_p);
        g_dcap = g_ids && g_p ? n : 0;
        if (!g_dcap)
            return -1;
    }
    const long k = me_sample_dist(logits, n, o, g_ids, g_p);
    if (k < 1)
        return -1;
    if (k == 1)
        return g_ids[0];
    uint64_t state = rng ? *rng : (uint64_t)(o ? o->seed : 0);
    if (!state)
        state = 0x243f6a8885a308d3ull;
    const double u = unit(&state);
    if (rng)
        *rng = state;
    double acc = 0;
    for (long i = 0; i < k; i++) {
        acc += g_p[i];
        if (acc > u)
            return g_ids[i];
    }
    return g_ids[k - 1];
}
