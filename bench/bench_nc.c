/* The nemochonk pass against the checkpoint: teacher-forced loss, greedy text, speed.
 *
 *   me-bench-nc MODEL IDS [--score] [--half] [--gen N] [--chunk W] [--ctx N] [--dump F]
 *
 * IDS is a file of whitespace-separated token ids (llama-tokenize --ids output works, its
 * brackets and commas are skipped). --score prints one line per scored position
 * ("pos want nll top1 nll_top1"), and the mean; --half scores only the second half of the
 * ids, which is what llama-perplexity scores of a chunk. --gen N decodes N greedy tokens
 * after the ids and reports the step rate. --dump F writes the per-position log-softmax of
 * the wanted token and the top-1 as binary, for tools/cmp_nll.py.
 */
#include "me.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void me_forward_profile_print(const me_forward *f, FILE *o);

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int *read_ids(const char *path, long *n) {
    FILE *fp = fopen(path, "r");
    if (!fp)
        return NULL;
    long cap = 1 << 16, k = 0;
    int *ids = malloc(cap * sizeof *ids);
    int c;
    long v = 0;
    int in = 0;
    while ((c = fgetc(fp)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            in = 1;
        } else if (in) {
            if (k == cap)
                ids = realloc(ids, (cap *= 2) * sizeof *ids);
            ids[k++] = (int)v;
            v = 0;
            in = 0;
        }
    }
    if (in)
        ids[k++] = (int)v;
    fclose(fp);
    *n = k;
    return ids;
}

/* log-softmax of row at index `want`, and the argmax */
static double lsm(const float *lg, long V, int want, int *top, double *nll_top) {
    float mx = -INFINITY;
    int am = 0;
    for (long i = 0; i < V; i++)
        if (lg[i] > mx) {
            mx = lg[i];
            am = (int)i;
        }
    double s = 0;
    for (long i = 0; i < V; i++)
        s += exp((double)lg[i] - mx);
    const double lse = mx + log(s);
    *top = am;
    *nll_top = lse - lg[am];
    return lse - lg[want];
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL IDS [--score] [--half] [--gen N] [--chunk W] [--ctx N] [--dump F] [--quiet]\n", argv[0]);
        return 2;
    }
    const char *model = argv[1], *idp = argv[2], *dump = NULL;
    int score = 0, half = 0, gen = 0, chunk = 64, quiet = 0, spec = 0, prof = 0;
    const char *speclist = NULL;
    double pmin = 0;
    const char *mtp = NULL;
    long ctx = 0, from_arg = -1;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--score")) score = 1;
        else if (!strcmp(argv[i], "--half")) half = 1;
        else if (!strcmp(argv[i], "--quiet")) quiet = 1;
        else if (!strcmp(argv[i], "--profile")) prof = 1;
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spec") && i + 1 < argc) speclist = argv[++i];
        else if (!strcmp(argv[i], "--pmin") && i + 1 < argc) pmin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) mtp = argv[++i];
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atol(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--from") && i + 1 < argc) from_arg = atol(argv[++i]);
    }
    long n;
    int *ids = read_ids(idp, &n);
    if (!ids || n < 2) {
        fprintf(stderr, "no ids in %s\n", idp);
        return 1;
    }
    me_pool_init(me_pool_recommended(), NULL, 0);
    me_model *m = me_open(model, ME_STAGE_RAM | ME_STAGE_STRICT);
    if (!m) {
        fprintf(stderr, "cannot open %s\n", model);
        return 1;
    }
    me_model *mm = mtp ? me_open(mtp, ME_STAGE_RAM | ME_STAGE_STRICT) : NULL;
    if (mtp && !mm) {
        fprintf(stderr, "cannot open %s\n", mtp);
        return 1;
    }
    me_forward_opts fo = {.n_ctx = (int)(ctx ? ctx : (n + gen + 64 < 8192 ? 8192 : n + gen + 64)), .n_seq = 1,
                          .mtp_model = mm};
    char err[512] = {0};
    double t0 = now();
    me_forward *f = me_forward_open(m, &fo, err, sizeof err);
    if (!f) {
        fprintf(stderr, "forward: %s\n", err);
        return 1;
    }
    fprintf(stderr, "forward open %.1f s; threads %d; vocab %ld\n", now() - t0, me_pool_size(), me_forward_vocab(f));
    const long V = me_forward_vocab(f);
    if (chunk < 1 || chunk > me_forward_chunk_max())
        chunk = 64;
    me_forward_set_chunk(f, chunk);
    if (prof)
        me_forward_reconfigure(f, 0, 1);
    float *lg = malloc((size_t)chunk * V * sizeof *lg);
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (df) {
        int32_t hdr[2] = {(int32_t)(n - 1 - (from_arg >= 0 ? from_arg : half ? n / 2 : 0)), (int32_t)V};
        fwrite(hdr, 4, 2, df);
    }
    uint16_t *row16 = malloc(V * 2);
    double sum = 0;
    long cnt = 0, hits = 0;
    const long first = from_arg >= 0 ? from_arg : half ? n / 2 : 0; /* first position whose prediction is scored */
    t0 = now();
    for (long done = 0; done < n;) {
        const int T = (int)(n - done < chunk ? n - done : chunk);
        int rc = me_forward_prefill(f, ids + done, T, NULL);
        if (rc) {
            fprintf(stderr, "prefill rc %d at %ld\n", rc, done);
            return 1;
        }
        if (score && done + T > first) {
            if (me_forward_window_logits(f, T, lg)) {
                fprintf(stderr, "window logits failed\n");
                return 1;
            }
            for (int r = 0; r < T; r++) {
                const long p = done + r; /* the row predicts ids[p+1] */
                if (p + 1 >= n || p < first)
                    continue;
                int top;
                double nt;
                const double nll = lsm(lg + (size_t)r * V, V, ids[p + 1], &top, &nt);
                sum += nll;
                cnt++;
                hits += top == ids[p + 1];
                if (!quiet)
                    printf("%ld %d %.4f %d %.4f\n", p, ids[p + 1], nll, top, nt);
                if (df) {
                    const float *L = lg + (size_t)r * V;
                    float mx = -INFINITY;
                    for (long k = 0; k < V; k++)
                        if (L[k] > mx) mx = L[k];
                    double ss = 0;
                    for (long k = 0; k < V; k++)
                        ss += exp((double)L[k] - mx);
                    const float lse = (float)(mx + log(ss)), fn = (float)nll, ft = (float)nt;
                    const int w = ids[p + 1];
                    fwrite(&w, 4, 1, df); fwrite(&fn, 4, 1, df); fwrite(&top, 4, 1, df); fwrite(&ft, 4, 1, df);
                    for (long k = 0; k < V; k++) {
                        _Float16 h = (_Float16)(L[k] - lse);
                        memcpy(&row16[k], &h, 2);
                    }
                    fwrite(row16, 2, V, df);
                }
            }
        }
        done += T;
    }
    const double tp = now() - t0;
    fprintf(stderr, "ingested %ld tokens in %.2f s: %.1f tok/s (chunk %d)\n", n, tp, n / tp, chunk);
    if (prof)
        me_forward_profile_print(f, stderr);
    if (score && cnt)
        printf("# scored %ld positions: mean nll %.5f  ppl %.4f  top1 %.1f%%\n", cnt, sum / cnt,
               exp(sum / cnt), 100.0 * hits / cnt);
    if (df)
        fclose(df);
    if (gen > 0) {
        /* greedy from the last row */
        int tok;
        double nt;
        if (me_forward_window_logits(f, 1, lg) && 0) return 1;
        {
            float *last = malloc(V * sizeof *last);
            /* recompute the last row's logits from the chunk the loop left */
            me_forward_row_logits(f, (int)((n - 1) % chunk), last);
            lsm(last, V, 0, &tok, &nt);
            free(last);
        }
        printf("# gen:");
        double ts = now();
        for (int i = 0; i < gen; i++) {
            printf(" %d", tok);
            fflush(stdout);
            if (me_forward_step(f, tok, lg)) {
                fprintf(stderr, "step failed\n");
                return 1;
            }
            lsm(lg, V, 0, &tok, &nt);
        }
        const double tg = now() - ts;
        printf("\n");
        fprintf(stderr, "decoded %d tokens in %.2f s: %.2f tok/s (%.1f ms/token)\n", gen, tg, gen / tg, 1e3 * tg / gen);
        me_forward_diag dg;
        me_forward_diag_of(f, &dg);
        fprintf(stderr, "nonfinite %ld\n", dg.nonfinite);
    }
    for (const char *sl = speclist; sl && *sl; sl = strchr(sl, ',') ? strchr(sl, ',') + 1 : NULL) {
    spec = atoi(sl);
    if (spec > 0 && gen > 0 && me_forward_has_mtp(f)) {
        /* the same greedy continuation again, speculatively: reset, re-ingest, draft K with the
         * head, verify K+1 rows in one window, keep the agreeing prefix */
        me_forward_reset(f);
        me_forward_set_chunk(f, chunk);
        int *outv = malloc(sizeof(int) * (gen + spec + 8));
        float *hin = malloc(me_forward_hc_dim(f) * 4 * 2), *hout = hin + me_forward_hc_dim(f);
        float *ml = malloc(V * sizeof(float));
        me_ckpt *ck = me_ckpt_new(f, spec + 1);
        int tok;
        double nt;
        if (me_forward_prefill(f, ids, n, lg)) return 1;
        lsm(lg, V, 0, &tok, &nt);
        int got = 0;
        long windows = 0, drafted = 0, accepted = 0;
        double ts = now(), tdraft = 0;
        while (got < gen) {
            outv[got++] = tok;
            /* draft: the head walks from the token just chosen */
            const long frontier = me_forward_pos(f); /* tok goes at this position */
            int dr[64], nd = 0;
            double td = now();
            if (me_forward_mtp_hidden(f, frontier - 1, hin) >= 0) {
                int t2 = tok;
                for (int i = 0; i < spec; i++) {
                    if (me_forward_mtp_row(f, t2, frontier + i, hin, hout, ml)) break;
                    int b;
                    double x;
                    lsm(ml, V, 0, &b, &x);
                    /* x is the nll of the argmax: exp(-x) its probability */
                    if (i > 0 && exp(-x) < pmin) break;
                    dr[nd++] = b;
                    float *sw = hin; hin = hout; hout = sw;
                    t2 = b;
                }
            }
            tdraft += now() - td;
            int win[65];
            win[0] = tok;
            for (int i = 0; i < nd; i++) win[i + 1] = dr[i];
            if (me_forward_step_window(f, win, nd + 1, ck)) { fprintf(stderr, "window failed\n"); return 1; }
            windows++;
            drafted += nd;
            int used = 1, next = -1;
            for (int r = 0; r <= nd; r++) {
                me_forward_row_logits(f, r, ml);
                int b;
                double x;
                lsm(ml, V, 0, &b, &x);
                if (r < nd && b == dr[r] && got < gen) {
                    outv[got++] = b;
                    used++;
                    accepted++;
                    continue;
                }
                next = b;
                break;
            }
            if (used < nd + 1)
                me_forward_rewind(f, ck, used);
            tok = next;
        }
        const double tsp = now() - ts;
        int same = 1;
        /* compare against the plain run's printed continuation: recompute it is costly, so
         * the plain loop above stored nothing; print both for the log instead */
        printf("# spec:");
        for (int i = 0; i < gen; i++) printf(" %d", outv[i]);
        printf("\n");
        (void)same;
        fprintf(stderr, "speculative k=%d pmin=%.2f: %d tokens in %.2f s: %.2f tok/s; %ld windows, %.2f tokens/window, accepted %ld of %ld drafted (%.0f%%), drafting %.2f s\n",
                spec, pmin, gen, tsp, gen / tsp, windows, (double)gen / windows, accepted, drafted,
                drafted ? 100.0 * accepted / drafted : 0, tdraft);
        me_ckpt_free(ck);
    }
    }
    me_forward_close(f);
    me_close(m);
    return 0;
}
