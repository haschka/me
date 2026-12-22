// The reference engine's answer for a token sequence, every position at once:
//   llama_dump MODEL IDS OUT [threads]
// OUT: int32 n, int32 vocab, then per position: int32 next id, float nll(next),
// int32 top1, float nll(top1), and the full log-softmax as f16.
// Built against ~/llama.cpp (tools/ref/Makefile). Never runs beside me: one 54 GiB
// checkpoint at a time.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static std::vector<int> read_ids(const char *p) {
    std::vector<int> v;
    FILE *f = fopen(p, "r");
    if (!f) return v;
    long x = 0; int in = 0, c;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); in = 1; }
        else if (in) { v.push_back((int)x); x = 0; in = 0; }
    }
    if (in) v.push_back((int)x);
    fclose(f);
    return v;
}

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL IDS OUT [threads] [from]\n", argv[0]); return 2; }
    std::vector<int> ids = read_ids(argv[2]);
    const int n = (int)ids.size(), nt = argc > 4 ? atoi(argv[4]) : 19, from = argc > 5 ? atoi(argv[5]) : 0;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 16; cp.n_batch = n; cp.n_ubatch = n < 512 ? n : 512;
    cp.n_threads = nt; cp.n_threads_batch = nt;
    llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= from;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    FILE *o = fopen(argv[3], "wb");
    int32_t hdr[2] = {n - 1 - from, V};
    fwrite(hdr, 4, 2, o);
    std::vector<uint16_t> row(V);
    double sum = 0; long hits = 0;
    for (int i = from; i + 1 < n; i++) {
        const float *lg = llama_get_logits_ith(ctx, i);
        float mx = -INFINITY; int am = 0;
        for (int k = 0; k < V; k++) if (lg[k] > mx) { mx = lg[k]; am = k; }
        double s = 0;
        for (int k = 0; k < V; k++) s += exp((double)lg[k] - mx);
        const double lse = mx + log(s);
        const int want = ids[i + 1];
        const float nll = (float)(lse - lg[want]), nt1 = (float)(lse - lg[am]);
        sum += nll; hits += am == want;
        fwrite(&want, 4, 1, o); fwrite(&nll, 4, 1, o); fwrite(&am, 4, 1, o); fwrite(&nt1, 4, 1, o);
        for (int k = 0; k < V; k++) row[k] = f2h((float)(lg[k] - lse));
        fwrite(row.data(), 2, V, o);
    }
    fclose(o);
    fprintf(stderr, "reference: %d positions, mean nll %.5f, top1 %.1f%%\n", n - 1 - from, sum / (n - 1 - from), 100.0 * hits / (n - 1 - from));
    llama_free(ctx); llama_model_free(m);
    return 0;
}
