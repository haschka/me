/* me command line.

   Two modes: serve the OpenAI-compatible endpoint, or print the budget this
   build is tuned against and exit. Both arm the hard fuse first: a run that
   silently turns into a long I/O stall is worth less than one that fails loudly. */
#define _GNU_SOURCE
#include "me.h"

#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(const char *argv0) {
    printf("usage: %s [options]\n"
           "\n"
           "  --model PATH        GGUF volume 1 of the NemoChonk checkpoint (every weight\n"
           "                      byte is made resident before the listener opens; a\n"
           "                      checkpoint this build cannot execute refuses to serve)\n"
           "  --mtp PATH          the draft head (mtp-...gguf, a nextn block in its own\n"
           "                      file). Staged in RAM like every weight; requests then\n"
           "                      speculate: drafts are verified a window at a time by the\n"
           "                      trunk, greedy and sampled alike, and never change what\n"
           "                      is generated (sampled requests draw from exactly the\n"
           "                      distribution the plain loop draws from)\n"
           "  --spec-k N          most drafts per window (default 3 with --mtp; a chain\n"
           "                      also stops where the head's own confidence falls under\n"
           "                      ME_DRAFT_PMIN, 0.5); 0 turns speculation off\n"
           "  --mmproj PATH       the vision projector GGUF (pixtral), also placed in RAM\n"
           "                      at startup; requests' images are then seen\n"
           "  --image-max-tokens N  rows an image may become (default 2116, llama.cpp's);\n"
           "                      a larger image is resampled to fit\n"
           "  --stage MODE        where the weights live: auto (default: resident in RAM\n"
           "                      before the listener opens), ram (private mlock()ed\n"
           "                      arena), huge (2 MiB hugetlb arena; needs\n"
           "                      ME_HUGEPAGE_DIR and a reserved pool). With ME_STAGE_DIR\n"
           "                      set to a tmpfs (/dev/shm) the staged bytes outlive the\n"
           "                      process and the next start maps them again instead of\n"
           "                      reading the disk. mmap is refused except with --report\n"
           "  --id NAME           model id reported to clients\n"
           "  --port N            listen port (default 8080)\n"
           "  --host ADDR         address or name to listen on: 127.0.0.1, ::1 or [::1],\n"
           "                      localhost, a LAN address (default: every interface,\n"
           "                      IPv4 and IPv6; a name binds its first IPv4 address,\n"
           "                      else its first IPv6 one)\n"
           "  --threads N         pool threads (default: every core but one)\n"
           "  --ctx N             tokens of context per request (default: the trained\n"
           "                      window, 1048576; about 13.5 KiB of cache a token,\n"
           "                      14 GiB in all, committed at startup)\n"
           "  --batch N           drive N sequences through one walk of the weights at\n"
           "                      once (default 1). Each sequence gets --ctx/N of the\n"
           "                      window; speculation and the turn cache are off.\n"
           "                      Refused with --mtp\n"
           "  --turn-cache MiB    the budget for rewind points (a conversation's state at\n"
           "                      a turn boundary, 32 MiB each here); 0 sizes it from\n"
           "                      the memory free at open, negative turns reuse off\n"
           "  --sse-keepalive-ms N  an SSE comment every N ms of silence while a prompt\n"
           "                      is read (default 15000; negative turns it off)\n"
           "  --temp X            temperature for requests that send none (0 = greedy;\n"
           "                      default: the checkpoint's general.sampling.temp, 1.0)\n"
           "  --top-k N           default top-k: 0 keeps the file's own (none), -1 off\n"
           "  --top-p X           default nucleus mass: 0 keeps the file's own (1.0)\n"
           "  --min-p X           default floor as a fraction of the best candidate: 0\n"
           "                      keeps the file's own (0.005), -1 turns it off\n"
           "  --shutdown-grace N  seconds a SIGTERM waits for a running request (default 5)\n"
           "  --ui MODE           the live terminal panel: auto (default), on, off\n"
           "  --fuse SECONDS      hard wall-clock deadline, 0 disables (default 0)\n"
           "  --report            print the measured budget and the checkpoint metadata\n"
           "  -v, --verbose\n"
           "  -h, --help\n"
           "\n"
           "environment: ME_DENSE=q8s (default: int8 load-time copies of the dense\n"
           "  matrices, a scale per 256) | q8 (Q8_0, UD-Q4_K_XL's bytes) | bf16 (the file's\n"
           "  own bytes); ME_DRAFT_HEAD=q8 keeps the draft head's vocabulary matrix at\n"
           "  Q8_0 instead of its 4-bit copy; ME_STAGE_DIR, ME_DRAFT_PMIN as above.\n"
           "\n"
           "endpoints: GET /health, GET /v1/models, POST /v1/chat/completions,\n"
           "           POST /v1/completions (stream: true is SSE)\n",
           argv0);
}

static const char *BUDGET[] = {
    "measured on this host (Core Ultra 7 265, 20 cores, no AVX-512, DDR5-5600 on 2 slots),",
    "NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL (54 GiB: MXFP4 experts, BF16 dense):",
    "  a decode step reads ~5.5 GB at the default arithmetic (Q8S dense copies 4.2,",
    "    10 of 512 MXFP4 experts in 28 layers 0.9, routers 0.2) - a ~70 ms floor at the",
    "    ~78 GB/s the bus gives these walks; me: 74 ms (13.4 tok/s) plain, ~20 tok/s",
    "    with the draft head (3 drafts, greedy or sampled); exact BF16: 127 ms",
    "  prompt ingestion: 275 tok/s at 4096 tokens (2048-token chunks, int8 VNNI walks)",
    "  quality, 3071 positions of text against llama.cpp on the same file: perplexity",
    "    7.840 (default) / 7.815 (Q8_0) / 7.801 (exact BF16) against 7.817; KL 0.0055, which is",
    "    the size a reordered sum of ten floats moves this model by",
    "  llama.cpp, same file and host (19 threads): pp512 71.8 tok/s, tg128 5.37 tok/s,",
    "    9.2 tok/s with its MTP drafting on chat prompts",
};



int main(int argc, char **argv) {
    me_serve_opts o;
    memset(&o, 0, sizeof o);
    o.port = 8080;
    o.engine.spec_k = ME_SPEC_K_AUTO;
    int fuse = 0, report = 0;
    float tmp_temp = -1.0f; /* not given: the checkpoint's general.sampling.temp */
    const char *stage_s = NULL;
    const char *ui_s = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char **as_str = NULL;
        int *as_int = NULL;
        float *as_flt = NULL;
        int *as_flag = NULL;
        if (!strcmp(a, "--model"))
            as_str = &o.engine.model_path;
        else if (!strcmp(a, "--stage"))
            as_str = &stage_s;
        else if (!strcmp(a, "--mmproj"))
            as_str = &o.engine.mmproj_path;
        else if (!strcmp(a, "--image-max-tokens"))
            as_int = &o.engine.image_max_tokens;
        else if (!strcmp(a, "--mtp"))
            as_str = &o.engine.mtp_path;
        else if (!strcmp(a, "--id"))
            as_str = &o.engine.id;
        else if (!strcmp(a, "--port"))
            as_int = &o.port;
        else if (!strcmp(a, "--host"))
            as_str = &o.bind_addr;
        else if (!strcmp(a, "--threads"))
            as_int = &o.engine.n_threads;
        else if (!strcmp(a, "--walk-threads"))
            as_int = &o.engine.walk_threads;
        else if (!strcmp(a, "--ctx"))
            as_int = &o.engine.n_ctx;
        else if (!strcmp(a, "--batch"))
            as_int = &o.engine.n_batch;
        else if (!strcmp(a, "--sse-keepalive-ms"))
            as_int = &o.sse_keepalive_ms;
        else if (!strcmp(a, "--fast"))
            as_flag = &o.fast;
        else if (!strcmp(a, "--empty-thinking-blocks"))
            as_flag = &o.empty_thinking_blocks;
        else if (!strcmp(a, "--proj-chunk"))
            as_int = &o.engine.proj_chunk_mb;
        else if (!strcmp(a, "--shutdown-grace"))
            as_int = &o.shutdown_grace_secs;
        else if (!strcmp(a, "--turn-cache"))
            as_int = &o.engine.turn_cache_mib;
        else if (!strcmp(a, "--ui"))
            as_str = &ui_s;
        else if (!strcmp(a, "--kv-f32"))
            as_flag = &o.engine.kv_f32;
        else if (!strcmp(a, "--attn-head-walk"))
            as_flag = &o.engine.attn_head_walk;
        else if (!strcmp(a, "--spec-k"))
            as_int = &o.engine.spec_k;
        else if (!strcmp(a, "--temp"))
            as_flt = &tmp_temp;
        else if (!strcmp(a, "--top-k"))
            as_int = &o.engine.top_k;
        else if (!strcmp(a, "--top-p"))
            as_flt = &o.engine.top_p;
        else if (!strcmp(a, "--min-p"))
            as_flt = &o.engine.min_p;
        else if (!strcmp(a, "--fuse"))
            as_int = &fuse;
        else if (!strcmp(a, "--report"))
            as_flag = &report;
        else if (!strcmp(a, "-v") || !strcmp(a, "--verbose"))
            as_flag = &o.verbose;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "%s: unknown argument '%s'\n", argv[0], a);
            usage(argv[0]);
            return 2;
        }
        if (as_flag) {
            *as_flag = 1;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "%s: %s needs a value\n", argv[0], a);
            return 2;
        }
        const char *v = argv[++i];
        char *end = NULL;
        if (as_str) {
            *as_str = v;
            continue;
        }
        long x = strtol(v, &end, 10);
        if (as_int) {
            if (!end || *end) {
                fprintf(stderr, "%s: %s wants an integer\n", argv[0], a);
                return 2;
            }
            *as_int = (int)x;
            continue;
        }
        *as_flt = (float)strtod(v, &end);
        if (!end || *end) {
            fprintf(stderr, "%s: %s wants a number\n", argv[0], a);
            return 2;
        }
    }
    o.engine.temp = tmp_temp;
    /* The three copies are read from the environment where the forward pass opens, so
     * the switch is spelled there; an explicit variable is an operator's finer choice. */
    if (o.fast) {
        /* qe2's 4-bit decode copies have no counterpart here: the default dense copies
         * (ME_DENSE=q8s) already are the speed setting at the model's quality */
        fprintf(stderr, "me: --fast has no effect in this engine (see ME_DENSE in --help)\n");
        o.fast = 0;
    }

    /* A server holding a checkpoint is a server that will be asked to generate,
     * and generating from a demand-paged mapping of a 1 GiB ZFS ARC means one
     * raidz2 seek per expert row. So there is one serving configuration: every
     * weight byte is resident before the listener opens, and an engine that
     * cannot get them fails at startup with the two numbers that decided it.
     * --report is the only metadata-only open, because a budget report that
     * costs an 87 GiB read stops being run. */
    if (stage_s) {
        if (!strcmp(stage_s, "auto"))
            o.engine.stage = ME_STAGE_AUTO | ME_STAGE_STRICT;
        else if (!strcmp(stage_s, "ram"))
            o.engine.stage = ME_STAGE_RAM | ME_STAGE_STRICT;
        else if (!strcmp(stage_s, "huge"))
            o.engine.stage = ME_STAGE_HUGE | ME_STAGE_STRICT;
        else if (!strcmp(stage_s, "mmap") && report) {
            o.engine.stage = ME_STAGE_MMAP | ME_STAGE_DESCRIBE;
        } else if (!strcmp(stage_s, "mmap")) {
            fprintf(stderr, "me: --stage mmap reads weights off disk between tokens,"
                            " which this engine will not do; drop it (auto places the whole"
                            " checkpoint in RAM) or combine it with --report for headers\n");
            return 2;
        } else {
            fprintf(stderr, "me: --stage wants auto, ram, huge or mmap\n");
            return 2;
        }
    } else if (report) {
        /* Headers only: 0.07 s, no weight bytes read, and nothing is claimed
         * about where they live beyond "not here". */
        o.engine.stage = ME_STAGE_MMAP | ME_STAGE_DESCRIBE;
    } else {
        /* ME_STAGE_AUTO is the zero value: hugetlbfs arena if a pool was
         * reserved, otherwise the whole checkpoint read into private pinned RAM
         * at startup. STRICT means "otherwise" is an error naming the two
         * numbers that made it, never a mapping that reads per expert row. */
        o.engine.stage = ME_STAGE_AUTO | ME_STAGE_STRICT;
    }

    /* The panel's default is AUTO, and AUTO is the zero value, so the only work
     * here is turning a word into one of three constants and refusing a fourth. */
    if (ui_s) {
        if (!strcmp(ui_s, "auto"))
            o.ui = ME_UI_AUTO;
        else if (!strcmp(ui_s, "on"))
            o.ui = ME_UI_ON;
        else if (!strcmp(ui_s, "off"))
            o.ui = ME_UI_OFF;
        else {
            fprintf(stderr, "me: --ui wants auto, on or off\n");
            return 2;
        }
    }

    /* Before anything can touch the checkpoint. */
    me_fuse(fuse);

    /* Unspecified is ME_THREADS_AUTO, i.e. one core short of the affinity mask,
     * not the whole mask: see the comment on that constant, because at full width
     * every barrier in a decode step pays a scheduler timeslice. An explicit
     * --threads is honoured exactly. */
    int nthreads = o.engine.n_threads > 0 ? o.engine.n_threads : ME_THREADS_AUTO;
    me_pool_init(nthreads, NULL, 0);
    if (o.verbose)
        fprintf(stderr, "me: pool: %d threads on %d cpus (%s)\n", me_pool_size(), me_cpus(),
                o.engine.n_threads > 0 ? "as requested" : "one core left for the host");

    if (report) {
        for (size_t i = 0; i < sizeof BUDGET / sizeof *BUDGET; i++)
            printf("%s\n", BUDGET[i]);
        if (o.engine.model_path) {
            char err[512] = { 0 };
            me_engine *e = me_engine_open(&o.engine, err, sizeof err);
            if (!e) {
                printf("\ncheckpoint: %s\n", err);
                return 1;
            }
            me_engine_info info;
            me_engine_describe(e, &info);
            printf("\ncheckpoint: %s\n  id        %s\n  arch      %s\n  volumes   %d\n"
                   "  tensors   %lld\n  weights   %.1f GiB\n  quant     %s\n",
                   o.engine.model_path, info.id, info.arch, info.n_volumes,
                   (long long)info.n_tensors, (double)info.bytes / 1073741824.0, info.quant);
            if (info.label[0] || info.size_label[0])
                printf("  name      %s %s\n", info.label, info.size_label);
            printf("  shape     %d layers, %d wide, %d experts (%d active), "
                   "context %d, vocab %d\n", info.n_blocks, info.n_embd,
                   info.n_experts, info.n_experts_active, info.n_ctx_train, info.n_vocab);
            printf("  tokens    eos %d, image %d, chat template %s\n", info.eos_token_id,
                   info.image_token_id,
                   info.has_chat_template ? "in file (not evaluated by this build)"
                                          : "not in file");
            printf("  bpe       %s\n", info.tokenizer[0] ? info.tokenizer : "none");
            printf("  resident  stage %s, %.1f GiB (%.1f GiB reused from a previous run), %s\n",
                   info.stage, (double)info.stage_bytes / 1073741824.0,
                   (double)info.stage_cached / 1073741824.0,
                   info.stage_pinned == 2 ? "hugetlb (not pageable)"
                                          : (info.stage_pinned ? "mlock pinned"
                                                               : "reclaimable"));
            if (!strcmp(info.stage, "mmap"))
                printf("            (metadata-only open: pass --stage to place the weights)\n");
            {
                /* How a decode step is divided between the pool threads. Part of
                 * every wall clock below the shape lines. */
                char sbuf[128];
                printf("  slicing   %s\n", me_slice_summary(sbuf, sizeof sbuf));
            }
            printf("  drafter   %s\n",
                   info.has_mtp_head ? "MTP/draft head present in the checkpoint"
                                     : "no MTP or draft head in this checkpoint");
            if (info.mtp_path[0])
                printf("  head      %s\n            %lld tensors, %.2f GiB, stage %s, "
                       "%s\n",
                       info.mtp_path, (long long)info.mtp_tensors,
                       (double)info.mtp_bytes / 1073741824.0, info.mtp_stage,
                       info.mtp_quant[0] ? info.mtp_quant : "types unknown");
            if (info.mtp_layers || info.mtp_head_blocks)
                printf("            nextn %d layer%s, %d decoder block%s beyond the "
                       "checkpoint's\n",
                       info.mtp_layers, info.mtp_layers == 1 ? "" : "s",
                       info.mtp_head_blocks, info.mtp_head_blocks == 1 ? "" : "s");
            printf("  generate  %s\n  why       %s\n",
                   info.can_generate ? "yes" : "no (see why)", info.why);
            me_engine_close(e);
        } else {
            printf("\nno --model: the server would answer from the selftest engine%s\n",
                   o.engine.mtp_path
                       ? ", and a --mtp draft head is opened by an engine, not by a report"
                       : "");
        }
        me_pool_shutdown();
        return 0;
    }

    int rc = me_serve(&o);
    me_pool_shutdown();
    return rc;
}
