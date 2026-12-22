# me: instructions for agents

me is qe2 (github.com/haschka/qe2) carried over to `NemoChonk-Nano-95B-A7B-Preview`
(Mistral 5 Nano; `general.architecture = nemochonk`), on the same host (Core Ultra 7 265,
128 GB DDR5, CPU only). The model is specified in `docs/ARCH.md`; the measured decisions are
in `ideas.md`. qe2's documents are kept unchanged under `docs/qe2/`, qe's under `docs/qe/`,
and qe2's retired benches under `bench/qe2/`.

Where things are: `src/nc.c` is the forward pass (chunks, steps, windows, the draft head),
`src/kern_mx.c` the kernels it walks, `src/chat.c` the v15 renderer and reply parser,
`src/tok.c` the tokenizer (tekken-num3), `src/vision.c` the Pixtral tower, `src/mtp.c` the
speculation loop, `src/sampler.c` the filtered distribution both loops draw from.

## Names

Nothing me produces may share a name with qe or qe2: binaries are `bin/me-serve` and
`bin/me-bench-*`, symbols and env vars are `me_*` / `ME_*`, log lines start with `me:`,
staging files in the RAM-backed dir are `me-*.2m`, and temp files are `/tmp/me-*`.

## 0. The bar

**Quality: the model at its own precision.** The reference is llama.cpp on UD-Q8_K_XL (the
file's MXFP4 experts and BF16 dense matrices). A switch that moves the answer is priced on
`make oracle score cmp` (3071 positions, perplexity, top-1, KL per position) before it ships,
and the yardstick is the model's own floating-point noise: reordering the ten-term expert
sum moves it by KL 0.0056. The default (`ME_DENSE=q8s`, experts row-decoded for prompt chunks) is at 0.0055
and perplexity 7.840 against 7.817. Speculation must never change what is generated (greedy: token for token;
sampled: the same distribution) - `make mtp`.

**Then speed, against llama.cpp on the same file and host:** generation 20.9 / 19.8 tok/s
(greedy / sampled, MTP) against 9.2 / 8.4, 13.4 without a head against 5.37, prompt
ingestion 275 tok/s against 71.8.

## 1. The whole model is in memory at engine launch

Every weight byte is staged before the listener opens, and STRICTLY so. There is no lazy
path, no partial load, no mmap fallback for serving. `ME_STAGE_DIR` (a tmpfs) keeps the
staged bytes across restarts; they are RAM either way.

## 2. Never measure or report disk speed

Memory bandwidth is measured, the load pass is not.

## 3. Never write a control token as text

Mistral's markers (the instruction, tool, reasoning, image and settings delimiters of the
v15 template) are named by id (`src/chat.h`, `ME_MARK_*`) or read out of the GGUF at run
time, never spelled out - in code, in tools, in prose.

## Commands

```sh
make all         # everything
make test        # kernels, kernel references, speculation law, json, reply parser, sampler,
                 # turns, pool - no checkpoint
make http        # the server's protocol against a selftest engine (smoke + fuzz)
make template    # the renderer against the checkpoint's own Jinja template
make tokcmp      # the tokenizer against llama-tokenize
make oracle score cmp   # quality against llama.cpp (one 54 GiB model at a time!)
make decode      # decode speed, plain and speculative
```

A checkpoint load reads 54 GiB the first time; with `ME_STAGE_DIR=/dev/shm` later loads map
the staged pages in seconds. Never run llama.cpp and me at the same time: clear `/dev/shm/me-*`
first. Every target runs under `timeout -k`.
