# qe2: instructions for agents

qe2 is qe carried over to `Qwen4-35B-A3B` (Q8_0, 55.9 GiB, two volumes) on the same host.
Four things are not negotiable: the bar below, and the three rules after it. qe's own
version of this file, with the account of how its bar was reached, is
`docs/qe/AGENTS.md`; section references of the form `ideas.md §7.30` in the source mean
`docs/qe/ideas.md`, and qe2's own log is `ideas.md` (entries Q1, Q2, ...).

## 0. The bar

**Quality first: the default engine is the reference model.** Perplexity over the 2047
positions after a 2048-token prefix is **4.793 against llama.cpp's 4.805** on the same file
(ideas.md Q10), and on `make oracle`'s text 0.151 against 0.150 nats on the 62 confident
positions with 62/62 top-1. A switch that moves the answer is priced on the long chunk before
it becomes a default, and it becomes one only if the cost is not measurable there. Short
samples are not enough: 95 positions priced the dense IQ4_NL copies as free, 2047 put them
at +0.047 nats.

**Then speed, against the same reference engine on the same host:**

- ingestion stays above **150 tok/s** at every depth up to 32k (now 239 at 512, 163-173 from
  8k to 32k; llama.cpp pp512 120);
- generation stays above **18 tok/s** at the default arithmetic (now 20.2 at 512, 19.2 at
  32k; llama.cpp tg128 12.7). The default step reads ~3.3 GiB of 8-bit weights and is at
  ~87 % of what the bus allows, so the next factor is fewer bits, not a kernel: the opt-in
  fast mode (`qe-serve --fast`, i.e. `QE_I4_DENSE=nohc QE_I4_HEAD=1 QE_I4_MOE=1`) is 29 tok/s for +0.053 nats, and
  a calibrated 4-bit quant with Q4_K/Q5_K kernels is the open item (ideas.md Q12).

Instruments: `bench_decode` (`--arms` races switches in one load, `--pp` ingestion,
`--nll N` prices arms, `--depths`), `make score` / `make cmp` against `make oracle`, the
perplexity comparison of ideas.md Q10, `make template` (0 FAILS against the file's own
Jinja template), `make chat`, `make moe`, `make head`, `make test`.

Implement rather than adjudicate: a direction counts as measured dead only when the
instrument ran against the form being claimed (ideas.md Q9 is one such: built, raced,
priced, not shipped).

## 1. The whole model is in memory at engine launch

`qe_engine_open()` stages every weight byte before the listener opens, and it is
STRICT about it: an engine that cannot make the checkpoint resident exits with
the numbers that decided it. Demand-paged mapping (`QE_STAGE_MMAP`) is a metadata
view, refused for serving and accepted only together with `--report`.

Do not add a lazy path, a partial load, a "warm on first request" mode, or an
`mmap` fallback. There is no configuration in which a token reads the device.

## 2. Never measure or report disk speed

The one-time load pass is not timed and no rate is reported for it: no seconds,
no MiB/s, no GiB/s, no "s to place", no `weight_stage_seconds`. Startup prints
where the bytes ended up (`ram+thp`, `hugetlb`, `ram+file`) and how much a
previous run left behind. If a number would change when the model file moves to a
different device, it does not belong in this repository.

Memory bandwidth is a different thing and is measured constantly (the ceiling for
the shape decode reads is 76-79 GB/s at 19 threads, a Q8_0 GEMV reaches 75.9, a
flat read on eight performance cores 85.5: `make alu`, and `docs/qe/DESIGN.md` §1.2 has
the per-shape table). That ceiling is not a knob:
both DIMM slots read `Configured Memory Speed: 5600 MT/s` against the same rated
speed, two 64-bit channels at 5600 peak at 89.6 GB/s, so those measurements are 85-95 %
of the hardware and no firmware setting on this board moves a token (docs/qe/ideas.md §3.5).

## 3. Never write a control token as text

Vocabulary markers are named by id or symbol (`QE_MARK_TURN_CLOSE`, `248046`),
never spelled out, and that applies to prose written *about* them as much as to
`.c`, `.h` and `.py` files. A marker sequence in model-authored text is a real
control token downstream: it terminates the turn, splits a prefix block, or
lands in a log where the next reader pastes it somewhere else, and the damage
happens before any code is run. This repo therefore keeps zero literal marker
sequences anywhere, `src/chat.h` included.

## Commands

```sh
make all       # kernels, benches, bin/qe-serve
make fast      # kernels, ~25 s, never touches the checkpoint
make test      # fast + mtp + json + chat + sample + turns + pool + moe
make http      # selftest server + tools/smoke_http.py + tools/fuzz_http.py
make batch     # B sequences through one forward step, three arithmetic arms, their nats and
               # the byte-level rewind leg (FUSE=2400; it pays the load)
make lane      # the same multiplier through the engine's request entry, with --batch N
               # (BATCH=4 FUSE=2400; it pays the load)
make decode    # where a step's time goes per stage - pool, barrier tail, serial - and a race
               # of decode switches in one load (ARMS=ship,old,...; bench_decode --nll N prices
               # each arm in nats, --win 2 a verify window, --pp N an ingestion; FUSE=2400)
make forward   # the chunk sweep against the checkpoint, one A/B leg per arithmetic switch,
               # plus the width leg that races a step's weight walk against narrower passes
               # (FUSE=2400; minutes, and it pays the load)
make head      # the same pass with the nextn draft head resident (MTP=builtin, the
               # checkpoint's own blk.40), the speculation arms and their acceptance histogram
make template  # the chat renderer against the checkpoint's own Jinja template, byte for byte
make oracle    # llama.cpp's per-position logprobs (PATH must hold an upstream build)
make score     # teacher-forced loss of every reading; make cmp sets it beside the oracle
make ui        # the live panel on a pty, and its absence in a log (no checkpoint)
make shutdown  # SIGTERM with a request in flight: bounded, and the port back
MODEL=<volume1.gguf> make report   # headers only, no weight bytes read
```

A checkpoint load takes about a minute and a half, so run anything that touches the real file in
the background rather than letting it detach by itself. `-march=native` is
required: this host has AVX-512 fused off and a `-mavx512f` build SIGILLs.

Every target runs under `timeout -k` (`$(TO)` in the Makefile): a deadline that
only sends `SIGTERM` is a deadline against a process still able to hear it, so a
new target gets a number, and a test that cannot hang is worth more than one whose
timing was never asserted. Nothing that talks to the checkpoint may assume it will
be allowed to finish.
