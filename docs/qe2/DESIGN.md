# DESIGN: what a Qwen4-35B-A3B token costs in qe2, and why the engine is shaped this way

qe2 is qe's engine; the kernel-by-kernel account of why each walk is the walk it is - the
bandwidth ceiling of this host, the integer panels, the cursors, the stage graph, the
rewind cache - is qe's, in `docs/qe/DESIGN.md`, and holds here unchanged. This document is
the part that is about this checkpoint: its budget, the decisions its numbers changed, and
how they were measured. `ideas.md` is the dated log behind every number below.

## 1. The host

Core Ultra 7 265: 8 performance and 12 efficient cores, no SMT, AVX2 + AVX-VNNI +
AVX-VNNI-INT8, AVX-512 fused off; 30 MiB L3; 125.3 GiB of DDR5-5600 on two channels (89.6
GB/s peak, 76-79 GB/s for the pattern a decode step reads at 19 threads, `make alu`). The
pool runs 19 threads, one short of the affinity mask (`docs/qe/DESIGN.md`, the pool).

## 2. The budget of one token

From the tensor table (`docs/ARCH.md` §6) and `bench_decode`'s profile at 512 tokens of
context:

| | as stored | read by a step (default) | step time |
|---|---|---|---|
| attention / GDN / indexer projections, shared expert, PLE | ~1.5 GiB | Q8_0 | 17.6 ms |
| routed experts, 8 of 256 | 1020 MiB | Q8_0 | 16.4 ms |
| lm_head | 515 MiB | Q8_0 | 6.9 ms |
| hyper-connection mixers | 342 MiB | Q8_0 | 5.4 ms |
| router (bf16 shadow), head mixer | ~45 MiB | | (in the stages above) |
| recurrence, attention core, serial | | | ~3 ms |
| **total** | **~3.4 GiB** | **~3.3 GiB** | **49.5 ms** |

~3.3 GiB at the host's 76-79 GB/s step-pattern rate is a ~43 ms floor: the default step is
~87 % of what 8-bit weights allow. The rest of the speed is fewer bits: the fast mode
(§3) reads ~2.1 GiB a step and runs at 34.5 ms.

An ingested token is arithmetic, not bytes: ~2.8 GMAC (1.0 G in the routed experts, ~1.8 G
dense). At 512 tokens of context it is 4.2 ms (239 tok/s), at 8k-32k 5.8-6.2 ms: experts
~3.3 ms (~306 GMAC/s, the integer walk on Q8_0 blocks), dense projections ~1.0 ms (~1.3
TMAC/s, the per-row int8 copies), recurrence 0.5, mixers 0.6, PLE 0.2.

## 3. Decisions this checkpoint changed

**Quality is held to the reference, and every speed switch is priced against it.** The
reference is upstream llama.cpp built on this host. Two instruments: `make oracle && make
score && make cmp` for per-position loss on short text, and perplexity over a long chunk
(2047 positions after a 2048-token prefix, `llama-perplexity -c 4096 --chunks 1` against the
same scoring in qe2; ideas.md Q10). The rule a speed switch has to meet to be a default:
nothing measurable on the long chunk.

- **GDN L2 norm, root form** (`QE_VARIANT_L2NORM_ROOT`, default): upstream's current
  definition. ideas.md Q2.
- **The decode step reads Q8_0.** IQ4_NL copies of the dense matrices made a step 1.19x
  faster and cost +0.047 nats over the long chunk (5.035 against 4.793); without them qe2
  is the reference (4.793 against llama.cpp's 4.805). ideas.md Q3, Q10.
- **A prompt chunk reads per-row int8 copies of the dense matrices** (`QE_I8_FLAT`, qe's
  1.84x walk): ~0.005 nats with the other int8 walks, inside the noise. Kept.
- **Fast mode** (`qe-serve --fast`: `QE_I4_DENSE=nohc QE_I4_HEAD=1 QE_I4_MOE=1`, +18.6 GiB): a step reads the
  dense, expert and head matrices from IQ4_NL copies, 29 tok/s at 32k of context, perplexity
  5.066 (+0.053 nats). An operator's choice, not a default. ideas.md Q4, Q10.
- **No copy of the engram table**: at Q8_0 it matched the dense-copy rule and cost 34 GiB of
  RAM for nothing; it is a row gather.
- **Chunk cursors off** (`QE_CHUNK_DYN_DEFAULT 0`): 1.015-1.019x of ingestion, byte-identical.
  Every other qe constant measured at its optimum on this model. ideas.md Q5, Q8.
- **Speculation off**: the in-file head is correct and wins on easy text, but a verify
  window routes every row to its own experts; on fresh chat prompts it was a wash. Q7.
- **Per-row int8 experts for ingestion: not shipped** (1.035x for 31 GiB). Q9.

## 4. Memory

| | GiB |
|---|---|
| weights, resident and pinned | 55.9 |
| per-row int8 dense copies (chunk walk) | 2.2 |
| KV cache, 16.4 KiB a token | 0.6 at 32k, 16.5 at 1M |
| turn cache (sized from what is free) | up to 8 |
| vision projector | 0.85 |
| fast mode | +18.6 (dense 1.3, experts 17.3) |
| `QE_I8_FLAT_MOE=1` | +30.8 |

## 5. How it was tuned

Every switch qe has was raced in one load per question (`bench_decode --arms`, a step and an
ingestion, logits compared to arm 0, `--nll` for the cost) and every open-time constant in
one load per value (ideas.md Q5, Q8). A switch that moves the answer is priced in nats
before it ships - on the long chunk, after Q10 showed that 95 positions can price a loss
of 0.03-0.05 nats as free; one that does not is asserted byte for byte.
