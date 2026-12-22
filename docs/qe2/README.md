# qe2

![qe2: 2.0x faster prefill, 1.6x faster generation (2.3x with --fast), at llama.cpp's perplexity, against llama.cpp on one CPU](marketing.svg)

**A CPU-only inference engine for `Qwen4-35B-A3B`, hand-tuned to one machine: an Intel
Core Ultra 7 265 with 128 GB of DDR5 and no GPU in the picture.**

qe2 is [qe](https://github.com/haschka/qe) - the engine built for `Qwen3.8-Flash-Next` -
carried over to the first open model of the Qwen4 series. The two checkpoints share an
architecture (`general.architecture = qwen4exp`: gated-delta-net layers, sparse attention
with the block indexer, hyper-connections, routed experts, the n-gram "engram" table), so
the kernels, the stage graph, the server and the instruments are qe's. What changed is
the shape of the file and a handful of readings, listed below. Same rules as qe: no
libggml, no GPU backend, every weight byte resident before the port opens.

## The numbers

Measured on this host, `Qwen4-35B-A3B-Q8_0` (two volumes, 55.9 GiB), 19 of 20 cores,
one sequence, default settings:

| | qe2 | llama.cpp | |
|---|---|---|---|
| **Prompt ingestion**, first 512 tokens | **239 tok/s** | 120 tok/s (pp512) | **2.0x** |
| Prompt ingestion from 8k to 32k tokens of context | 163-173 tok/s | | |
| **Generation**, greedy | **20.2 tok/s** (49.5 ms/token) | 12.7 tok/s (tg128) | **1.6x** |
| Generation at 8k / 32k tokens of context | 19.4 / 19.2 tok/s | | |
| **Perplexity**, 2047 positions after a 2048-token prefix | **4.793** | 4.805 | the same model |

llama.cpp is upstream master built on this host (`-DGGML_NATIVE=ON`), `llama-bench -t 19
-ngl 0 -fa 1 -lm mmap+mlock` and `llama-perplexity -c 4096 --chunks 1` on the same file,
never resident at the same time as qe2. qe2's rows are
`bench_decode --pp 2048 --depths 512,8192,32768` and the same scoring of the same chunk.

**Fast mode** - the dense, expert and head matrices a decode step reads come from IQ4_NL
copies made at load (`qe-serve --fast`, 18.6 GiB more RAM; the panel shows `· fast`):
**29 tok/s** at 32k of context, at perplexity 5.066 (+0.053 nats/token, 5.7 %). Off by
default because it is a different model's output; see "What 4 bits cost" below.

Where a 49.5 ms step goes (512 tokens of context): dense projections 17.6 ms (1.4 GiB of
Q8_0 at ~80 GB/s), routed experts 16.4 (8 of 256, ~1 GiB), the Q8_0 output head 6.9, the
two hyper-connection mixers 5.4, the recurrence 2.0. Every one of those is a read of 8-bit
weights at the host's bandwidth, so the default step is at the floor 8-bit weights allow;
the next factor is fewer bits.

## Correctness

Held against llama.cpp on the same file:

- **Long context:** perplexity over the 2047 positions after a 2048-token prefix is
  **4.793 against llama.cpp's 4.805**, and over a 2048-token chunk 2.2961 against 2.2908
  nats/token with every approximation off - the arithmetic is the reference's.
- **Short text:** on the 62 positions of `make oracle`'s text where llama.cpp is confident,
  0.151 against 0.150 nats with the top-1 the reference's on **62 of 62**, and the greedy
  text llama.cpp's token for token (`make score`, `make cmp`).
- The chat renderer is byte for byte the checkpoint's own Jinja template on six
  conversations (tools, reordered tool results, effort levels, preserve_thinking off,
  developer turns): `make template`.

## What 4 bits cost

Every speed switch is priced against the file as stored before it ships, and the rule for
a default is that it costs nothing measurable. Over a 4096-token chunk:

| what a decode step reads | generation | perplexity |
|---|---|---|
| the Q8_0 file (**default**) | 20.2 tok/s | 4.793 |
| dense matrices from IQ4_NL copies (`QE_I4_DENSE=nohc`) | 23.8 tok/s | 5.035 |
| + experts and head from IQ4_NL copies (fast mode, `--fast`) | 29 tok/s | 5.066 |

The copies are made from the Q8_0 blocks without an importance matrix, which is why they
cost more than a calibrated 4-bit quant would; unsloth's UD-Q4_K_XL is the better route to
the same bytes and needs Q4_K/Q5_K kernels (`ideas.md` Q12).

## What changed from qe

**The file.**
- 41 blocks, of which blk.40 is the nextn draft head *inside the trunk's file*: the trunk is
  `block_count - nextn_predict_layers` = 40 layers (30 gated-delta-net, 10 sparse attention).
- 2048 wide, 256 experts with 8 active, 512-wide experts, hyper-connection rank 256, 32
  value heads over 16 key groups. All of it was already read from the header.
- Three matrix pairs arrive fused - `attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_{attn,ffn}_down_inject`. The loader exposes each half as a zero-copy row view under
  the name qe always asked for (`src/gguf.c`, `split_views`), so every walk is the walk it
  was. Views are flagged so byte totals and the load-time copies skip the right tensor.
- The engram table is 128 wide and lives in volume 2 on its own; it can be Q8_0, Q5_1,
  IQ4_NL or BF16 (unsloth's `engram/` folder swaps it), and the row gather decodes all four.
- The PLE conv taps are F16; small F16/BF16 vectors are widened to f32 once at open.
- Vocabulary identical to qe's checkpoint (all 248,320 tokens), so every control-token id
  holds. Pre-tokenizer `qwen4` is upstream's `qwen35` rule.

**The readings.**
- The gated-delta L2 norm is now `x / sqrt(|x|^2 + eps)` (`QE_VARIANT_L2NORM_ROOT` on by
  default): upstream's `build_gdn_l2_norm` changed to exactly that, and with it greedy text
  matches llama.cpp. qe shipped the floored form `x / max(|x|, eps)`.
- The draft head normalises the trunk residual with one RMS over all 8192 values, not one
  per stream - upstream's corrected reading (`QE_MTP_HNORM_STREAM=1` for the old one).

**The chat template.** Qwen4's is a different template: every prompt opens with a system
turn naming the reasoning effort (`xhigh`, `high` - the default - `low`, `off`), tool
results are turns of their own in the `tool` role and are put in the order of the calls
that asked for them, system messages may appear anywhere, and a replayed assistant turn
always carries its (possibly empty) thinking block. `src/chat.c` renders it, and
`make template` holds it to the Jinja original. `reasoning_effort` also accepts `max`,
`medium`, `minimal` and `none`, mapped to the nearest of the four.

**The load-time copies, re-priced.** qe requantised the dense Q8_0 matrices to IQ4_NL for
a decode step and shipped it at +0.063 nats on its checkpoint. Here the same copies cost
+0.047 nats over a long chunk, so they are off by default and part of the fast mode; the
per-row int8 copies a prompt chunk walks stay on (they cost nothing measurable). The 20
GiB engram table is a row gather and is never copied.

**Two engine bugs this checkpoint exposed.** A grouped expert walk could leave a one-token
group unwalked for a format with no one-token integer form (Q8_0 experts; qe's were IQ3_S),
and the per-row copy stage computed a 3-D tensor's row size as a whole expert. Both are
fixed and pinned by `make moe`.

## Requirements

- Linux, x86-64 with AVX2 + AVX-VNNI (built and tuned on a Core Ultra 7 265: 8 P + 12 E
  cores, no SMT, AVX-512 fused off). `-march=native` is required.
- A C17 compiler and GNU make. Python 3 (with jinja2) only for the tools.
- **About 60 GiB of RAM free** for the Q8_0 checkpoint: 55.9 GiB of weights, 2.2 GiB of
  load-time copies (18.6 GiB more in fast mode), the caches (16.4 KiB per token of context; 588 MiB at `--ctx 32768`,
  16.5 GiB at the native 1M window), and the turn cache, which sizes itself from what is
  free. Add 0.85 GiB for the vision projector.

## Install and run

```sh
make -j"$(nproc)"
make test               # kernels, MoE, sampler, chat, pool... (no checkpoint)

# the files: the Q8_0 quant (both volumes) and, optionally, the projector
#   unsloth/Qwen4-35B-A3B-GGUF  Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf
#                               mmproj-BF16.gguf
M=/mnt/data/data/ai-models/llama-cpp/llm
./bin/qe-serve --report --model $M/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

./bin/qe-serve --port 8097 --id qwen4-35b-a3b --ctx 131072 \
  --model $M/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mmproj $M/mmproj-Qwen4-35B-A3B-BF16.gguf        # optional: images are seen

curl -s localhost:8097/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of Austria?"}],
       "reasoning_effort":"off","temperature":0}'
```

`--mtp builtin --spec-k 3` drafts from the nextn block the checkpoint carries (no
second file; `--mtp PATH` still takes unsloth's separate `MTP/mtp-...gguf`). The head is
correct - `make head` accepts 90-100% of its first drafts and its drafts never change what
greedy says under exact arithmetic - and on `make head`'s own text k=3 was 33.5 against 45.6
ms per emitted id (1.36x, measured with the dense copies on). Through the server on fresh chat prompts it accepts about 60%
and measures 0.94-1.05x of the plain loop, so speculation stays off by default, as in qe.
A verify window is expensive on this model: every drafted row routes to its own 8 experts,
and a 9-row window costs 3.8 steps. Note that with speculation on, a greedy answer can
differ from the plain loop's at a near-tie, because a window and a step sum in different
orders under the shipping arithmetic. A different
precision of the engram table is a different second volume: rename one of unsloth's
`engram/*.gguf_file` into place after `engram/set_split.py <file> 2 2`, as their README
describes.

Everything else - routes, dials, the turn cache, the terminal panel, Crush - is qe's and
is described in [MANUAL.md](MANUAL.md); `make` targets that touch the checkpoint default
to the Qwen4 Q8_0 files (`CHECKPOINT=`, `MTP=builtin`, `MMPROJ=`).

## What the inherited documents describe

`docs/ARCH.md`, `docs/DESIGN.md`, `ideas.md` and `MANUAL.md` are qe's, written against
`Qwen3.8-Flash-Next` (48 layers, 2560 wide, 512 experts): their method and their dead ends
hold here, their numbers do not. The numbers for this checkpoint are the ones above, and
`./bin/qe-serve --report` prints the current budget.
