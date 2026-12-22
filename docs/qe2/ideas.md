# ideas.md: what was measured carrying qe to Qwen4-35B-A3B, and what is left

qe2's running log. Entries are numbered Q1, Q2, ... so they do not collide with the
section numbers of qe's own log, `docs/qe/ideas.md`, which every `ideas.md §N` reference in
the source still means. Every number names the command that produced it; all of them are
on this host (Core Ultra 7 265, 19 threads, DDR5-5600 on two channels), with
`Qwen4-35B-A3B-Q8_0` resident and nothing else loaded.

## Q1. The port: what had to change for the engine to read this file

- **Fused matrices as row views** (`src/gguf.c`, `split_views`). `attn_qkv_gate`,
  `ssm_beta_alpha` and `hc_*_down_inject` are row concatenations; each half is served under
  the split name the forward pass asks for, at a row offset of the same bytes. No walk
  changed. Views are flagged (`qe_tensor.view`): byte totals skip them, the load-time copy
  stages skip their parents (otherwise a fused parent would be requantised next to its two
  halves).
- **Trunk depth** is `block_count - nextn_predict_layers` when the nextn block is in the
  file; `--mtp builtin` hands the trunk's own model to the pass as its draft head.
- **Types that changed**: alpha/beta and the mixer inject rows are Q8_0 (were F32) - `proj`
  walks either; the PLE conv taps are F16 - small F16/BF16 tensors are widened at open
  (`f32_stage`); the engram rows are Q8_0, 136 bytes - the row cache sizes its slot from the
  table and decodes IQ4_NL, Q5_1, Q8_0, BF16, F16 and F32.
- **Tokenizer**: pre `qwen4` is upstream's `qwen35` rule; the vocabulary is qe's,
  token for token.
- **Chat template**: rewritten for Qwen4's (effort sentence, tool turns in call order,
  system turns where they stand, thinking blocks always replayed); `make template` holds it
  byte for byte to the Jinja original on six conversations, and `make chat`'s 251 checks
  to its structure.

## Q2. Two readings changed, both because upstream changed

Measured with `make oracle` (upstream llama.cpp built on this host), `make score` and
`make cmp`, 95 teacher-forced positions:

| variant | nll | top-1 of 95 | greedy text |
|---|---|---|---|
| 0x03 GVA_MOD + L2NORM_ROOT (ships) | **1.4345** | 66 | llama.cpp's, token for token |
| 0x01 GVA_MOD (what qe shipped) | 1.4417 | 62 | parts after a few tokens |
| 0x07 + PLE prenorm | 1.4902 | 59 | |
| 0x0b + no PLE | 2.6627 | 59 | |
| 0x00 | 6.0605 | 32 | noise |

upstream's `build_gdn_l2_norm` is `rms_norm(x, eps/n) / sqrt(n)` = `x / sqrt(|x|^2 + eps)`,
which is `QE_VARIANT_L2NORM_ROOT`; qe's floored form matched an older ggml. On the 62
positions the reference is confident about: **0.151 against 0.150 nats, 62 of 62 top-1**.
The nextn fold's `hnorm` is one RMS over all 8192 values (upstream's corrected reading);
with it the head's first drafts are accepted 90-100 % (`make head`).

## Q3. The load-time copies, re-priced on this checkpoint

`make score`'s decode-walk leg, a step's dense rows from their IQ4_NL copies:

| what a step reads | nll | speed of a step | top-1 moved |
|---|---|---|---|
| as stored | 1.4399 | 1.00x | - |
| IQ4 dense, all (qe's default) | 1.5331 (+0.093) | 1.24x | 13 of 95 |
| IQ4 dense, no mixers (`QE_I4_DENSE=nohc`) | 1.4345 (-0.005) | 1.19x | 4 |
| IQ4 dense, lean | 1.4361 (-0.004) | 1.17x | 8 |

The hyper-connection mixers are every output row a gate on the residual, and on this model
their copies are almost the whole cost *on these 95 positions*. That sample was too small:
over 1023 and 2047 positions the no-mixer copies cost +0.027 and +0.047 nats (Q10), and
they are off by default since. Two copies were also found wasted: the 20 GiB Q8_0
engram table matched the dense-copy rule (a row gather, never a walk; excluded), and the
output head had no rule of its own (kept at the file's Q8_0 unless asked).

## Q4. The 4-bit decode copies: fast, and not free

`bench_decode --arms noe4,e4only,h4only,he4 --nll 256`, `QE_I4_MOE=1` (17.3 GiB of expert
copies staged), with the dense copies of Q3 on in every arm:

| arm | step | tok/s | nll | top-1 same as Q8_0 |
|---|---|---|---|---|
| Q8_0 (default) | 42.35 ms | 23.6 | 2.4594 | 256/256 |
| experts IQ4_NL | 36.42 | 27.5 (1.16x) | -0.012 | 227 |
| head IQ4_NL | 39.19 | 25.5 (1.08x) | +0.030 | 224 |
| both | 33.28 | **30.1 (1.27x)** | +0.015 | 210 |

Not defaults: the head costs nats, and the experts move 11 % of the next-token choices even
where the mean loss does not move. They are `QE_I4_MOE=1` / `QE_I4_HEAD=1`, a fast mode the
operator asks for. The better route to the same bytes is a 4-bit quant made with an
importance matrix (unsloth's UD-Q4_K_XL) and Q4_K/Q5_K kernels - see Q8.

## Q5. qe's switches on this model

`bench_decode --arms ship,stored,nofuse,old,noi8,nomoedyn,nodsimd,norows,noab,nocdyn,nodyn,
dyn32,dyn128,pf,m2,w256 --pp 1024`:

- A step: `ship` is the fastest arm (42.6 ms); every switch off costs 0.3-16 %. qe's
  dispatch fusion (`nofuse` 0.94x), cursors (`nodyn` 0.94x, `old` 0.84x) and the int8 step
  (`noi8` 0.94x) carry over intact.
- Ingestion of 1024 tokens: `nocdyn` (chunk cursors off) 1.019x and byte-identical, `nodyn`
  the same; `norows` 0.80x, `nomoedyn` 0.83x, `nodsimd` 0.90x.

## Q6. Where a step goes, and the floor under it

`bench_decode` profile at 512 tokens of context with the dense IQ4_NL copies on, 41.4 ms
(the default since Q10 reads the dense rows at Q8_0: 49.5 ms, dense projections 17.6):

| stage | ms | dispatches | bytes | rate |
|---|---|---|---|---|
| routed experts | 15.83 | 80 | ~1.0 GiB | ~67 GB/s |
| dense projections | 9.70 | 80 | ~0.7 GiB | ~71 GB/s |
| lm_head | 7.01 | 1 | 0.50 GiB | ~77 GB/s |
| two mixers | 5.51 | 160 | 0.33 GiB | ~62 GB/s |
| recurrence | 2.37 | 60 | | |
| outside the pool | 2.42 | | | |

About 2.65 GiB a step at the 76-79 GB/s this host reads in a step's pattern is ~35 ms, so
the Q8_0 step is at ~83 % of its floor. What is left there is the mixers' small-matrix rate
and the serial time outside the pool, not a kernel.

## Q7. Speculation

`make head`: the in-file head accepts 90-100 % of first drafts, its exact windows are
byte for byte the steps they replace (after the window-logits leg learned that a Q8_0 head's
batched walk is width-dependent arithmetic), and on that text k=3 is 33.5 against 45.6 ms
per id (1.36x). Through the server on fresh chat prompts it accepts ~60 % and measures
0.94-1.05x: a verify window is expensive here because every drafted row routes to its own 8
experts (a 9-row window is 3.76 steps). Off by default.

## Q8. qe's open-time constants on this model

One load per value, `bench_decode --arms ship,nocdyn --pp 1024`, ms per ingested token
(the `ship` column; `nocdyn` is 0.06-0.10 less in every row):

| setting | ms/token | |
|---|---|---|
| defaults | 5.73 | |
| `QE_MOE_TILE` 16 / 32 / 64 | 8.54 / 7.53 / 6.78 | the untiled walk wins |
| `QE_I8_R` 1 / 2 | 5.68 / 5.82 | within noise |
| `QE_I8_T` 16 / 64 | 5.71 / 5.72 | same |
| `QE_MULTI_KIB` 128 / 1024 | 5.72 / 5.71 | same |
| `QE_PROJ_MB` 0 / 4 | 16.10 / 8.37 | 1 MiB stays |
| `QE_I8_MOE=0` | 8.61 | the integer expert walk stays |
| `QE_MOE_CO=0` | 5.76 | same |

qe's constants are this model's optimum too. The one change: chunk cursors off
(`QE_CHUNK_DYN_DEFAULT 0`), 1.015-1.019x of ingestion in every load and byte-identical.

## Q9. A per-row int8 copy of the experts for ingestion: built, measured, not shipped

`QE_I8_FLAT_MOE=1` stages the routed experts as one-scale-per-row int8 (30.8 GiB) and the
grouped pass walks the largest multiple of four of a bucket's rows with
`qe_gemv_q8_0_flat_i8`. `bench_decode --arms noflat,flat --prefix 2048 --pp 1024 --nll 256`:
ingestion 5.60 -> 5.41 ms/token (1.035x), nll -0.016, top-1 kept 232 of 256. A bucket is
~16 rows of a 512-token chunk, too few for three rows to an activation load to pay, and
the per-row requantisation of Q8_0 moves choices. 31 GiB for 3.5 % is not a default.

## Q10. Long context: the copies were not free, and the exact path is the reference's

`llama-perplexity -c 4096 --chunks 1` (2047 scored positions after a 2048-token prefix,
the text of `docs/qe/DESIGN.md`) against the same scoring in qe2 (prefill of 2049 tokens,
then teacher-forced steps):

| qe2 | C = 2048 nll | C = 4096 ppl |
|---|---|---|
| dense IQ4_NL copies on (the default until here) | 2.3279 | 5.0346 |
| KV cache f32 | 2.3258 | |
| `QE_I4_DENSE=lean` | 2.3131 | |
| `QE_I8_FLAT=0` / `QE_I8_STEP=0` / `QE_I8_PROJ=0` / `QE_I8_MOE=0` | 2.3130 / 2.3218 / 2.3304 / 2.3213 | |
| **dense copies off (ships)** | **2.3013** | **4.7931** |
| every approximation off | 2.2961 | |
| fast mode (dense, experts and head from IQ4_NL) | | 5.0659 |
| **llama.cpp** | **2.2908** | **4.8053** |

With the dense copies off qe2 is the reference (4.793 against 4.805); the int8 activation
walks left on cost ~0.005 nats together, inside the sample's noise. The dense copies are
+0.027 to +0.047 nats - Q3's 95 positions had priced them as free. They are off by default
(`QE_I4_DENSE_DEFAULT 0`) and part of the fast mode. Generation at the default is 20.2
tok/s at 512 tokens of context and 19.2 at 32k; the fast mode 29 tok/s at 32k.

## Q11. Two bugs this checkpoint exposed

- `gate_up_range`'s integer branch cut a bucket into groups of at most `gmax` rows, and a
  bucket one past that left a one-row group, which the Q8_0 per-block walk refuses (it has no
  one-row form) - the refusal was ignored and the row's gate/up came out of a stale buffer.
  qe has the same code (checked against github.com/haschka/qe at faf141c) but cannot reach
  it: its gate/up are IQ3_S (a one-row form exists) and IQ4_XS at layer 2 (no int8 walk at
  all, so the float path), and its five Q8_0 `ffn_down_exps` go through `down_range`, which
  falls back to the float walk when the integer one refuses. It is latent there: a qe
  checkpoint with Q8_0 gate/up experts would hit it. The last group is now two rows. `make moe`'s int8 leg went from a worst of 2.5 to 2.6e-02 with it.
- `tensor_row_bytes` divides a tensor's bytes by `ne[1]`, which for a 3-D expert pool is a
  whole expert; the expert copy stages compute a row from `ne[0]`.
- `make head`'s exact-arithmetic window arm left the window head's batched walk on, which
  for a Q8_0 head is a shared-dequant kernel; it is switched off with the rest of the
  width-dependent arithmetic.

## Q12. Open

- **A 4-bit checkpoint.** UD-Q4_K_XL reads ~1.8 GiB a step against the default's 3.3:
  ~35-40 tok/s, with an importance matrix behind every 4-bit choice instead of Q10's
  uncalibrated copies (+0.05 nats). Needs Q4_K and Q5_K GEMV kernels (one-token and
  integer-panel forms) and the expert walk taught them; the 4-bit engram table and the
  Q6_K tensors in that mix are already readable.
- **The mixers.** 160 dispatches and ~62 GB/s for 0.33 GiB a step: fusing a mixer's up with
  the block that follows it would take dispatches out of every layer.
- **Speculation at the default arithmetic.** Q7 was measured with the dense copies on; with
  a 49.5 ms step the verify window's relative cost changes and the k=1..3 arms are worth one
  more `make head`.
