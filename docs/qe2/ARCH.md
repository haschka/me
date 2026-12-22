# ARCH: what Qwen4-35B-A3B is, read out of the file

The specification qe2's forward pass satisfies, for `unsloth/Qwen4-35B-A3B-GGUF`, quant
`Q8_0`. Every table in §1-§4 was read from the two GGUF volumes; nothing is taken from the
model card. The per-stage arithmetic is the same architecture qe implemented and is
written out in `docs/qe/ARCH.md` §6; §5 below lists the places where this checkpoint or
upstream's current reference differs from it.

```sh
python3 tools/gguf_inventory.py <volume1.gguf>        # §1-§3, headers only
python3 tools/gguf_meta.py <volume1.gguf>             # the metadata keys
./bin/qe-serve --report --model <volume1.gguf>        # what the engine sees
```

## 1. File layout

Two volumes, 55.9 GiB. Unlike qe's checkpoint, volume 1 carries the metadata, the
tokenizer *and* every tensor but one; volume 2 is the engram table alone.

| volume | tensors | header bytes | alignment | data starts | file size |
|---|---|---|---|---|---|
| 1 | 911 | 11,006,296 | 32 | 11,006,304 | 38,232,743,776 |
| 2 | 1 | 173 | 32 | 192 | 21,760,487,616 |

Both volumes tile their data sections with 0 chain mismatches. Volume 2 is byte for byte
unsloth's `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` apart from the split-numbering
keys, and any of the four precisions in that folder can take its place
(`engram/set_split.py <file> 2 2`, then rename). qe2 reads IQ4_NL, Q5_1, Q8_0 and BF16
tables.

## 2. Hyperparameters

`general.architecture = qwen4exp`, `general.name = "Qwen4-35B-A3B"`,
`general.size_label = 256x23B`, `general.file_type = 7` (Q8_0).

**Trunk**: `block_count 41` - 40 trunk blocks and the nextn draft block, blk.40
(`nextn_predict_layers 1`) - `embedding_length 2048`, `context_length 1048576`,
`attention.head_count 16`, `head_count_kv 2`, `key_length = value_length = 256`,
`layer_norm_rms_epsilon 1e-6`, `full_attention_interval 4`,
`attention.recurrent_layers` (41 booleans, every fourth false).

**RoPE**: `freq_base 1e7`, `dimension_count 64`, `dimension_sections [11, 11, 10, 0]`.

**MoE**: `expert_count 256`, `expert_used_count 8`, `expert_feed_forward_length 512`,
`expert_shared_feed_forward_length 512`.

**GDN**: `ssm.conv_kernel 4`, `ssm.state_size 128`, `ssm.group_count 16`,
`ssm.time_step_rank 32`, `ssm.inner_size 4096`.

**Indexer**: `head_count 4`, `key_length 128`, `top_k 2048`, `compress_ratios` 4 at
every attention layer (3, 7, ..., 39 and the head's 40), 0 elsewhere.

**Hyper-connections**: `count 4`, `low_rank 256`.

**PLE (engram)**: `ple.layers [1]`, `ngram_size 3`, `heads_per_ngram 8`,
`conv_kernel 4`, `eos 248044`, `image 248056`, `embedding_length_per_layer_input 128`,
16 heads with offsets 0 ... 150,002,747 and vocab sizes 10,000,019 ... 10,000,339
(sum 160,003,086 rows; the table has 160,003,584, so 498 rows are padding).

**Sampler defaults**: `top_k 20`, `top_p 0.95`, `temp 1.0`.

**Tokenizer**: `gpt2`, `pre qwen4` (upstream maps it to the `qwen35` split rule),
248,320 tokens, 247,587 merges, `eos 248046`, `pad 248044`, `add_bos 0`. The vocabulary
is token for token qe's checkpoint's, so every control-token id in `src/chat.h` holds. The
chat template is a new one (11,373 characters; `src/chat.c`, `make template`).

## 3. Tensor inventory

912 tensors, 55.9 GiB: Q8_0 554 (57,087 MiB, 99.8 %), F32 335 (88.9 MiB), BF16 22 (27.5
MiB, the indexer projections), F16 1 (the PLE conv).

| pattern | count | shape | MiB total | dtype |
|---|---|---|---|---|
| `per_layer_token_embd.weight` | 1 | 128 x 160003584 | 20752.4 | Q8_0 |
| `blk.*.ffn_{gate,up}_exps.weight` | 2 x 41 | 2048 x 512 x 256 | 11152.0 ea. | Q8_0 |
| `blk.*.ffn_down_exps.weight` | 41 | 512 x 2048 x 256 | 11152.0 | Q8_0 |
| `blk.*.attn_qkv_gate.weight` | 30 | 2048 x 12288 | 765.0 | Q8_0 |
| `output.weight`, `token_embd.weight` | 2 | 2048 x 248320 | 515.3 ea. | Q8_0 |
| `blk.*.ssm_out.weight` | 30 | 4096 x 2048 | 255.0 | Q8_0 |
| `blk.*.attn_q.weight` | 11 | 2048 x 8192 | 187.0 | Q8_0 |
| `blk.*.attn_output.weight` | 11 | 4096 x 2048 | 93.5 | Q8_0 |
| `blk.*.hc_{attn,ffn}_down_inject.weight` | 2 x 41 | 8192 x 260 | 88.5 ea. | Q8_0 |
| `blk.*.hc_{attn,ffn}_up.weight` | 2 x 41 | 256 x 8192 | 87.1 ea. | Q8_0 |
| `blk.*.ffn_gate_inp.weight` | 41 | 2048 x 256 | 82.0 | F32 |
| `blk.*.ffn_{gate,up,down}_shexp.weight` | 3 x 41 | 2048 x 512 | 43.6 ea. | Q8_0 |
| `blk.*.indexer.{q,k}_proj.weight` | 2 x 11 | 2048 x 512 / 128 | 22.0 / 5.5 | BF16 |
| `blk.1.ple_key.weight`, `ple_value.weight` | 2 | 2048 x 8192 / 2048 | 17.0 / 4.2 | Q8_0 |
| `blk.*.attn_{k,v}.weight` | 2 x 11 | 2048 x 512 | 11.7 ea. | Q8_0 |
| `blk.40.nextn.eh_proj.weight` | 1 | 4096 x 2048 | 8.5 | Q8_0 |
| `blk.*.ssm_beta_alpha.weight` | 30 | 2048 x 64 | 4.0 | Q8_0 |
| `blk.*.ssm_conv1d.weight` | 30 | 4 x 8192 | 3.8 | F32 |
| `output_hc_{down,up}.weight`, `blk.40.nextn.hc_head_{down,up}` | 4 | 8192 x 256 | 2.1 ea. | Q8_0 |
| norms, `ssm_a`, `ssm_dt.bias`, `ple_conv1d` (F16) | | | < 3 | F32 |

**Three fused pairs.** `attn_qkv_gate` is `[qkv (2*2048 + 4096 = 8192 rows) | gate (4096)]`,
`ssm_beta_alpha` is `[beta (32) | alpha (32)]`, `hc_*_down_inject` is
`[down (256) | inject (4)]` - the row splits of upstream's `create_merged`. qe2's loader
adds a zero-copy row view of each half under the split name qe's checkpoint used
(`blk.N.attn_qkv.weight`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `hc_*_down`, `hc_*_inject`);
the views are flagged in the tensor table (`qe_tensor.view`), so byte totals skip them and
the load-time copies skip their parents.

### Layer kinds

| kind | layers |
|---|---|
| GDN (linear attention) | `(i+1) % 4 != 0` in 0..39 - 30 layers |
| QSA (indexer + full attention) | 3, 7, 11, ..., 39 - 10 layers |
| PLE injection | layer 1 (a GDN layer, as the conv history requires) |
| HC + MoE | all 40, and the nextn block |
| nextn draft block | 40: QSA + HC + MoE, the fold (`eh_proj`, `enorm`, `hnorm`) and its own head mixer (`hc_head_*`) |

## 4. Derived dimensions

- `hc_dim = 4 x 2048 = 8192`.
- GDN: `head_k_dim = head_v_dim = 128`, 16 key heads, 32 value heads (2 per key head),
  `key_dim 2048`, `value_dim 4096`, `conv_dim 8192`; `attn_qkv` is `[q 2048 | k 2048 |
  v 4096]`, `attn_gate` the 4096-wide output gate.
- QSA: `attn_q` is `[q | gate]` interleaved per head, 16 heads x 2 x 256 = 8192; `attn_k`,
  `attn_v` 2 x 256 = 512; `attn_output` 4096 -> 2048.
- Indexer: 4 heads x 128, one shared 128-wide key, RoPE over 64 dims, pooled by 4: 512
  blocks plus 3 tail cells, **2051 attended cells** per query whatever the context.
- PLE: 16 heads x 128 = 2048 values a token; at Q8_0 a row is 136 bytes.
- KV cache: 10 attention layers (11 with the draft head) x 2 KV heads x 256 x 2, q8_0:
  **16.4 KiB a token of context** - 588 MiB at 32k, 16.5 GiB at the native 1M.
- The delta-net state: 30 layers x 32 heads x 128 x 128 x 4 bytes = 60 MiB a sequence.

## 5. Where qe's arithmetic had to change

| what | qe | qe2 | why |
|---|---|---|---|
| GDN q/k L2 norm | `x / max(|x|, eps)` | `x / sqrt(|x|^2 + eps)` (`QE_VARIANT_L2NORM_ROOT`, default) | upstream's `build_gdn_l2_norm` is now `rms_norm(x, eps/n) / sqrt(n)`; with it the greedy text is llama.cpp's |
| nextn `hnorm` | one RMS per stream | one RMS over all 8192 values (`QE_MTP_HNORM_STREAM=1` restores) | upstream's corrected reading |
| trunk depth | `block_count` | `block_count - nextn_predict_layers` when blk.N.nextn exists | the head is in the trunk's file |
| alpha/beta, inject | F32 matrices | Q8_0 row views | the file; `proj` walks either |
| PLE conv taps | F32 | F16, widened to f32 at open | the file |
| engram rows | IQ4_NL, 90 B | Q8_0 136 B (or Q5_1 80, IQ4_NL 72, BF16 256) | the file; the row cache sizes its slot from the table |

## 6. Per-token cost, from the inventory

| component | MiB a token, as stored (the default step reads this) | fast mode |
|---|---|---|
| routed experts (8 of 256, 40 layers) | 1020 | 510 |
| attention / GDN / indexer projections | 1325 | ~720 |
| lm_head (Q8_0, 248,320 x 2048) | 515 | 272 |
| hyper-connection mixers | 342 | 342 |
| shared expert | 128 | ~68 |
| router (bf16 shadow) | 40 | 40 |
| PLE projections, head mixer | 25 | ~14 |
| **total** | **~3.4 GiB** | **~2.1 GiB** |

At the 76-79 GB/s this host reads in a step's pattern, ~3.3 GiB is a floor of ~43 ms; the
default step is 49.5 ms, the fast mode's 34.5 (`docs/DESIGN.md` has where the rest goes and
what the fast mode costs in nats).
