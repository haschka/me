# ARCH: what NemoChonk-Nano-95B-A7B-Preview is, read out of the file

The specification me's forward pass must satisfy, for
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (Mistral 5 Nano Preview). Tables in §1-§4 were
read from the GGUF headers (HTTP range reads of the first volumes, `tools/gguf_header.py`);
the arithmetic in §5 is upstream llama.cpp's `src/models/nemochonk.cpp` (checked out
2026-12-21, 71cc0a4). Nothing is taken from the model card except where it says so.

## 1. Files

| quant | volumes | GiB | experts | everything else |
|---|---|---|---|---|
| UD-Q8_K_XL | 2 (46.5 + 7.5) | 54.0 | MXFP4 (native precision) | BF16, F32 |
| UD-Q4_K_XL | 2 (46.1 + 3.6) | 49.7 | MXFP4 | Q8_0, F32 |
| UD-Q3_K_XL, IQ3_XXS, Q2_K_XL, IQ2_XXS | 1 | 46.5 ... 24.9 | requantised | |
| mtp-...-Q8_0.gguf / mtp/...-BF16.gguf | 1 | 3.3 / 4.8 | nextn draft head, separate file | |
| mmproj-BF16 / F16 | 1 | 3.1 | vision projector | |

The checkpoint was trained/released in MXFP4, so both XL quants carry the experts
byte-for-byte; they differ only in the dense matrices. Neither contains a K-quant: the
kernel set is MXFP4 + BF16 (Q8_K_XL) or MXFP4 + Q8_0 (Q4_K_XL). 1048 tensors.

## 2. Hyperparameters

`general.architecture = nemochonk`, `file_type 38`, `size_label 95B-A7B`.

- **Trunk**: `block_count 40`, `embedding_length 3072`, `context_length 1048576`,
  `layer_norm_rms_epsilon 1e-5`, `layer_norm_epsilon 1e-6` (indexer LayerNorms).
- **Attention (MQA)**: `head_count 16`, `head_count_kv` per layer (1 on attention layers,
  0 on recurrent ones), `key_length = value_length = 256`. `rope.freq_base 1e4` is in the
  file but upstream's graph applies **no RoPE** (NoPE attention). Scale 1/sqrt(256).
- **Indexer** (DSA-style lightning indexer): `head_count 4`, `key_length 128`, `top_k 2048`.
- **Recurrent (gated delta product)**: `ssm.group_count 24` heads, `state_size 128` (k dim),
  `inner_size 1536` (v dim 64 per head), `time_step_rank 24`, `conv_kernel 4`;
  upstream hard-codes `householder_count r = 3`.
- **Hyper-connections**: `count 3` streams, static (per-layer `read[3]`, `mix[3x3]`,
  `write[3]` F32 vectors, no input-dependent mixing).
- **FFN**: `feed_forward_length` 12288 on layers 0, 1, 38, 39 (dense), else 0.
- **MoE (latent)**: `expert_count 512`, `expert_used_count 10`, `expert_shared_count 1`,
  `expert_feed_forward_length 4096` on 28 layers, `moe_latent_size 768`,
  `expert_gating_func 2` (sigmoid), `expert_weights_norm true`, `expert_weights_scale 3.16`,
  `router_bias_space score`. Activation everywhere: `relu(16 tanh(x / 16))^2` (upstream's
  `build_relu_clamp` with `relu_clamp = 16`, then the square - a soft clamp, not a min).
- **Tokenizer**: `gpt2` BPE, `pre tekken-num3` (tekken split; digits in right-aligned
  groups of 3; `ignore_merges`), 262,144 tokens, 532,391 merges, `bos 1`, `eos 2`, `unk 0`,
  `pad 11`, `add_bos true`. Chat template: Mistral tokenizer v15 (10,060 chars), reasoning
  effort low/high/max.
- **Sampler defaults** (file): `temp 1.0`, `top_p 1.0`, `min_p 0.005`.

## 3. Layer map

| kind | layers | count |
|---|---|---|
| GDP (gated delta product, recurrent) | all but the MQA ones | 32 |
| MQA + lightning indexer | 3, 7, 12, 17, 22, 27, 32, 36 | 8 |
| dense ReLU² FFN (12288) | 0, 1, 38, 39 | 4 |
| latent MoE + shared expert | 3-5, 7-10, 12-15, 17-20, 22-25, 27-30, 32-34, 36-37 | 28 |
| no FFN (mixer only) | 2, 6, 11, 16, 21, 26, 31, 35 | 8 |

## 4. Tensors per layer kind (shapes as ne0 x ne1, i.e. in x out)

**GDP** (h=24, d=128, v=64, r=3): `attn_q` 3072x3072 (h*d), `attn_k` 3072x9216 (h*d*r),
`attn_v` 3072x4608 (h*v*r), `attn_gate` 3072x1536, `attn_output` 1536x3072,
`ssm_beta` 3072x72 (h*r), `ssm_alpha` 3072x24, `ssm_a`[24], `ssm_dt.bias`[24],
`ssm_norm`[1536], `ssm_conv1d` 4x16896 F32 (16896 = h*(d + r*(d+v))).

**MQA**: `attn_q` 3072x4096, `attn_k` 3072x256, `attn_v` 3072x256, `attn_output`
4096x3072; `indexer.attn_q_b` 3072x512, `indexer.attn_k` 3072x128, `indexer.proj`
3072x4 (F32), `indexer.{q,k}_norm.{weight,bias}` (LayerNorm, 3072 / 128).

**Latent MoE**: `ffn_gate_inp` 3072x512 F32, `exp_probs_b.bias`[512],
`ffn_latent_down` 3072x768, `ffn_up_exps` 768x4096x512 MXFP4, `ffn_down_exps`
4096x768x512 MXFP4, `ffn_routed_norm`[768], `ffn_latent_up` 768x3072,
`ffn_{up,down}_shexp` 3072x4096 / 4096x3072, `ffn_pre_exp_norm`[3072], `hc_moe_read`[3].

**Every layer**: `attn_norm`, `hc_attn_{read,write}`[3], `hc_attn_mix`[3x3]; layers with
an FFN add `ffn_norm`, `hc_ffn_{read,write,mix}`. Global: `token_embd`, `output`
(3072x262144, untied), `output_norm`, `hc_head_read`[3].

## 5. The forward pass (upstream reading)

Streams `S` are 3 copies of the embedding, `S[3][3072]` per token.

```
read(w, norm)   = rmsnorm(sum_s w[s] * S[s]) * norm
write(mix,w,u)  : S'[i] = sum_j mix[i][j] * S[j] + w[i] * u          (layout: check ggml mul_mat orientation)

per layer l:
  x  = read(hc_attn_read, attn_norm)
  xr = read(hc_moe_read, ffn_pre_exp_norm)          # MoE layers only: the router's input
  y  = GDP(x) or MQA(x)
  write(hc_attn_mix, hc_attn_write, y)
  if FFN:
    x2 = read(hc_ffn_read, ffn_norm)
    y2 = MoE(x2, xr) or down(relu2c(up(x2)))
    write(hc_ffn_mix, hc_ffn_write, y2)
out = output @ read(hc_head_read, output_norm)
```

Note `xr` is read from the streams *before* the mixer's write, `x2` after it.

**MoE(x, xr)**: `logits = gate_inp @ xr`; sigmoid; top-10 chosen on `sigmoid + exp_probs_b`
(bias in score space), weights the unbiased sigmoids, normalised to sum 1, times 3.16.
`lat = latent_down @ xr` (768); each chosen expert `down_e(relu2c(up_e(lat)))` in the
768-wide latent space; weighted sum; `rmsnorm(.) * routed_norm`;
result `= shexp_down(relu2c(shexp_up(x))) + latent_up @ lat_out`.

**GDP(x)**: `qkv = [Wq x | Wk x | Wv x]` (16896), causal depthwise conv (k=4, state of 3
rows), SiLU. Split per head: `q` (d), `k` r x d, `v` r x v. L2-normalise q and each k
(`x / sqrt(|x|^2 + 1e-6)`, upstream's `build_gdn_l2_norm`). `beta = sigmoid(W_beta x)`
(r per head), `g = ssm_a * softplus(W_alpha x + dt_bias)` (one per head per token).
Each token is r = 3 delta-rule sub-steps on the 128x64 state: decay `exp(g)` applied on the
first sub-step only, query read on the last only (q is zero on the first two). Output
`o (1536) * silu(W_gate x)`, per-head RMSNorm (eps 1e-5) times `ssm_norm`, `attn_output`.
Upstream pads v to 128 to reuse the square delta-net kernel; me keeps the 128x64 state.
State per sequence: 32 layers x 24 heads x 128x64 f32 = 25.2 MB, plus conv 32 x 3 x 16896.

**MQA(x)**: 16 query heads of 256, 1 K/V head of 256, no RoPE, softmax over the cache.
When the cache holds more than 2048 positions, the lightning indexer restricts each
query to its top 2048: `kI = LayerNorm(W_ik x)` (128, cached), `qI = W_iq_b LayerNorm(x)`
(4 x 128), `w = (W_proj x) / sqrt(512)`; score(t) = sum_h w_h * relu(qI_h . kI_t)
(check `ggml_compute_forward_lightning_indexer` for the exact form) with the causal mask.
KV cache per token: 8 layers x (256 K + 256 V + 128 indexer K) — a few KB, so 1M context
is ~5 GB at f16.

## 5b. The draft head (mtp-...gguf)

`block_count 41`, `nextn_predict_layers 1`: blk.40 is an MQA + indexer + latent-MoE block
with its own `token_embd` and `output` (Q8_0). Upstream's build_mtp, for the token at
position p paired with `h` = the trunk's head input (`read(hc_head_read) * output_norm`) at
p-1 (zeros at p = 0):

```
x   = eh_proj @ [enorm(embed(tok)) | hnorm(h)]          (6144 -> 3072)
r   = x + MQA(attn_norm(x))                             (its own cache slot)
out = r + MoE(ffn_norm(r), routed = pre_exp_norm(x))
h'  = shared_head_norm(out);  logits = output @ h'      (h' chains the next draft)
```

Its attention cache holds the true rows: after every trunk chunk the head is walked over the
new positions with the trunk's own `h` (common/speculative.cpp's catch-up); draft rows past
the frontier write provisional rows the next catch-up overwrites.

## 6. What a decode step reads

| | Q8_K_XL (BF16 dense) | Q4_K_XL (Q8_0 dense) |
|---|---|---|
| dense matrices (GDP 3.7G-ish of it) | 8.29 GB | 4.41 GB |
| routers (F32) | 0.18 GB | 0.18 GB |
| 10 of 512 experts x 28 layers (MXFP4) | 0.94 GB | 0.94 GB |
| **per token** | **9.40 GB → ≤ 8.3 tok/s** | **5.52 GB → ≤ 14.1 tok/s** |

me reads the second column from int8 load-time copies of the first (`ME_DENSE=q8s`, a scale
per 256: 8.125 bits a weight): 74 ms a step, 13.4 tok/s; 127 ms with the file's BF16 bytes.

(ceilings at the 78 GB/s this host's decode shapes reach, `qe/docs/DESIGN.md` §1.2.) Unlike
qe/qe2, the experts are the small part: the step is dominated by the dense GDP projections
and the 1.5 GiB head, so the dense format is the main speed lever.
