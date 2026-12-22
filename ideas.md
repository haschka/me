# me: what was measured, and what it decided

Entries M1, M2, ... Each one says what was built, what the instrument said, and whether it
ships. Numbers are this host (Core Ultra 7 265, 19 threads) and UD-Q8_K_XL.

## M1. The reference and the noise floor

`bin/llama-dump` (tools/ref/llama_dump.cpp, against ~/llama.cpp) dumps llama.cpp's full
log-softmax per position; `me-bench-nc --dump` writes the same; `tools/cmp_dump.py` prints
mean nll, top-1 agreement and KL(ref || me). On 4096 tokens of English prose, positions
1024-4095:

| | ppl | KL | top-1 |
|---|---|---|---|
| llama.cpp | 7.8172 | | |
| me exact BF16 | 7.8009 | 0.0021 | 97.3 % |
| me Q8_0 dense copies | 7.8153 | 0.0036 | 97.3 % |
| me Q8S dense copies (ships) | 7.8194 | 0.0053 | 96.3 % |

The floor: summing the ten routed experts in route order instead of expert-id order (no other
change) gives KL 0.0056 between the two runs. A delta-product recurrence over 32 layers and
40 rounds of three hyper-connection streams amplify a last-bit difference that far; the
dense copies are inside it.

## M2. Q8S: int8 with a scale per 256 (ships)

The prompt-chunk walks are compute-bound, and Q8_0's 32-value blocks cost a convert, a
multiply and an FMA per block per token row on top of the one VNNI product. With one scale
per 256 values (weights converted at open, activations quantised the same way) eight
products accumulate in int32 first: 1821 GMAC/s against 735 at T=64 (`make mx`), 117 against
72 GMAC/s on one P core. It is also 8.125 bits a weight against 8.5, so decode reads 4 % less.
Priced in M1. The vision tower uses it too (4.5 s to 2.6 s for a 640x420 image).

## M3. Chunks of 2048 (ships)

A 512-token chunk routes 5120 slots over 512 experts and re-reads nearly all 44.6 GB of
experts per chunk. At 2048 they are read once per 2048 tokens. 133 to 148 tok/s on 4096
tokens; the scratch is ~1.6 GB.

## M4. The recurrence in registers, blocked (ships)

Each state row (head h, value j) evolves alone, so its 128 floats stay in sixteen registers
across tokens. Walking all of a chunk's tokens per row re-streamed a head's q/k/v (4 MB at
2048 tokens) from L3 for each of its 64 rows: 5.4 s of a 4096-token prompt. Work items of 16
rows x blocks of 32 tokens keep a block in L2: 0.9 s. 148 to 178 tok/s.

## M5. Serial glue on the pool (ships)

Routing, the slot gather, the weighted expert sum (now per token through a slot index),
norms, the indexer's layer norms and cache stores, the attention combine: ~2 s of serial work
per 4096 tokens, now parallel. 180 tok/s.

## M10. Two-row tiles, and the experts row-decoded (ships)

The Q8S walk was load-bound, not latency-bound: two accumulator chains per token changed
nothing (118 GMAC/s on a P core), two weight rows sharing each activation load gave 179 (and
2624 GMAC/s on 19 threads, from 1830). Three rows: 189 on a P core, 1869 on 19 threads - the
E-cores do not take the register pressure.

No block of the checkpoint's experts sits more than three exponents below its 256-value
super-block's largest (measured on blk.10 up and down: 0 %), so a row decodes exactly to
int8 under one scale per super-block, once per chunk, and then is walked by the same two-row
tile (`me_mm_mxfp4r`; a row that did not fit would take the exact per-block walk): 2465
against 645 GMAC/s. A 4096-token prompt: 180 to 275 tok/s. The experts' per-256 operand
prices at KL 0.0055, perplexity 7.840 (M1's Q8S row: 0.0053, 7.819) - inside the 0.0056
floor; the two-row tile itself moves nothing (it keeps every product's order).

## M6. MXFP4 with shifted LUTs (measured, not shipped)

MXFP4 scales are powers of two and its values at most 12, so blocks within 3 exponents of
their super-block's largest can be decoded shifted left and accumulated in int32 under one
scale (`me_mm_mxfp4s`, exact, tested in `make mx`). Single P core: 55 GMAC/s against the
plain walk's 75 - the per-super-block exponent scan and the branch cost more than the float
work they remove. The plain walk stays; decoding each row once instead (M10) is what made the
expert walks fast.

## M7. The draft head

Upstream's pairing (common/speculative.cpp): the head reads the token at p with the trunk's
head input at p-1 (zeros for p = 0), and its cache is caught up with the true rows after every
trunk chunk. On a chat prompt, 256 tokens greedy:

| drafts | tok/s | tokens/window | accepted |
|---|---|---|---|
| none | 13.3 | 1 | |
| 1 | 18.3 | 1.79 | 79 % |
| 2 | 19.3 | 2.27 | 63 % |
| 3 | 19.8 | 2.64 | 55 % |
| 4 | 18.3 | 2.81 | 45 % |
| 3, stop below p 0.5 (ships) | 20.2 | 2.56 | 65 % |

A draft's 0.8 GiB vocabulary matrix is most of its cost; an IQ4_NL copy (a draft's precision
moves only the accept rate) took a draft from 13 to ~6.5 ms. A verify window of four rows is
~110 ms against a 75 ms step: four tokens select up to four times the experts.

## M8. Exact speculative sampling (ships)

qe2's loop divided the target's probability by the draft's softmax probability and redrew
from the full distribution on a rejection - for a proposal that is the head's argmax (a
deterministic one) that biases the output toward the argmax. The rule now: accept with
probability p'(d), where p' is the target's distribution after temperature, top-k, min-p and
top-p (the plain sampler's, `me_sample_dist`), otherwise draw from p' without d. `make mtp`
checks the accept rate against (p + p^2 + p^3 + p^4)/4. Sampled requests now speculate:
8.4 (llama.cpp) against 19.8 tok/s. A prompt the turn cache holds whole speculates too: its
first token is drawn from the cached logits and starts the first window.

## M9. The sampler in linear time (ships)

With top-k off (this model's default) qe2's sampler sorted all 262144 candidates every token
(~20 ms). min-p is a logit floor known before anything is sorted; nothing is sorted unless
top-p or top-k must cut: 0.53 ms a draw at the model's defaults.
