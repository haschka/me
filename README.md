# me

![me: 3.8x faster prefill, 2.3x faster generation, at llama.cpp's perplexity, against llama.cpp on one CPU](marketing.svg)

**A CPU-only inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`), hand-tuned
to one machine: an Intel Core Ultra 7 265 with 128 GB of DDR5 and no GPU in the picture.**

me ("mistral engine") is [qe2](https://github.com/haschka/qe2) carried over to a different
model family. The server, the turn cache, the sampler, the panel and the rules are qe2's;
the forward pass, the kernels, the tokenizer, the chat template, the draft head and the
vision tower are new, because `nemochonk` shares almost nothing with qwen4exp: 32 gated
*delta-product* layers (three Householder steps a token), 8 single-KV-head NoPE attention
layers with a lightning indexer that keeps the top 2048 cells, three static hyper-connection
streams, and a *latent* MoE - 512 MXFP4 experts, 10 active, working in a 768-wide space -
beside a full-width shared expert. Same rules as qe and qe2: no libggml, no GPU backend,
every weight byte resident in RAM before the port opens.

## The numbers

Measured on this host, `UD-Q8_K_XL` (two volumes, 54 GiB: MXFP4 experts, BF16 everything
else), the MTP draft head file beside it, 19 of 20 cores. llama.cpp is upstream master
(71cc0a4) built here with `-DGGML_NATIVE=ON`, same file, same threads, never resident at the
same time as me.

| | me | llama.cpp | |
|---|---|---|---|
| **Generation, chat, greedy** (3 prompts, 400 tokens, MTP drafting in both) | **20.9 tok/s** | 9.2 tok/s | **2.3x** |
| **Generation, chat, sampled** (temp 1, min_p 0.005: the model card's) | **19.8 tok/s** | 8.4 tok/s | **2.35x** |
| Generation without a draft head | 13.4 tok/s (74 ms/token) | 5.37 tok/s (tg128) | 2.5x |
| **Prompt ingestion** | **275 tok/s** (4096 tokens), ~220 at 6.5k | 71.8 tok/s (pp512) | **3.8x** |
| Image, 640x420 (1380 patches, 359 rows) | 2.6 s | | |

An agent's first turn (nuclear-agent's 5.2k-token system prompt and tools) is read in about
20 s; every turn after that reuses the conversation from the turn cache and reads only what
was added.

## Correctness

Held against llama.cpp on the same file, 3071 positions of text (positions 1024-4095, so
both the dense attention and the sparse indexer path are scored), per position:

| arithmetic | perplexity | KL(llama.cpp ‖ me) | top-1 = llama.cpp |
|---|---|---|---|
| llama.cpp | 7.817 | | |
| me, exact (`ME_DENSE=bf16`: the file's BF16 bytes) | 7.801 | 0.0021 | 97.3 % |
| me, `ME_DENSE=q8` (Q8_0 copies: UD-Q4_K_XL's bytes) | 7.815 | 0.0036 | 97.3 % |
| **me, default** (`q8s`: int8 copies, a scale per 256) | **7.840** | **0.0055** | 95.9 % |

For scale: summing the ten routed experts' outputs in a different order (a pure
floating-point reordering, nothing else changed) moves this model by KL 0.0056. Every
arithmetic above is inside that; the default is the model at its own precision.

- The tokenizer is llama.cpp's on 27 cases (CJK, emoji sequences, combining marks, digit
  grouping, whitespace runs, code, control-token text): `make tokcmp`.
- The chat renderer is byte for byte the checkpoint's own Jinja template on 18
  conversations (tools, reordered and orphan tool results, reasoning replay, thinking parts,
  JSON schema, efforts, images, prefixes): `make template`.
- Speculation never changes what is generated: greedy text is plain greedy's token for
  token, and a sampled request draws from exactly the distribution the plain loop draws from
  (the head's proposal is accepted with the target's filtered probability of it and
  otherwise redrawn without it; `make mtp` checks the accept rate against that law).

## How it is fast

- **Every walk is at the bus.** A decode step reads ~5.5 GB: the dense matrices from int8
  load-time copies (4.2 GB), ten MXFP4 experts in each of 28 layers (0.9 GB), the routers.
  74 ms against a ~70 ms floor at the 78 GB/s these walks see.
- **The draft head**, with its vocabulary matrix in a 4-bit copy (a draft costs ~6 ms, not
  13): three drafts a window, a chain that stops where the head doubts itself, verified in
  one pass of the trunk - greedy and sampled requests alike, and also when the turn cache
  holds the whole prompt.
- **Prompt chunks are int8 GEMMs.** The dense copies are int8 with one scale per 256 values,
  so eight VNNI products accumulate before any float work, two weight rows sharing every
  activation load (2.6 TMAC/s against 0.73 for the Q8_0 block format). The experts' MXFP4
  rows are decoded once per chunk into the same form - exactly: every block of this
  checkpoint sits within three exponents of its 256-value neighbourhood, so shifted integers
  carry it - and walked by the same tile (2.4 TMAC/s). Chunks are 2048 tokens wide, so the
  44.6 GB of experts are read once per 2048 tokens.
- **The recurrence stays in registers.** Each of a head's 64 state rows evolves on its own
  (`delta = (v - M_j.k) beta`, `M_j += delta k`), so a row's 128 floats live in sixteen
  vector registers across a block of 32 tokens; 0.9 s of a 4096-token prompt.
- **Nothing is read twice that does not have to be.** The turn cache keeps 32 MiB rewind
  points (the recurrent state; the attention cells stay in place), so a coding agent's
  second turn ingests only its new tokens.

## What it serves

An OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/models`,
SSE streaming): reasoning in `reasoning_content`, parallel tool calls with streamed
arguments, `reasoning_effort` low / high / max (minimal and none read as low, xhigh as
max), `response_format` JSON schemas, images (PNG, JPEG, GIF, BMP, WebP) through the
Pixtral tower, `--batch N` concurrent sequences. Tested end to end with
[nuclear-agent](https://github.com/haschka/nuclear-agent): bug fixing, writing a module and
its tests, continued sessions, attached images.

## Requirements

- Linux, x86-64 with AVX2 + AVX-VNNI (AVX-VNNI-INT8 used where present; built and tuned on a
  Core Ultra 7 265). `-march=native` is required.
- A C17 compiler and GNU make. Python 3 with jinja2 and numpy for the tools only.
- **About 70 GiB of RAM**: 54 GiB of weights, 4.4 GiB of dense copies, 3.3 GiB draft head,
  3.1 GiB projector (+1.5 GiB of its copies), 12 KiB of cache per token of context, the
  turn cache (sized from what is free).

## Install and run

```sh
make -j"$(nproc)"
make test                 # kernels, sampler, speculation law, reply parser, pool...
make http                 # the server's protocol, smoke and fuzz, against a selftest engine

L=/mnt/data/data/ai-models/llama-cpp/llm   # unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
ME_STAGE_DIR=/dev/shm ./bin/me-serve --port 8099 --id nemochonk \
  --model  $L/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --mtp    $L/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --mmproj $L/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf

curl -s localhost:8099/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of Austria?"}],
       "reasoning_effort":"low"}'
```

`ME_STAGE_DIR=/dev/shm` keeps the staged weights in a RAM-backed file that outlives the
process: a restart maps them again in seconds instead of reading 54 GiB off the disk. They are
resident either way; nothing is ever read from the disk while serving.

A nuclear-agent endpoint for it:

```json
{ "name": "me", "url": "http://127.0.0.1:8099/v1", "model": "auto",
  "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "vision": true, "max_tokens": 16384 }
```

Switches: `ME_DENSE=q8s` (default) / `q8` / `bf16`, `ME_DRAFT_HEAD=q8`, `ME_DRAFT_PMIN`,
`--host ADDR` (`127.0.0.1`, `::1`, a LAN address; default every interface, IPv4 and IPv6),
`--spec-k`, `--ctx` (default 1048576, the trained window; about 14 GiB of cache), `--batch N`. `--help`
has the rest.

## Instruments

```sh
make mx                    # every kernel against its scalar reference, then at the model's shapes
make tokcmp template       # tokenizer and chat template against llama.cpp / the file's Jinja
make oracle CORPUS=ids     # llama.cpp's per-position log-softmax (bin/llama-dump)
make score cmp             # me's, and the two side by side: nll, top-1, KL per position
make decode CORPUS=ids     # decode speed, plain and with each draft length in SPEC
./bin/me-bench-nc MODEL IDS --chunk 2048 --profile   # where a prompt's time goes
```

`docs/ARCH.md` is the model as read out of the file and upstream's graph; `docs/qe2/` and
`docs/qe/` are the engines this one came from.
