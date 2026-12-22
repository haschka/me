# qe2

CPU-only inference engine for `Qwen4-35B-A3B` (`general.architecture = qwen4exp`), the
port of qe to the first open Qwen4 model, on the same host and under the same rules:
every weight byte resident before the port opens, kernels measured against this
machine's bandwidth rather than a portable model of a CPU. Read
[README.md](README.md) for what changed from qe and [docs/DESIGN.md](docs/DESIGN.md) for
where a token's time goes; [docs/ARCH.md](docs/ARCH.md) is the checkpoint read out of the
file. qe's own manual status table, with one row per switch the engine still has, is in
[docs/qe/MANUAL-status.md](docs/qe/MANUAL-status.md).

## Status

| | |
|---|---|
| Checkpoint | `Qwen4-35B-A3B-Q8_0`, two volumes, 55.9 GiB; any engram precision unsloth ships as volume 2 (IQ4_NL, Q5_1, Q8_0, BF16) |
| Correctness | **held to llama.cpp**: perplexity 4.793 against 4.805 over 2047 positions after a 2048-token prefix; `make oracle && make score && make cmp` 0.151 against 0.150 nats on the 62 confident positions, 62/62 top-1; greedy text token for token the reference's |
| Generation | **20.2 tok/s** at 512 tokens of context, 19.2 at 32k (`bench_decode`); llama.cpp tg128 12.7. Fast mode 29 tok/s at 32k |
| Ingestion | **239 tok/s** for the first 512 tokens, 163-173 from 8k to 32k; llama.cpp pp512 120 |
| Chat template | **Qwen4's**: effort sentence in a system turn, tool turns in call order, thinking blocks always replayed; byte for byte the Jinja original (`make template`) |
| Draft head | **built in**: `--mtp builtin` opens blk.40; correct (90-100 % of first drafts accepted, exact windows byte for byte), off by default because it measures 0.94-1.05x through the server |
| Vision | **on with `--mmproj`**: the same `qwen3vl_merger` tower, 2048-wide output |
| Load-time copies | per-row int8 dense copies for a prompt chunk (on: within noise); a decode step reads the file's Q8_0. Fast mode (`--fast`, which sets `QE_I4_DENSE=nohc QE_I4_HEAD=1 QE_I4_MOE=1` unless they are already set) reads IQ4_NL copies of the dense, head and expert matrices: 29 tok/s for +0.053 nats (perplexity 5.066), +18.6 GiB; opt-in |
| Panel | `--ui`: qe's panel, titled qe2 and led by the model's name |
| Everything else | qe's: the turn cache, batching, SSE, the crush notes below |

## Build and test

```sh
make all          # kernels, benches, bin/qe-serve
make test         # fast (kernels), mtp (control loop), json, chat, sample, turns, pool, moe
make fast         # kernels only, ~25 s, never touches the checkpoint
make sample       # the sampler: which ids are reachable, in what order the
                  # three filters cut, and what a draw costs against
                  # exponentiating the whole vocabulary (no checkpoint)
make turns        # the rewind cache's two decisions: thirty turns of a coding agent's
                  # conversation against caches of twelve, four and one point, and the
                  # arithmetic of what a budget buys (no checkpoint)
make alu          # is the step memory-bound or ALU-bound, per core class: the same
                  # bytes walked as the shipped GEMV, as a read, and as a flat
                  # aligned read, over one P core, eight P, twelve E, and the
                  # engine's width (~2 min; tools/sweep_alu.sh does the same across
                  # spans, which is where the cache-resident regime appears)
make moe          # routed-expert bandwidth, ~3 min budgeted
make walk         # the chunked dense walk on synthetic tensors: the model's own
                  # projection shapes at every row block, and Q8_0 against IQ4_NL and
                  # IQ3_S at the widths a chunk runs at (~1 min, no checkpoint)
make cosched      # can the two walls share the machine: a dense Q8_0 projection and an
                  # IQ3_S expert bucket walk on disjoint thread groups of one pool, each
                  # measured alone and then together (~1 min, no checkpoint)
make pool         # the dispatch handshake at every cpu vs the engine's width: the
                  # two medians differ by 40x, which is ~19 ms of a decode step (~1 min)
make gemv         # per-token budget + DRAM GEMV rate off the staged checkpoint (~2.5 min:
                  # it pays the one-time load, then never reads the disk again)
make route        # which experts the real router actually picks, over real text
make ple          # n-gram PLE row gather against the real 20.3 GiB engram table (~2.5 min)
make prefill      # bytes per ingested token, one token at a time vs a T-token chunk (~2.5 min)
make forward      # what a chunk is worth on the real checkpoint: the width sweep, the ordered
                  # against blocked pair, and one A/B leg per arithmetic switch, each held to
                  # the head's own range and its next token (FUSE=2400, REPEAT=26, ~40 min:
                  # it pays the load)
make head         # the same pass with the nextn draft head resident (`MTP=`): what a step, a
                  # draft row and a verified window each cost, the pairing the drafter seeds
                  # from, the k sweep and its acceptance histogram, and the n-gram arms
                  # (FUSE=2400, ~55 min: it pays the load, plus 2.7 GiB of head)
make batch        # B sequences through one forward step, on three arithmetic arms: a row of a
                  # partly full, moving step against that sequence walked alone, the nats and
                  # greedy agreement a shared walk costs, and the byte-level rewind leg
                  # (FUSE=2400, ~20 min: it pays the load)
make lane         # the same multiplier through the engine's request entry with `--batch N`:
                  # eight requests arriving together, their aggregate against the same eight
                  # one at a time, and the ingestion-shaped mixes where it is worth nothing
                  # (BATCH=4 FUSE=2400, ~35 min: it pays the load)
make prefix       # turn reuse over five conversation shapes, against the checkpoint: that a
                  # turn put back at a rewind point answers with the same token ids a cold
                  # read produces, and what it saved (~15 min: it pays the load)
make serve        # what a second client waits for: one request alone, then two with its own
                  # prompt at spacings around that wall, then the same prompt resent, then
                  # four at once - each timed from arrival to first character and to last,
                  # against bars at four heights (~30 min: it pays the load)
make demo         # transcript of what every route answers (not an assertion)
make http         # starts a selftest server, runs tools/smoke_http.py + tools/fuzz_http.py
make ui           # the live terminal panel, on a pty and off: what it must
                  # draw on a screen and must never draw into a log (~1 min)
make shutdown     # SIGTERM with a request in flight: that it exits by itself, says which
                  # way it left, and gives the port back (SHUTDOWN_GRACE=, ~20 s)
make probe        # the same routes against the real checkpoint: that it generates, and
                  # that the sampler knobs change its draw (~12 min: it pays the load)
make probe-selftest # the HTTP half of those checks against the selftest engine, so a
                  # client bug costs five seconds rather than a load
make probe-crush  # the real charmbracelet client through a recording proxy: that it
                  # streams an answer, and with probe-crush-ckpt that the tool call it
                  # gets came back as a tool result and the file got written
                  # (~5 s selftest; minutes per turn against the checkpoint, which
                  # is what `QE_EXISTING=1 QE_PORT=8097` is for - it points the same
                  # probe at an engine that is already loaded instead of loading one)
make probe-discover # the same client with no model and no context_window in its config,
                  # so the window has to come from /v1/models or the check fails (~10 s)
make sanitize     # the same checks against an ASan/UBSan server, which is the only
                  # build that can see a one-byte overrun in a request parser (~2 min)
make tok          # tokenizer round-trips against the checkpoint's own vocabulary
make score        # teacher-forced loss per variant + greedy text, one load (CORPUS=, SCORELOG=)
make oracle       # reference text and its logprobs from llama.cpp; stops the server again (ORACLE_N=)
make cmp          # qe's per-token nll next to the reference's (ORACLE=, SCORELOG=)
make report       # measured budget; add MODEL=/path/to/volume1.gguf for the checkpoint
```

`-march=native` matters: this host is a Core Ultra 7 265, where AVX-512 is
fused off, so a generic `-mavx512f` build SIGILLs at runtime.

Every target above runs under a wall-clock fuse, and every fuse escalates: `make`
sends `SIGTERM` at the deadline and `SIGKILL` ten seconds later (`KILLGRACE=`),
because a plain `timeout` waits on a process that is blocked in a syscall or caught
the signal, and the difference between the two is whether a stuck run costs its
budget or costs your afternoon. The targets that load the checkpoint take their own
`--fuse` as well (`FUSE=1500`), which is what prints the numbers it had when the
deadline fired instead of nothing.

## Where the weights live

The checkpoint is on ZFS, and that decides everything about how it is read. The
pool's ARC is hard-capped at 1 GiB (`zfs_arc_max=1073741824`) against a 55.9 GiB
checkpoint on six spinning disks in raidz2, so a demand-paged `MAP_SHARED` mapping
is not a slow cache on this host - it is no cache, and every expert row a token
reads costs a stripe seek. There is exactly one honest reading path: read every
byte once, sequentially, at startup, into memory that is never reclaimed.

```sh
./bin/qe-serve --port 8099 --model .../…-00001-of-00002.gguf   # default: --stage auto
./bin/qe-serve --port 8099 --stage ram --model …               # name the backing explicitly
./bin/qe-serve --report --model …                              # headers only, no weights read
```

| `--stage` | what happens | |
|---|---|---|
| `auto` (default) | hugetlbfs arena if a pool was reserved, else private RAM arena. If neither fits, the engine **exits with the two numbers that decided it** rather than serving off the array | |
| `ram` | 55.9 GiB read in, `mlock`'d (`RLIMIT_MEMLOCK` is unlimited here), 2 MiB transparent huge pages | the route |
| `huge` | as `ram` on top of a root-reserved 2 MiB pool; the arena file survives the process, so a restart reuses the bytes instead of reading them again | opt-in, needs root |
| `QE_STAGE_DIR=/dir` | the same trick without reserving anything: the bytes land in an ordinary tmpfs file, so a restart finds them already resident (`volume 2: 46.4 GiB already resident in /mnt/ram, nothing to load`) and gives 4 KiB pages back in exchange | optional, wants a tmpfs >= 90 GiB |
| `mmap` | refused for serving: it is a disk seek per expert row. Accepted only with `--report`, which reads headers and nothing else | metadata only |

There is no serving configuration that reads the checkpoint between tokens, so
there is nothing to time there either: the loader reports where the bytes ended
up (`ram+thp`, `hugetlb`, `ram+file`) and how much of it was reused, never a
device rate.

Nothing in the default path needs root, reserves memory away from the machine,
or optimises disk access: THP-by-`madvise` gives the arena 2 MiB pages with no
compaction stall, and `mlock` keeps it there.

A hugetlb pool is not needed for any of this: THP-by-`madvise` gave the 2 MiB
pages, `mlock` pinned them, and all a reservation adds is restart warmth, which
`QE_STAGE_DIR` also provides without taking memory away from the machine. It is
refused, with a reason, if the directory cannot hold the volume, because writing
past the end of a full tmpfs through a shared mapping is `SIGBUS`.

The engine banner and `GET /v1/models` (`weight_stage`, `weights_resident`,
`weights_pinned`, `weight_stage_gib`) both say which of these is serving you, so
a client can tell a pinned arena from a tmpfs one. It cannot report a third
option: every engine answering that request has the whole checkpoint resident,
because the ones that could not are not listening.

## Serve

```sh
# selftest engine: real HTTP surface, synthetic tokens, labelled as such
./bin/qe-serve --port 8099 --spec-k 4 --id qe-selftest

# the real checkpoint: same routes, and it generates
./bin/qe-serve --port 8097 --fuse 600 \
  --model /mnt/data/data/ai-models/llama-cpp/llm/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mmproj  /mnt/data/data/ai-models/llama-cpp/llm/mmproj-Qwen4-35B-A3B-BF16.gguf

# the same in fast mode: ~30 tok/s instead of ~20, +0.053 nats, +18.6 GiB of IQ4_NL
# copies made at startup; the panel's head reads "Q8_0 · fast"
./bin/qe-serve --port 8097 --fuse 600 --fast \
  --model /mnt/data/data/ai-models/llama-cpp/llm/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

```sh
curl -s localhost:8099/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qe-selftest","stream":true,"max_tokens":32,
       "messages":[{"role":"user","content":"hello"}]}'
```

`--port` is worth setting explicitly: 8080, the default, is already taken by
another service on this host, and `qe-serve` exits with `listen :8080: Address
already in use` rather than joining it. `make demo` uses 8099 and prints a
transcript of every route instead of asserting on it (`tools/demo_http.py`).

`--fuse SECONDS` arms a wall-clock deadline before anything reads the
checkpoint; the deadline has to cover the one-time 56 GiB load, so it is counted
in minutes. `SIGINT`/`SIGTERM` close the listener immediately, and the request in
progress is stopped at its next token rather than waited out; what shutdown does
wait for, up to `--shutdown-grace` (default 5 seconds), is for the handler thread
to be out of the engine, because freeing the engine underneath one is a
use-after-free on the one path every harness takes. Outlive the grace and the
process exits anyway - the weights are the kernel's to reclaim - rather than
standing there holding the port and 56 GiB, which is what `make shutdown` pins.
`--ctx N` is the sequence capacity, and it is a memory setting as much as a token
limit: what one request holds is the per-sequence recurrent state (60 MiB of delta-net
state and the two conv rings) plus 16.4 KiB per token of context - 588 MiB at 32768
(the per-piece breakdown is `docs/ARCH.md` §4, and the server banner prints the figure
the engine opened with). That default is no constant: it is the file's own
`n_ctx_train`, 1048576 here, which is why the banner prints the number instead of
leaving it to be inferred from the absence of a flag. Asking for all of it costs
16.5 GiB of cache before a token is generated; ingestion holds 163 tok/s at 32k of
context and a step 19.2 tok/s (`docs/DESIGN.md`).

`--turn-cache MiB` is the budget for going back. A turn leaves two rewind points
behind - where the sequence stood when the prompt had been read, and where it stood
when the answer had - and a later prompt that begins with one of them, token for
token, starts there instead of reading the conversation again. The budget is a number
of points rather than of mebibytes: the sequence state plus a vocabulary of logits makes
one point 64.2 MiB on this checkpoint, and the default asks for at least twelve of them -
six turns' worth of both boundaries (`docs/qe/DESIGN.md` §7 is why a copy that small is
exact). Left unset, `--turn-cache` takes a fifth of the memory that is free once the
weights are resident, never less than those twelve points and never more than half of
what is free nor more than 8 GiB, and the banner then says what it bought in the units
that matter:

```
qe: turn cache: 127 rewind points at 64.2 MiB each, 8192 MiB chosen from the memory free at open (--turn-cache to set it)
```

A budget that cannot hold twelve points says so too, with the number of turns it does
cover, because a cache that is on and too small looks to a client exactly like a cache
that is broken. Both decisions behind it - what a budget buys, and which point a new one
is allowed to take a slot from - live in `src/turns.c` and are replayed without a
checkpoint by `make turns`. A negative `--turn-cache` turns reuse off, which is the switch to reach
for when a second turn answers differently. What going back costs is the copy, measured
rather than estimated: 7-9 ms for the two boundaries a turn takes on this checkpoint
(`qe.measured.snapshot_ms`), against the seconds of reading they replace
(`docs/qe/DESIGN.md` §7 has the method). Whether a given turn used it is in
the response: `qe.measured.cached_tokens`, plus `qe.measured.rewound` for the case where
the sequence was put back rather than carried forward, and `qe.measured.snapshot_ms` for
what the copy cost. When a turn does *not* use it, the per-request log line distinguishes
the two reasons: `cached=0 agreed=0` is a prompt that shares not one token with any
position the engine can go back to - a client that re-renders the front of its own
transcript - while `cached=0 agreed=9820` is a cache that ran out, which is what
`turn_cache_short` on `/v1/models` reports for the process as a whole.

A rewind point holds the recurrent state and nothing else: the keys and values under it
stay in the attention caches at the positions they were written to. So a point is only
good while those cells still hold its prefix, and every prompt fed in between writes
over them - a title request, a sub-agent, a second session. The engine therefore goes
back only as far as the cells still agree with the prompt, and keeps the cells a new
prompt is about to overwrite **when a held prompt-end point still stands on them**. These
*kept cells* (`QE_KV_SPAN_MIB`, default 4096, `0` off) cost about 20 KiB a token on this
checkpoint. They are put back before the point is restored, so a session that waited
behind two sub-agents resumes where it stopped instead of reading 30k tokens again. A
kept range that a later, longer range of the same conversation covers is given up.
Otherwise the least recently used range goes first. The banner prints the budget, and
`/v1/models` reports `kept_cells_*` next to `turn_cache_*`. `make prefix` asserts
the case: a turn, an unrelated prompt, then the follow-up, which has to rewind through
kept cells and answer token for token as it does cold.

`POST /v1/completions` takes an array `prompt` as a batch: at most 16 strings,
run one per engine call, answered with one choice per element and
`choices[i].index == i`. `stream: true` with an array is a 400 (a batch has one
SSE stream and no way to say which prompt a token belongs to), as are an empty
array, a non-string element, and a 17th entry.

Sampling is the same four knobs the other server on this host takes, on both
endpoints and on the command line: `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`
starts the engine there and a request overrides it with `temperature`, `top_p`,
`top_k` and `min_p`. The filters apply in the order top-k, min-p, nucleus, under
whatever the checkpoint's own `general.sampling.*` keys say, and `make sample` is
what pins each one's effect. Absent means the engine's default; the off spellings
are `top_k: -1` (or `0`), `top_p: 1` and `min_p: 0`; anything out of range is a 400
that names the knob. One limit the source does not hide: the speculation loop draws
from the target's raw softmax and applies no filters (`qe_spec_opts`), and it is the
selftest engine that runs through it, so on a server started with `--id qe-selftest`
the four knobs are parsed and checked but do not change the draw - while on a server
started with `--model` they do, which is what `make probe` asserts against real
logits rather than asserting it nowhere.

Reasoning has one knob and three spellings. `reasoning_effort` takes the template's
four - `xhigh`, `high` (the default), `low`, `off` - and reads `max` as xhigh, `medium`
as high, `minimal` as low and `none` as off; `enable_thinking: false` and `thinking: {"type": "disabled"}` are the same
door from the other side; and a system turn whose text ends in `/no_think` closes
the block as well, because that is what charmbracelet's client writes on the
request it gives forty tokens for. An effort field in the body outranks the
marker, and an unknown level is a 400 listing the levels that exist. What length a
reply was allowed to use comes back as `qe.measured.budget`, which matters because
`finish_reason: stop` does not distinguish a short answer from an ended one: an
absent `max_tokens` means the 4096-token default ("until the model stops" arrives at
the same place for most turns), and an ask larger than that is honoured up to the
window the server opened with - the checkpoint's 1048576 unless `--ctx` says less - rather than cut to a
constant the client never chose. The ceiling is therefore the sequence, and the
budget reports what the reply actually ran under.

Replaying a transcript has one rule and one switch. An assistant turn that arrives
with reasoning text is rendered with that reasoning block; one that arrives without
it is rendered with no thinking block, because the empty block a chat template
writes for a turn nobody thought in is the shape the model reads as *thought of
nothing*, and a client that never sends thinking back - charmbracelet's does not -
would then replay an assistant that never thinks. `--empty-thinking-blocks`
restores the template-faithful form, one empty block per replayed turn, and exists
so the two prompt shapes can be measured against each other rather than to be
turned on by default; the banner prints which rule is on. A request that does not
think (`reasoning_effort: none`) is the exception: its replayed turns get the empty
block, because that is what they were and what its generation prompt held. Without
it, every next prompt parted from the last one four tokens before that prompt's end,
and such a conversation never reused a token. A turn that did carry
reasoning is replayed with it either way, subject to the request's own
`preserve_thinking`, whose default keeps the whole conversation's reasoning.

What that costs is the other half of the same number: at 74.9 ms a token
(`docs/DESIGN.md` §7) a 4096-token thinking block is 5 minutes of a serialised
engine, 16384 is 20, and a client that asks for the whole window can hold every
other request behind it for hours. That trade belongs to the operator, which is why
it is now a client-side choice instead of a constant in the engine.

The agent loop is the expensive shape, and it is worth pricing before pointing a
client at this: ingesting a prompt token costs the same order as emitting one. One
real conversation from the reference client was 11,758 prompt tokens on its first
request and 11,944 on the tool follow-up, and they took 862 s and 859 s with
`cached=0` on both - fourteen and a half minutes a turn, because the follow-up arrives
with the assistant turn rendered by the client rather than as this engine fed it, which
is not something a sequence carried forward can match. That is what `--turn-cache` is
for: the follow-up goes back to where the two prompts still agreed and reads only what
the client added on top. `make prefix` measures that shape on this checkpoint - a
102-token second turn that re-renders the first answer took 8.801 s read from the
beginning and 3.884 s put back at token 71, 8.9 ms of copying, and the same sixteen
token ids either way. Extrapolated to the follow-up above, 11.7 thousand tokens not read
at 74.9 ms is 875 s against the 859 s it measured; that last sentence is arithmetic, the
two-turn numbers are the measurement, and one half of the claim without the other half
is a fast wrong answer (`docs/DESIGN.md` §7).

## Watching it work

Started from a terminal, `qe-serve` draws a panel over its own stdout and updates it as
the numbers move: how far through the prompt the engine is right now, how many tokens
the answer has reached and at what rate, what the process has done since it started, and
what the turn cache is holding.

One frame of it, mid-ingestion, on the 80x25 terminal it is laid out for (seventeen of the
twenty-four rows it may use; a shorter screen drops the history, then the rules, the trend
and the bar, and keeps the header and the two phase rows):

```
 qe2  Qwen4-35B-A3B · Q8_0 · 128k ctx · ram+thp · :8199              up 3m29s
 ──────────────────────────────────────────────────────────────────────────────
 INGEST ⠙  17,188/23,463 tok   73%                    86.7 tok/s · 1m12s left
           █████████████████████████████████████████████████▉
 EMIT   ▸       0 tok ·   0.0 tok/s · 200.0 s                       chat c00003
 trend  ▸  ▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆             peak 107 in
 ──────────────────────────────────────────────────────────────────────────────
 total     62 ingested · 96 emitted · 3 requests · 62 reused
 cache     2 of 36 rewind points · 229 MiB · 1 hit · snapshot 3.9 ms
 ── recent ────────────────────────────────────────────────────────────────────
 qe: chat b90001 13:49:01  in 62+0 69.5 t/s  out 48 16.0 t/s  length
 qe: chat bd0002 13:49:04  in 0+62 cached  out 48 15.3 t/s  length
```

In colour it has one accent per half: everything about reading a prompt is **#66CCFF** -
the bar on a dark track, the INGEST label and its spinner while it reads, the `in` half of
the history rows - and everything about writing an answer is its warm complement, amber.
A finished prompt's bar stays, muted. The rest is grey, and a history row ends green
(`stop`, `tool_calls`), amber (`length`) or red. The palette is 24-bit on terminals that
say so (`COLORTERM`) and on xterm, the 256-colour cube where `TERM` asks for it
(`QE_UI_256=1` forces it), and the sixteen ANSI colours otherwise; `NO_COLOR` turns it off.
The bar fills to the eighth of a cell, so its 68 cells are 544 positions. The Linux
console, whose font has no braille or eighth blocks, gets half blocks and a quadrant
spinner, and a non-UTF-8 locale gets ASCII throughout. All of it is drawn by the panel's
own thread from counters the engine already keeps, and a row is only rewritten when it
changed, so the panel costs a request nothing.

What each number is, because the panel used to print two that were not what they said:

- **INGEST tok/s** is prompt tokens read over the seconds spent reading them: while a
  prompt is in hand, a window over the last three seconds, so a prompt that slows as its
  context grows says so as it happens; once it is read, the average over the whole
  prompt. Tokens the turn cache supplied are not counted as read. `left` is the rest of
  the prompt at the current rate. The bar moves layer by layer inside a 512-token chunk
  (`qe_forward_set_progress_fine`: tokens carried by the layers done so far, never an
  estimate), so it advances several times a second instead of once every eight.
- **trend** is the last minute, one column a second (each the average of the last three
  seconds, so a steady rate draws as a line): blue for a second spent reading a prompt and
  amber for one spent answering, each scaled to its own peak, which the row's right end
  prints. It only advances while a request is in hand, so an idle panel stands still.
- **EMIT tok/s** is answer tokens over the seconds since the first of them, not since
  the request arrived: the old figure divided the answer by its prompt's ingestion as
  well, which is how a 15 tok/s answer after a long prompt was drawn as 0.3.
- **passes/s and ms/pass are gone.** They counted prompt tokens and answer tokens on one
  clock, which matches neither half.
- The history row is the request in one line that fits: its id's last six characters,
  the time, `in` as tokens read + tokens reused and the read rate, `out` as tokens and
  their rate, and how it finished. The full stderr line below is unchanged.

Rates are recomputed twice a second and held in between, so the digits do not churn;
the request clock is the only field that ticks every frame. Every row is composed to the
width the terminal reports - the bar takes what the numbers leave, the request id is the
first thing to be cut and is marked when it is - and nothing is drawn in the last column.

The panel exists because an agent prompt holds the engine for minutes before a byte
goes out, and until now the only evidence during that time was that the process still
existed. That is the difference between `ingesting 6,024 of 11,758` and `hung`, and
74.9 ms per token of prompt (§7) means the question gets asked. `--ui off` silences it,
`--ui on` forces it, and the default is to draw only when stdout is a terminal - which
is the same test that decides where the per-request log line goes, so a redirected
server is exactly the server that has always been: no escape sequences, one line per
reply on stderr, and `make http` byte-identical to what it was. `make ui` asserts both
halves, on a pty and into a file, and the half on a pty asserts the rendering
properties too - every frame beginning on the row the last one began on, no row
appearing twice, no row past the reported width, one full repaint per resize - which is
how the crawl this panel used to have got fixed rather than looked over.

Nothing a model wrote is ever drawn. The counters are integers, the request ids are
made in `src/serve.c`, and the history lines come from the request log, which has
never carried reply text; every byte is scrubbed again on the way to the screen, for
the reason in `AGENTS.md`.

One line per reply, and it carries the whole shape of the turn:

```
qe: chat chatcmpl-6af879a10003 prompt=11758 cached=11744 agreed=11744 dropped=0 answer=186 passes=11944 752.10 s 0.25 tok/s 15.9 passes/s content=742 thinking=1810 calls=1 finish=tool_calls stream
```

`content`, `thinking` and `calls` are what the turn was made of - answer bytes,
reasoning bytes, tool requests - and they are there for the one failure a client
cannot report for itself: charmbracelet's client discards an assistant message that
holds neither answer text nor a tool request and says nothing to the user. A turn
that reasoned at length and never closed its thinking block is exactly that case,
because text before the block closes leaves as reasoning and cannot be recalled into
the answer. So a turn that finished holding nothing a client could have shown - no
content, no calls, not cut short by a budget, reader still connected - prints a
second line:

```
qe: WARN chat chatcmpl-6af879a10004 finished with no answer and no tool call: 1912 thinking byte(s), 311 token(s), finish=stop. A client that discards an empty assistant message shows this turn as nothing happening
```

That is the difference between "the work happened and the client did not draw it"
and "the model answered with a thought", and only the second is a model problem.

## Where a stream stops waiting

A stream whose reader stops reading is dropped rather than waited for: 30 seconds
on a full send queue, and the queue is 64 KB - about a minute of deltas - precisely
so that the timeout is reachable within a turn. A bigger queue is not safer: with
the host's 4 MiB default a reader that stopped reading absorbed a whole 2631-token
answer (435 KB of stream) and the engine generated to the end of the turn for
nobody, and a quarter megabyte was only marginally better because Linux doubles
what you ask for. The reason to bound it is not politeness - generation is
serialised, so an undetected dead reader is the engine producing tokens nobody will
read while every other request queues behind it.

## Pointing crush at it

One key in crush's config is load-bearing, and its absence reads as a broken
server. `options.request_timeout` bounds each LLM request; for a stream it is an
*idle* deadline, reset whenever a parsed stream part arrives (`internal/agent/
request_timeout.go`), and unset means `DefaultRequestTimeout` - 120 seconds
(`internal/config/config.go`). Fourteen minutes of ingestion emits no part, so the
turn dies at exactly 120 s with `LLM stream received no data for 2m0s`, in the UI as
*The model stopped sending data for 2m0s*, while this engine is still reading the
request it was given. Nothing this server writes fixes that: a deadline credited per
parsed part is credited nothing by an empty delta or an SSE comment, which was
measured before it was concluded (both against a 3 s deadline, both unfinished, see
`docs/DESIGN.md` §7). Say it in the config instead - `3600` for one hour, `0` to
switch it off:

```json
{
  "$schema": "https://charm.land/crush.json",
  "options": { "request_timeout": 3600 },
  "disable_default_providers": true,
  "providers": {
    "qe": {
      "name": "qe",
      "base_url": "http://127.0.0.1:8097/v1",
      "type": "llamacpp",
      "auto_discover_models": true,
      "api_key": "qe"
    }
  }
}
```

`type` is the second half of the story. The `llamacpp` provider has an enricher that
asks `GET /v1/models` for `data[].meta.n_ctx`, falling back to `n_ctx_train`, so the
window this process opened with becomes the window the client plans with and
`context_window` never has to be written down. `openai-compat` - what you get when
the key is omitted - has no enricher, so the window stays 0, and 0 means no auto
summarisation and a context meter that reads nothing. A `context_window` written by
hand has to be that number or smaller: a client that believes a smaller one trims
history this engine would have taken. `default_max_tokens` is worth 16384-32768 - a
turn that ends in a tool request does not fit in 4096, and on an engine that ingests
at 74.9 ms a token at full context - 59 at a prompt of a thousand - the whole window is
a 5.5 hour turn. `make probe-discover` drives
exactly the block above, with no model named and no window named, and `make
probe-crush` the same client with both written by hand - both against the selftest
engine in seconds. `tools/probe_crush.py` is also the harness that catches a reply
that forgets `finish_reason`, which makes fantasy retry the same minutes-long
request four times.

The third thing it catches is an id handed out twice. A tool request's id is the
only handle a client has for the call: it keys the block of interface the call is
drawn into and the table its result is filed back under, and a client holds both for
the length of a *conversation*, not of a reply. Numbering calls from 0 in every turn
therefore costs two things at once, and both were reproduced against the real client
by replaying one recorded reply as two turns of one conversation: with `call-0` in
both, a single tool block appears whose name changes under the reader and no second
one ever does, and the results collapse to whichever `call-0` was read last; with
distinct ids, two blocks appear, each keeping its own result. So call ids are built
from the id of the request that produced them (`qe_turn_set_id_prefix`, which makes
them unique per request and per process), and every `tool_calls` delta carries the
`index` a reader accumulates a call's arguments under, which is how a second call in
one turn stays a second call.

Three things the client's own log said, and what changed for each
(`~/.crush/logs/crush.log` is where to look):

- `Malformed tool call JSON from provider, replacing with empty object` on every
  `job_output`. Crush names background shells `001`, `00A`, and a value that only
  looked like a number went out as `{"shell_id":001}`, which no strict parser takes.
  Arguments are now typed by the request's own `tools[]` schema: a `string`
  parameter is the text the model wrote, byte for byte - the indentation an edit's
  `old_string` needs included, which used to be trimmed - and everything else is
  re-serialised as strict JSON.
- A sub-agent that ran for minutes and handed back `Sub-agent completed but produced
  no text output`. Crush returns the text of the sub-agent's last turn, and that turn
  was 36 KB of reasoning that closed the turn without ever closing its thinking
  block. Two causes, both fixed: a request with no `temperature` was decoded
  greedily instead of at the checkpoint's own `general.sampling.temp`, and greedy
  reasoning is where a thinking block goes round in circles; and a turn that closes
  inside its reasoning with nothing else said now reports that reasoning as its
  answer (`qe_turn_token` in `src/chat.h`).
- `dropping empty assistant message` by the hundred: the same reasoning-only turns,
  dropped from every later prompt. They no longer occur once the answer is rescued.

The prompt is now the model's own template, byte for byte. `qe` renders the chat
template by hand, and a Jinja rendering of the checkpoint's template (applied the way
transformers and llama.cpp apply it) found two differences on every crush prompt: the
tool schemas were written with Jinja's stock `tojson` - keys sorted, no spaces,
`& < > '` and non-ASCII escaped - where training used `json.dumps` (the client's key
order, `", "` and `": "`, the characters themselves); and every replayed tool call
that followed a reasoning block with no text was preceded by one newline too many.
Both are fixed, a 49,312-character crush prompt from a real session now renders
identically to the template, and `bench_chat` holds the bytes. The one remaining
deliberate difference is `--empty-thinking-blocks`: an assistant turn sent with no
reasoning renders no block unless that switch is on or the request does not think,
where the template always writes an empty one; crush sends reasoning with every turn,
so it does not meet it.

A tool call is opened to the client as soon as the model has written its function's
name, and its arguments follow, whole and schema-typed, when its block closes. crush
draws the call when it opens, so a `write` of a 44-line file shows at 3.3 s instead of
at 33 s when the arguments are done. A call that was opened and whose block never
closes ends the reply with `finish_reason: length`: fantasy fills in `{}` and runs any
call it was opened on unless the reply says it was truncated, and a call nobody
finished writing must not run (`qe_turn_aborted`).

Absent `temperature` now means the server's default: `--temp X` when given, the
checkpoint's otherwise. Send `"temperature": 0` (crush: per-model `temperature`) for
the old greedy behaviour.

Two smaller things worth knowing from the same run. The banner prints the window it
actually opened, because the default is the checkpoint's trained length and is
therefore invisible on the command line:

```
qe: context: 1048576 tokens of 1048576 trained
qe: stream keepalive: an SSE comment every 15000 ms of silence
qe: thinking replay: every assistant turn keeps its block, empty when it carried none (the Qwen4 template)
```

The keepalive line names a comment, written on a timer while the engine is busy
with a prompt, so that the stream is still producing bytes the client can read even
though it has nothing to say. It exists to notice a reader that went away inside a
minutes-long ingestion - otherwise the whole turn is generated for nobody, at
5.44 GiB of DRAM traffic a token - and it is off (`--sse-keepalive-ms -1`) if that is
worth less than the bytes. It is a comment rather than an empty `"delta": {}` chunk
because the two are equal against a client's idle deadline and unequal everywhere
else: a comment is parsed and never reaches the message assembler, while an empty
delta is a data frame that a client is entitled to finalise as an empty message -
which is one way for a turn to arrive as nothing. Every `text/event-stream` head
therefore also says `Cache-Control: no-cache` and `X-Accel-Buffering: no`, because
one intermediary that buffers the stream delivers the whole turn at the end, which
looks to the reader exactly like an engine that is not answering. The keepalive is
not a fix for the deadline above, and it is not what makes a long transcript fit:
when prompt and answer do not both fit the window, the front of the prompt is
dropped, which used to happen silently and now comes back as `qe.measured.dropped`
and `dropped=` in the request log, so a turn that lost the system prompt says so.

When a client shows nothing for a reply the engine knows it wrote, read the client's
own source rather than guessing at it: a Go module proxy will serve the exact
revision a binary was built from, with the `+dirty` suffix dropped.

```sh
go version -m "$(command -v crush)" | grep -m1 'charmbracelet/crush'
# mod  github.com/charmbracelet/crush  v0.97.2-0.20261002085448-73d1a50a8b07+dirty
curl -o /tmp/crush.zip \
  https://proxy.golang.org/github.com/charmbracelet/crush/@v/v0.97.2-0.20261002085448-73d1a50a8b07.zip
```

The `+dirty` suffix is the build's, not the proxy's, and comes off before the URL.

That is how the id rule above was found: three lines of the client's interface code
say that a tool call's block is looked up, stored, and filed by its id, which is the
whole of why a reused id draws nothing. `make ui-crush` is the other half of the
method - `tools/replay_sse.py` records one real reply and hands it back byte for
byte, so a client reproduces in the time it takes to type a prompt and costs no
inference, and `tools/test_ui_crush.py` reads three accounts of the same run: the
terminal's bytes, the rows the client stored, and its own log. The rows are the ones
that look fine. `make ui-crush-live` is the same tool against an engine that is already
serving a checkpoint, typing one prompt per turn and waiting for the terminal to go
quiet between them, which is the shape the bug needed: one turn per call, two turns,
and the assertion that both calls were drawn.

## Layout

```
src/mem.c        staging arenas (anonymous, THP, hugetlb), thread pool, qe_fuse deadline
src/gguf.c       split-GGUF reader: whole checkpoint into RAM at open, then mlock; row views
                 of the fused Qwen4 matrices under their split names
src/kern*.c      quantised GEMV (Q8_0/Q6_K/Q4_*/IQ4_NL, IQ3_S/IQ4_XS)
src/layer.c      the elementwise half of a layer: norms, gates, rope, silu
src/forward.c    qwen4exp itself: hyper-connections, delta-net, indexer+attention, MoE, PLE
src/ple.c        n-gram engram: row hashing over the 160 M-row table, gather and decode of
                 IQ4_NL/Q5_1/Q8_0/BF16 rows, async FIFO
src/moe.c        routed expert pipeline over a (experts, N, K) pool
src/tok.c        the checkpoint's own byte-pair encoder, and its special tokens
src/sampler.c    temperature/top-k/min-p/top-p and the greedy path
src/mtp.c        speculative draft/verify loop with rejection sampling
src/json.c       parser + base64 for request bodies
src/http.c       HTTP/1.1, thread-per-connection, SSE
src/engine.c     the one seam between HTTP and a model
src/turns.c      which rewind point a turn goes back to, and which one a new point may
                 take a slot from
src/serve.c      OpenAI-shaped endpoints
bench/           kernels, gemv against the checkpoint, MoE, MTP, JSON, the scorer, the
                 rewind cache
tools/           HTTP smoke test, fuzz pass, table generator, the oracle, the
                 context-cost sweep, a redacting log viewer, and the client that
                 drives a real agent (`probe_crush.py`)
```

## Is it a model?

One checkpoint at a time, because 56 GiB each plus qe2's copies on a 125 GiB box leaves
no room to measure honestly, and the reference engine is only ever run while qe2 is not
loaded. The reference is upstream llama.cpp built on this host
(`cmake -B build -DGGML_NATIVE=ON && cmake --build build --target llama-server`, then
`PATH=<build>/bin:$PATH`):

```sh
make oracle CORPUS=/tmp/llama-ref.txt   # reference text + its per-position logprobs
make score  CORPUS=/tmp/llama-ref.txt SCORELOG=/tmp/score.log
make cmp    ORACLE=/tmp/llama-logprobs.tsv SCORELOG=/tmp/score.log
```

`make cmp` prints qe's per-token nll next to the reference's for the same token
ids, and marks the positions where the reference is confident. That per-position
comparison is the only instrument that decides anything here: 64 tokens of prose
contain positions the reference itself cannot predict, and an aggregate over them
ranks readings the wrong way round - it is how "delete the PLE" once looked like
the answer. [docs/qe/AUDIT.md](docs/qe/AUDIT.md) is qe's record of how each reading was
settled; [ideas.md](ideas.md) records the readings qe2 changed and why.

Every number in this repository is a measurement on this host, and every
measurement names the command that produces it.
