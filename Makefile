# me - nemochonk (Mistral 5 Nano) inference engine, carried over from qe2
#
# Note on -march=native: this host is a Core Ultra 7 265 (Arrow Lake-S), where
# AVX-512 is fused off in silicon, so the ISA actually available is
# AVX2 + FMA + F16C + AVX-VNNI + BMI2. Getting this right is not pedantry:
# building for a generic -mavx512f target produces SIGILL at runtime here, and
# building without -mf16c makes the fp16 dequant path roughly 3x slower.

CC      ?= clang
ARCH    ?= -march=native
OPT     ?= -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast \
           -funroll-loops -fomit-frame-pointer -fno-plt
CFLAGS  += -std=gnu17 -g $(ARCH) $(OPT) -Iinclude -Isrc -pthread -Wall -Wextra \
           -Wno-unused-parameter -Wshadow -Wno-format-truncation
LDFLAGS += -pthread -lm -ldl

# Every recipe here is a fuse, and this is what makes one a fuse rather than a
# suggestion: plain `timeout` sends SIGTERM and then waits for the child for as
# long as it likes - a process blocked in a syscall, catching the signal, or
# wedged in a thread join never notices, and the run is remembered as "the test
# hung" instead of "the test failed". -k escalates to SIGKILL, so the worst case
# any target here can cost is its own number plus the grace.
KILLGRACE ?= 10
TO := timeout -k $(KILLGRACE)

# CORE is everything the micro-benchmarks need. Keeping it separate means
# `make fast` still builds and runs when the engine layers are mid-edit. The
# tokenizer belongs here too: it reads metadata only, so a bench can hold real
# tokens without pulling in the serving stack. The n-gram drafter belongs here for
# the same reason - it reads no weights and no checkpoint, only tokens.
CORE := src/mem.c src/gguf.c src/kern.c src/kern_iq.c src/kern_mx.c src/layer.c src/nc.c src/tok.c \
        src/sampler.c src/draft.c src/vision.c
ENG := src/json.c src/mtp.c src/http.c src/chat.c src/engine.c src/serve.c src/tui.c \
       src/turns.c
COREOBJ := $(CORE:.c=.o)
ENGOBJ := $(ENG:.c=.o)
BIN := bin/me-bench-mx bin/me-bench-nc bin/me-tok bin/me-bench-kern bin/me-bench-mtp bin/me-bench-json \
       bin/me-bench-chat bin/me-bench-sample bin/me-bench-turns bin/me-bench-pool bin/me-bench-tok \
       bin/me-bench-alu bin/me-bench-serve

.PHONY: template all clean test fast mx mx-check mtp json chat sample pool turns tok tokcmp http spec serve score oracle cmp report demo sanitize alu probe probe-selftest probe-crush probe-crush-ckpt probe-discover shutdown ui ui-crush ui-crush-live ui-crush-dup decode

all: $(BIN) bin/me-serve

bin:
	@mkdir -p bin

bin/me-bench-kern: $(COREOBJ) bench/bench_kern.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_kern.c $(LDFLAGS)

bin/me-bench-mx: $(COREOBJ) bench/bench_mx.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_mx.c $(LDFLAGS)

bin/me-bench-nc: $(COREOBJ) bench/bench_nc.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_nc.c $(LDFLAGS)

bin/me-tok: $(COREOBJ) bench/me_tok.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/me_tok.c $(LDFLAGS)

tokcmp: bin/me-tok
	$(TO) 300 python3 tools/tok_cmp.py $(MODEL)

mx: bin/me-bench-mx
	$(TO) 120 ./bin/me-bench-mx

# Links src/mtp.c, which is the only engine layer with no dependency on the
# checkpoint, so the control loop stays testable while the model does not exist.
bin/me-bench-mtp: $(COREOBJ) src/mtp.o bench/bench_mtp.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) src/mtp.o bench/bench_mtp.c $(LDFLAGS)

bin/me-bench-json: src/json.o bench/bench_json.c | bin
	$(CC) $(CFLAGS) -o $@ src/json.o bench/bench_json.c $(LDFLAGS)

# The sampler takes a float array and a struct, so its contract is testable with
# no checkpoint and no vocabulary: which ids are reachable, the order the three
# filters run in, and that the top candidate survives all of them.
bin/me-bench-sample: $(COREOBJ) bench/bench_sample.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_sample.c $(LDFLAGS)

# The conversation contract. The stream parser is driven by ids, so its cases run
# with no vocabulary at all; the renderer is checked against the file's real
# control tokens when CHAT_MODEL names a checkpoint (metadata only, never
# weights), which is why `make test` runs it bare and `make chat
# CHAT_MODEL=$(CHECKPOINT)` runs the whole thing.
# The chat renderer against the checkpoint's own Jinja template, byte for byte
# (`make template`; reads the vocabulary and the template, never a weight).
bin/render_dump: $(COREOBJ) src/json.o src/http.o src/chat.o tools/render_dump.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) src/json.o src/http.o src/chat.o tools/render_dump.c $(LDFLAGS)

bin/me-bench-chat: $(COREOBJ) src/json.o src/http.o src/chat.o bench/bench_chat.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) src/json.o src/http.o src/chat.o bench/bench_chat.c $(LDFLAGS)

# The park/wake handshake of the thread pool, which needs no checkpoint and
# hangs rather than failing, so it runs under a fuse.
bin/me-bench-pool: $(COREOBJ) bench/bench_pool.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_pool.c $(LDFLAGS)

# Whether a step is limited by the memory controller or by the arithmetic in front
# of it, and what each core class is worth: the same bytes walked four ways - the
# shipped Q8_0 kernel, a byte-only read, an integer vpdpbusd dot, and bf16 - once
# per named set of cpus. `--cpus 0-7` is the performance half of a Core Ultra and
# 8-19 the efficient half; with no --cpus the pool is the engine's default, which
# names no cpus and so pins nothing. Seconds per row, no checkpoint.
ALU_REPS ?= 3
bin/me-bench-alu: $(COREOBJ) bench/bench_alu.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_alu.c $(LDFLAGS)

bin/me-bench-tok: $(COREOBJ) bench/bench_tok.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) bench/bench_tok.c $(LDFLAGS)

bin/me-serve: $(COREOBJ) $(ENGOBJ) src/main.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) $(ENGOBJ) src/main.c $(LDFLAGS)

# The same question a server asks and a forward bench never does: not how long one
# prompt takes but when the request behind it sees a first character. Driven through
# the engine's own request entry, one thread per client, on the theory that the
# queue in front of the network is part of the network.
bin/me-bench-serve: $(COREOBJ) $(ENGOBJ) bench/bench_serve.c | bin
	$(CC) $(CFLAGS) -o $@ $(COREOBJ) $(ENGOBJ) bench/bench_serve.c $(LDFLAGS)

# The eviction policy on its own, and that is the point: no forward pass, no
# checkpoint, no state to copy, so the 30-turn conversation replay below costs
# microseconds instead of the minutes `make prefix` costs.
bin/me-bench-turns: src/turns.o bench/bench_turns.c | bin
	$(CC) $(CFLAGS) -o $@ src/turns.o bench/bench_turns.c $(LDFLAGS)

%.o: %.c include/me.h src/kern.h src/nc.h src/uni_table.h src/http.h src/json.h src/chat.h src/tables.h src/tui.h \
     src/turns.h
	$(CC) $(CFLAGS) -c -o $@ $<

# Fast checks only: kernel correctness and bandwidth on synthetic data. Runs in
# a few seconds and never touches the 56 GiB checkpoint, so it stays cheap
# enough to run after every kernel edit.
fast: bin/me-bench-kern
	$(TO) 90 ./bin/me-bench-kern 60 16

# Control-loop tests: microseconds, and the only thing standing between a
# speculation bug and fluent wrong output.
mtp: bin/me-bench-mtp
	$(TO) 60 ./bin/me-bench-mtp

# Request parsing: escapes, data URLs, and the rejections.
json: bin/me-bench-json
	$(TO) 60 ./bin/me-bench-json

# Request rendering and reply parsing. Runs in milliseconds and never reads the
# checkpoint unless CHAT_MODEL says which file's vocabulary to look at.
CHAT_MODEL ?=
chat: bin/me-bench-chat
	$(TO) 60 ./bin/me-bench-chat $(CHAT_MODEL)

# Which token comes back when the temperature is not 0. The distribution's shape
# is what is pinned, so this is the test that catches a filter that moved.
sample: bin/me-bench-sample
	$(TO) 60 ./bin/me-bench-sample

# Which rewind point a turn goes back to, and which one a new point may take a slot
# from. Thirty turns of a coding agent's conversation against caches of four, twelve
# and one point, plus the budget arithmetic, in microseconds and without a
# checkpoint. This is the gate that was missing when a four-point cache - two turns -
# shipped as though it were a policy: `prefix` asks the same questions of the real
# model and costs minutes and the checkpoint to do it.
turns: bin/me-bench-turns
	$(TO) 60 ./bin/me-bench-turns

# The pool with its workers parking between dispatches. A lost wake-up shows up
# as a decode step that never returns, so this is the cheap version of that: same
# handshake, no checkpoint, and a timeout that turns a hang into a failure.
#
# It also owns the thread-count measurement: "all" is every cpu in the affinity
# mask, "auto" is the engine's default (one core short). The hot-dispatch median
# of the two differ by tens of microseconds, which at the ~800 dispatches a token
# makes is tens of milliseconds a step.
POOL_GAP ?= 120
pool: bin/me-bench-pool
	$(TO) 200 ./bin/me-bench-pool all $(POOL_GAP)
	$(TO) 200 ./bin/me-bench-pool auto $(POOL_GAP)

# One core alone tells you the per-core limit; the two halves tell you whether
# twelve slow cores add bandwidth; the last two rows are what the engine does
# today, pinned by hand against the pool it actually builds.
alu: bin/me-bench-alu
	$(TO) 300 ./bin/me-bench-alu --cpus 0    --reps $(ALU_REPS)
	$(TO) 300 ./bin/me-bench-alu --cpus 8    --reps $(ALU_REPS)
	$(TO) 300 ./bin/me-bench-alu --cpus 0-7  --reps $(ALU_REPS)
	$(TO) 300 ./bin/me-bench-alu --cpus 8-19 --reps $(ALU_REPS)
	$(TO) 300 ./bin/me-bench-alu --cpus 0-18 --reps $(ALU_REPS)
	$(TO) 300 ./bin/me-bench-alu --reps $(ALU_REPS)
	@echo '   the recurrent state at its own size: an in-place read-and-write, ordinary'
	@echo '   store against streaming store. The gap is what a non-temporal store could'
	@echo '   buy the block stage, and docs/DESIGN.md 14 is the arithmetic it answers.'
	$(TO) 300 ./bin/me-bench-alu --span 128 --inner 4 --reps $(ALU_REPS) \
	  --kernels read,state,statent

# The tokenizer against the checkpoint's real vocabulary: exact round trips,
# cross-checks against the file's own token ids, and token counts for the kinds
# of prompts the endpoint actually receives. Reads metadata only.
tok: bin/me-bench-tok
	$(TO) 300 ./bin/me-bench-tok $(CHECKPOINT)

# End-to-end HTTP: starts a throwaway selftest server, drives both client
# scripts against it, then shuts it down with SIGTERM (the graceful path, so an
# ASan build would still report leaks). Never touches the checkpoint, so the
# refusal policy and the whole request surface stay exercised without 56 GiB of
# I/O - including --mtp, which is handed the 160 KiB head fixture rather than the
# 2.6 GiB sidecar, so the draft-head fields in /v1/models are asserted on every run.
# PORT=nnnn moves it off 8099, MTP_HEAD=path points it somewhere else.
PORT ?= 8190
MTP_HEAD ?= /tmp/me-http-head.gguf
http: bin/me-serve
	@python3 tools/make_mtp_fixture.py $(MTP_HEAD) >/dev/null
	@./bin/me-serve --port $(PORT) --threads 8 --spec-k 4 --id me-selftest \
	  --mtp $(MTP_HEAD) \
	  >/tmp/me-http-server.log 2>&1 & \
	server=$$!; \
	trap "kill -TERM $$server 2>/dev/null" EXIT; \
	i=0; \
	while [ $$i -lt 40 ]; do \
	  python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.2); sys.exit(s.connect_ex(('127.0.0.1',$(PORT))))" && break; \
	  i=$$((i+1)); sleep 0.25; \
	done; \
	ME_PORT=$(PORT) $(TO) 300 python3 tools/smoke_http.py && \
	ME_PORT=$(PORT) $(TO) 600 python3 tools/fuzz_http.py

# Speculation measured against the network it runs on. The same greedy request is
# answered twice, once with a drafter proposing a window and once a token at a
# time, before either rate is printed.
#
# It runs that comparison twice, against two servers, because one claim cannot cover
# both questions. A window is a chunk, and a chunk takes the ingestion fast paths -
# the chunked projection walk, the int8 recodes, the grouped expert pass - while a
# plain decode step is a `T == 1` pass with none of them. Same model, two
# arithmetics, and greedy decoding parts at the first near-tie, so on the shipping
# settings the two answers are not the same bytes and never will be: what is asserted
# there is that a speculative answer is a *good* answer (the repeating prompt has a
# ground truth, a free-text answer may not be degenerate) and that windows pay, by
# acceptance and by rate. The first server therefore switches every one of those
# paths off, which leaves a row of a window and a decode step with the same
# arithmetic and makes byte-for-byte identity the assertion again - and that is the
# half that matters for correctness, because what it can fail on is the state a
# window leaves behind: the delta net checkpointed per row, and the two conv
# histories that are minimal rings rather than position-addressed caches.
#
# That first server also runs with the turn cache off (`--turn-cache -1`), and it is
# the part of this target that decides whether the state is right at all. With the
# cache on, the plain leg of a pair reads the boundary the speculative leg stored, so
# both sides take the checkpoint as their starting point and a checkpoint that does
# not hold the true state agrees with itself perfectly. Off, both legs start at
# position 0, and the comparison is a draft-and-rewind walk against a walk that never
# left the sequence - the only comparison that can see a boundary that is merely
# self-consistent. The cache is asserted on the second server, where it is on and a
# boundary wrong in that same way shows up as a turn continuing from the wrong place.
#
# Needs the checkpoint (a toy target already proves the rule in `make mtp`), so
# startup is minutes twice over and the fuse is long. CHECKPOINT=... points it at a
# different file, SPEC_PORT=nnnn moves it off 8123.
#
# No `--ctx`, deliberately: the engine's own default is the file's `n_ctx_train`, and
# the window a draft occupies is charged against that capacity (`mt <= ctx - np -
# spec_k`), so a run that narrowed it would be measuring a context the server never
# serves. A client like Charm Crush plans its turns against the trained window, and
# this is the test that would notice if speculation did not fit inside it.
SPEC_PORT ?= 8123
spec: bin/me-serve
	@run_spec() { \
	  mode=$$1; shift; \
	  extra=; \
	  if [ "$$mode" = exact ]; then \
	    ME_CHUNK=1 ME_MOE_GROUP=0 ME_MOE_CO=0 ME_PROJ_MB=0 ME_I8_PROJ=0 \
	    ME_I8_FLAT=0 ME_I8_MOE=0 ME_I8_RS=0 ME_I4_DENSE=0 ME_I4_HEAD=stored; \
	    export ME_CHUNK ME_MOE_GROUP ME_MOE_CO ME_PROJ_MB ME_I8_PROJ ME_I8_FLAT \
	      ME_I8_MOE ME_I8_RS ME_I4_DENSE ME_I4_HEAD; \
	    extra="--turn-cache -1"; \
	  else \
	    unset ME_CHUNK ME_MOE_GROUP ME_MOE_CO ME_PROJ_MB ME_I8_PROJ ME_I8_FLAT \
	      ME_I8_MOE ME_I8_RS ME_I4_DENSE ME_I4_HEAD; \
	  fi; \
	  ./bin/me-serve --model $(CHECKPOINT) --stage ram --port $(SPEC_PORT) \
	    $$extra $$@ >/tmp/me-spec-$$mode.log 2>&1 & \
	  server=$$!; \
	  i=0; \
	  while [ $$i -lt 600 ]; do \
	    python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(s.connect_ex(('127.0.0.1',$(SPEC_PORT))))" && break; \
	    kill -0 $$server 2>/dev/null || break; \
	    i=$$((i+1)); sleep 1; \
	  done; \
	  ME_PORT=$(SPEC_PORT) ME_SPEC_MODE=$$mode $(TO) 1800 python3 -u tools/spec_ab.py; \
	  rc=$$?; \
	  kill -TERM $$server 2>/dev/null; \
	  while kill -0 $$server 2>/dev/null; do sleep 2; done; \
	  return $$rc; \
	}; \
	rc=0; \
	run_spec exact || rc=1; \
	run_spec fast || rc=1; \
	exit $$rc

# The live panel, asserted by giving it a terminal. It decides whether to exist by
# asking whether stdout is a tty, and every other harness here redirects stdout to a
# file - so both answers need covering: a panel that drew into a log would corrupt
# `make http`, and one that never drew on a real terminal nobody would ever see.
# A pty is the only way to ask, hence python rather than a shell recipe.
UI_PORT ?= 8092
ui: bin/me-serve
	$(TO) 300 env ME_PORT=$(UI_PORT) python3 -u tools/test_ui.py

# What the client draws, asserted by giving it a terminal. A tool request that is
# parsed, executed and stored but never drawn is indistinguishable from a model that
# acted on its own, and only the bytes a terminal receives can tell them apart - so
# this replays recorded replies (`tools/testdata/replies`, captured from this engine
# by `tools/replay_sse.py --record-to`) at a throwaway client and reads three accounts
# afterwards: the terminal, the client's own session rows, and its log. No weights and
# no inference, because a reply that is already on disk is the same reply: the point is
# that a few bytes of framing are being looked at, and nothing that stages 56 GiB of
# weights is a comfortable way to do that. Skips, without failing, where crush is not
# installed.
UI_CRUSH_PORT ?= 8157
ui-crush:
	$(TO) 400 env PYTHONUNBUFFERED=1 python3 -u tools/test_ui_crush.py \
	  --port $(UI_CRUSH_PORT) \
	  --reply tools/testdata/replies/turn0-tool-first.sse \
	  --reply tools/testdata/replies/turn1-tool-second.sse \
	  --reply tools/testdata/replies/turn2-answer.sse \
	  --expect-calls 2 --must-draw-final FIRSTCALLMARK --must-draw-final SECONDCALLMARK \
	  --prompt "run the two commands we talked about, one at a time, then tell me they finished"

# The same assertions with a real model answering, which is the only way to see what
# was reported: two turns of one conversation, each asking for one command, where the
# second turn's call used to be parsed, executed, stored and never drawn, because the
# id it arrived with was the id the client already had a block under. That needs a
# checkpoint, and a checkpoint takes minutes to stage, so this points at an engine that
# is already up rather than starting one, and a turn is waited for by watching the
# terminal go quiet rather than by a sleep. `--max-tokens` is a reasoning model's
# number here: a turn that ends in a tool request does not fit in 4096.
UI_CRUSH_LIVE_PORT ?= 8098
ui-crush-live:
	$(TO) 1900 env PYTHONUNBUFFERED=1 python3 -u tools/test_ui_crush.py \
	  --server $(UI_CRUSH_LIVE_PORT) --secs 1800 --send-at 25 \
	  --max-tokens 32768 --expect-calls 2 \
	  --must-draw FIRSTCALLMARK --must-draw SECONDCALLMARK \
	  --prompt "Use the bash tool to run exactly this one command: echo FIRSTCALLMARK" \
	  --then "Use the bash tool to run exactly this one other command: echo SECONDCALLMARK"

# The same run against the bytes this engine used to write: the two turns above with
# their call ids numbered from 0 inside each reply, which is what a client that looks a
# tool call up by its id cannot tell apart from a single call that keeps being renamed.
# The point of this target is that it fails - the assertion in `ui-crush` is only
# evidence if something old makes it go red - so the recipe inverts the result and
# wants the id check specifically, not any other reason a run went wrong.
UI_CRUSH_DUP_PORT ?= 8158
ui-crush-dup:
	@$(TO) 400 env PYTHONUNBUFFERED=1 python3 -u tools/test_ui_crush.py \
	  --port $(UI_CRUSH_DUP_PORT) \
	  --reply tools/testdata/replies/legacy-duplicate-ids-turn0.sse \
	  --reply tools/testdata/replies/legacy-duplicate-ids-turn1.sse \
	  --reply tools/testdata/replies/legacy-duplicate-ids-turn2.sse \
	  --expect-calls 2 >/tmp/me-ui-crush-dup.log 2>&1; \
	rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  echo 'FAIL the duplicate-id control passed, so the id check is not asserting anything'; exit 1; \
	fi; \
	if grep -q 'FAIL no two tool calls were handed the same id' /tmp/me-ui-crush-dup.log; then \
	  echo 'PASS the duplicate-id control fails the id check, which is what makes ui-crush evidence'; \
	else \
	  echo 'FAIL the control went wrong for some other reason:'; tail -8 /tmp/me-ui-crush-dup.log; exit 1; \
	fi

# Shutting down with a request in flight. Closing the listener is the easy half, and
# the two ways to get the rest wrong are a use-after-free of an engine a request
# thread is still inside and a server that never dies and keeps the port with it.
# Asserted without a checkpoint by holding a request open on a body that never
# finishes, which is the same position a generation is in as far as shutdown cares.
# SHUTDOWN_GRACE=nnn moves the deadline the server is started with.
SHUTDOWN_PORT ?= 8098
SHUTDOWN_GRACE ?= 3
shutdown: bin/me-serve
	$(TO) 300 env ME_PORT=$(SHUTDOWN_PORT) ME_GRACE=$(SHUTDOWN_GRACE) \
	  python3 -u tools/test_shutdown.py

# The same surface against the real checkpoint: that a checkpoint engine generates
# instead of refusing, that the sampler knobs change the draw on that path (the
# selftest engine cannot show this - it speculates, and speculation applies no
# filters), and that a bad value is a 400 naming the knob. This pays the one-time
# load, so it is a tool and not part of `make test`.
probe: bin/me-serve
	$(TO) 1800 env ME_PORT=$(PORT) python3 tools/probe_ckpt.py $(CHECKPOINT)

# The probe is a client, and a client bug costs a twelve minute load to notice, so
# the same file runs against the selftest engine first: everything about the HTTP
# layer is asserted for real, only the four knob-semantics checks need logits.
probe-selftest: bin/me-serve
	$(TO) 300 env ME_SELFTEST=1 ME_PORT=$(PORT) python3 tools/probe_ckpt.py

# The client this server exists for, driven for real. A throwaway config, a
# recording proxy, and one ask that only succeeds if crush streamed an answer, got
# a tool request back, ran its tool, and reported the result. Against the selftest
# engine the tool checks skip (that generator has no control tokens to emit), so
# it asserts the stream contract and nothing else. CRUSH_PORT is the server; the
# proxy listens on the next port, so keep both clear of a running engine.
CRUSH_PORT ?= 8093
probe-crush: bin/me-serve
	$(TO) 600 env ME_SELFTEST=1 ME_PORT=$(CRUSH_PORT) python3 tools/probe_crush.py

# The config an operator does not have to hand-tune: no model list, no
# context_window, provider type `llamacpp` - so crush lists /v1/models and reads
# the window out of the shape it looks for. Fails loudly if the answer keeps that
# number to itself.
probe-discover: bin/me-serve
	$(TO) 600 env ME_SELFTEST=1 ME_PORT=$(CRUSH_PORT) ME_PROBE_DISCOVER=1 python3 -u tools/probe_crush.py

# The same against the checkpoint, which is the only way a tool request can appear
# at all. One load, then minutes of prompt: this is a tool and not a test. With a
# server already loaded, ME_EXISTING=1 ME_PORT=that-port skips the load.
probe-crush-ckpt: bin/me-serve
	$(TO) 5400 env ME_PORT=$(CRUSH_PORT) CRUSH_RUN_S=4800 \
	  python3 tools/probe_crush.py $(CHECKPOINT)

# The same request-level checks against an instrumented server. This is the only
# build that can see a one-byte overrun in a request parser or an unaligned load
# in a kernel, and it is a separate binary on purpose: -fsanitize and
# -march=native -O3 do not belong in the same translation unit as a bandwidth
# measurement. SAN_PORT moves it off a port the normal selftest is using.
SAN_PORT ?= 8095
sanitize:
	$(CC) $(CFLAGS) -O1 -fno-omit-frame-pointer -fsanitize=address,undefined \
	  -fno-sanitize-recover=all -static-libasan -o /tmp/me-serve-asan \
	  $(CORE) $(ENG) src/main.c $(LDFLAGS)
	@ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  /tmp/me-serve-asan --port $(SAN_PORT) --threads 8 --spec-k 4 --id me-selftest \
	  >/tmp/me-asan-server.log 2>&1 & \
	server=$$!; \
	trap "kill -TERM $$server 2>/dev/null" EXIT; \
	i=0; \
	while [ $$i -lt 60 ]; do \
	  python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.2); sys.exit(s.connect_ex(('127.0.0.1',$(SAN_PORT))))" && break; \
	  i=$$((i+1)); sleep 0.5; \
	done; \
	ME_PORT=$(SAN_PORT) $(TO) 300 python3 tools/smoke_http.py && \
	ME_PORT=$(SAN_PORT) $(TO) 600 python3 tools/fuzz_http.py; \
	rc=$$?; \
	echo "instrumented server log:"; tail -20 /tmp/me-asan-server.log; \
	exit $$rc

# The checkpoint the serving targets below load (the instruments use MODEL).
CHECKPOINT ?= $(MODEL)
FUSE ?= 2400
THREADS ?= auto

# What two clients cost. Same checkpoint, same engine, but requests instead of
# prompts: one request alone, then two with spacings that bracket the solo wall, then
# four at once, each one timed from arrival to first token and to last. NARROW and
# WIDE are the prompt widths, in tokens, and the answer length is MAX.
serve: bin/me-bench-serve
	$(TO) $$(( $(FUSE) + 900 )) ./bin/me-bench-serve --model $(CHECKPOINT) --threads $(THREADS) \
	  --fuse $(FUSE) --max $(or $(MAX),24) --narrow $(or $(NARROW),512) --wide $(or $(WIDE),2048)

# The measured budget plus whatever the checkpoint says it is, in about a
# second: metadata only, no weight bytes read. MODEL=... adds the checkpoint.
report: bin/me-serve
	./bin/me-serve --report $(MODEL:%=--model %)

# ---- nemochonk instruments (MODEL = volume 1 of the checkpoint) --------------------
MODEL ?= /mnt/data/data/ai-models/llama-cpp/llm/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
MTP ?= /mnt/data/data/ai-models/llama-cpp/llm/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
LLAMA ?= $(HOME)/llama.cpp
CORPUS ?= /tmp/me-corpus.ids
REF ?= /tmp/me-ref.bin
MINE ?= /tmp/me-mine.bin
FROM ?= 1024

# The chat renderer against the checkpoint's own Jinja template, byte for byte.
template: bin/render_dump
	$(TO) 300 python3 tools/check_template.py $(MODEL)

# llama.cpp's per-position log-softmax over $(CORPUS) (token ids, e.g. llama-tokenize
# --ids), positions from $(FROM) on. Never at the same time as anything of me's: one
# 54 GiB checkpoint at a time.
bin/llama-dump: tools/ref/llama_dump.cpp | bin
	clang++ -O2 -std=c++17 -march=native -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< \
	  -L$(LLAMA)/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin -o $@

oracle: bin/llama-dump
	$(TO) 3600 ./bin/llama-dump $(MODEL) $(CORPUS) $(REF) 19 $(FROM)

# me's dump of the same positions (ME_DENSE picks the arithmetic), then the two side by
# side: mean nll, top-1 agreement and KL(ref || me) per position.
score: bin/me-bench-nc
	$(TO) 3600 ./bin/me-bench-nc $(MODEL) $(CORPUS) --score --from $(FROM) --chunk 512 --quiet --dump $(MINE)

cmp:
	python3 tools/cmp_dump.py $(REF) $(MINE)

# Decode: plain greedy, then speculative over the draft lengths in SPEC.
SPEC ?= 1,2,3,4
decode: bin/me-bench-nc
	$(TO) 3600 ./bin/me-bench-nc $(MODEL) $(CORPUS) --gen 256 --spec $(SPEC) --mtp $(MTP) --chunk 2048

test: fast mx-check mtp json chat sample turns pool

mx-check: bin/me-bench-mx
	$(TO) 60 ./bin/me-bench-mx --check

clean:
	rm -f $(COREOBJ) $(ENGOBJ) bin/*
