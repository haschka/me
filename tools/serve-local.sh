#!/bin/sh
# start me-serve on :8099 with the draft head and the projector, staged in /dev/shm
cd /home/haschka/me
L=/mnt/data/data/ai-models/llama-cpp/llm
LOG=${LOG:-/tmp/me-serve.log}
ME_STAGE_DIR=/dev/shm nohup ./bin/me-serve --model $L/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --mtp $L/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --mmproj $L/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --port 8099 --id nemochonk "$@" > $LOG 2>&1 &
for i in $(seq 1 200); do grep -q "listening on" $LOG && break; sleep 1; done
grep "draft head: walked\|listening\|vision\|turn cache" $LOG
