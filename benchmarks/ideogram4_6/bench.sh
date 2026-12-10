#!/bin/bash
# Timed xDiT Ideogram 4.6 runs: bench.sh <name> <gpus> <runner args...>
# One exclusive brr allocation per run, a warmup call first, the host load logged next to the result.
# Prints one line: name | load | [timing] request/text/denoise/vae/peak.
cd /output || exit 1
mkdir -p bench
name=$1 gpus=$2; shift 2
POSTER=$(cat inputs/poster_prompt.txt)
NO_UPSAMPLE=1 TIMING=1 /opt/brr/brr run --gpus "$gpus" --exclusive --max-wait 4h -- torchrun --nproc_per_node "$gpus" \
    ref_tools/xdit_run.py --model Ideogram-4.6 --prompt "$POSTER" --seed 0 --warmup_calls 1 \
    --output_directory "/output/bench/$name" "$@" > "bench/$name.log" 2>&1
status=$?
load=$(cut -d' ' -f1 /proc/loadavg)
timing=$(grep -o '\[timing\].*' "bench/$name.log" | tail -1)
echo "$name | exit $status | load $load | $timing"
