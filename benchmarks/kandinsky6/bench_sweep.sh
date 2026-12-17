#!/bin/bash
# Kandinsky 6.0 Pro distill end-to-end sweep at the model card size (480x864, 121 frames, 10 steps).
# Each config runs on the whole node (brr --node), one untimed warmup call, then one timed call.
# usage (inside the container): bench_sweep.sh "<name>|<xdit flags>" ...
# Results: /work/bench/<name>/{timings.json,run.log,loadavg}; summary appended to /work/bench/summary.tsv
set -u
PROMPT="$(cat /work/scripts/prompt.txt)"
mkdir -p /work/bench
for spec in "$@"; do
  name="${spec%%|*}"; flags="${spec#*|}"
  out=/work/bench/$name; mkdir -p $out
  cat /proc/loadavg > $out/loadavg
  # shellcheck disable=SC2086
  /opt/brr/brr run --node --max-wait 3h -- xdit --model Kandinsky-6.0-Pro-distill --prompt "$PROMPT" \
    --height 480 --width 864 --num_frames 121 --num_inference_steps 10 --seed 42 \
    --warmup_calls 1 --output_directory $out $flags > $out/run.log 2>&1
  rc=$?
  cat /proc/loadavg >> $out/loadavg
  t=$(python -c "import json;print(json.load(open('$out/timings.json'))[-1])" 2>/dev/null || echo NA)
  steps=$(grep -o "10/10 \[[0-9:]*<[0-9:]*, *[0-9.]*s/it\]" $out/run.log | tail -1)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$(date -Is)" "$name" "$rc" "$t" "$steps" "$flags" | tee -a /work/bench/summary.tsv
done
