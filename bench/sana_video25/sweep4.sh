#!/bin/bash
# Few-step model at 4 steps: same method as sweep.sh (whole node, compile, warmup + 2 timed).
cd /app/xDiT
echo "commit $(git -C /app/xDiT log -1 --format=%H) dirty=$(git -C /app/xDiT status --porcelain | wc -l)" > /work/logs/sweep4_commit.txt
SDPA="--attention_backend SDPA"
AITER="--attention_backend AITER_BF16 --cross_attention_backend SDPA"
for frames in 120 360; do
  d=$((frames/24))s
  for b in sdpa aiter; do
    [ $b = sdpa ] && B=$SDPA || B=$AITER
    F="--model SANA-Video-2.5-fewstep --prompt x --seed 42 --num_frames $frames --num_inference_steps 4 --use_torch_compile $B"
    /work/phases.sh sweep_fewstep4_${d}_g1_$b 1 -- $F
    /work/phases.sh sweep_fewstep4_${d}_u8_$b 8 -- $F --ulysses_degree 8
  done
done
echo DONE > /work/logs/sweep4_DONE
