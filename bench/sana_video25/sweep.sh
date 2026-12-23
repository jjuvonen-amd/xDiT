#!/bin/bash
# Fastest-BF16 sweep: 1344x768, 5 s and 15 s, base and few-step, 1 and 8 GPUs, SDPA vs AITER_BF16 anchors.
# Every config: whole node, --use_torch_compile, warmup request + 2 timed (phases.py).
cd /app/xDiT
echo "commit $(git -C /app/xDiT log -1 --format=%H) dirty=$(git -C /app/xDiT status --porcelain | wc -l)" > /work/logs/sweep_commit.txt
SDPA="--attention_backend SDPA"
AITER="--attention_backend AITER_BF16 --cross_attention_backend SDPA"
for frames in 120 360; do
  d=$((frames/24))s
  for b in sdpa aiter; do
    [ $b = sdpa ] && B=$SDPA || B=$AITER
    F="--model SANA-Video-2.5-fewstep --prompt x --seed 42 --num_frames $frames --use_torch_compile $B"
    P="--model SANA-Video-2.5 --prompt x --seed 42 --num_frames $frames --use_torch_compile $B"
    /work/phases.sh sweep_fewstep_${d}_g1_$b 1 -- $F
    /work/phases.sh sweep_fewstep_${d}_u8_$b 8 -- $F --ulysses_degree 8
    /work/phases.sh sweep_base_${d}_g1_$b 1 -- $P
    /work/phases.sh sweep_base_${d}_cfg2u4_$b 8 -- $P --use_cfg_parallel --ulysses_degree 4
  done
  /work/phases.sh sweep_base_${d}_u8_aiter 8 -- --model SANA-Video-2.5 --prompt x --seed 42 --num_frames $frames --use_torch_compile $AITER --ulysses_degree 8
done
echo DONE > /work/logs/sweep_DONE
