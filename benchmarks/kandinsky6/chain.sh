#!/bin/bash
# Detached GPU chain: attention micro-bench, multi-GPU mutation check, whole-node E2E sweep.
cd /work
/opt/brr/brr run --gpus 1 --max-wait 4h -- torchrun --nproc_per_node 1 --master_port 29701 /work/scripts/attn_bench.py \
  --ulysses 8 --json_out /work/bench/attn_u8.json > /work/bench/attn_u8.log 2>&1; echo "attn EXIT $?" >> /work/chain.log
cd /work/xdit_mut && PYTHONPATH=/work/xdit_mut /opt/brr/brr run --gpus 4 --max-wait 4h -- python -m pytest -q -p no:cacheprovider \
  tests/integration/accelerator/model_executor/models/test_sequence_parallel_padding.py -k "kandinsky6 and padded" \
  > /work/test_mutation.log 2>&1; echo "mutation EXIT $?" >> /work/chain.log
cd /work
/work/scripts/bench_sweep.sh \
  "u8_default|--ulysses_degree 8" \
  "u8_aiterbf16|--ulysses_degree 8 --attention_backend AITER_BF16" \
  "u8_compile|--ulysses_degree 8 --use_torch_compile" \
  "u4r2_default|--ulysses_degree 4 --ring_degree 2" \
  "u8_pvae|--ulysses_degree 8 --use_parallel_vae --enable_tiling" \
  "u1_default|" >> /work/chain.log 2>&1
echo "chain DONE" >> /work/chain.log
