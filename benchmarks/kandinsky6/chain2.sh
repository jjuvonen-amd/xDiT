#!/bin/bash
cd /work
/opt/brr/brr run --gpus 8 --max-wait 4h -- torchrun --nproc_per_node 8 --master_port 29733 /work/scripts/k6_parity.py \
  --dump /work/ref/odd --ulysses 8 --backend AITER_BF16 --compile --calls 0,1,2,3,4,5,6,7,8,9 \
  --json_out /work/parity/sp_tf_u8_bf16_compile.json > /work/parity/sp_tf_u8_bf16_compile.log 2>&1
echo "tf_compile EXIT $?" >> /work/chain2.log
TORCH_LOGS=graph_breaks,recompiles /work/scripts/bench_sweep.sh \
  "u8_best|--ulysses_degree 8 --attention_backend AITER_BF16 --use_torch_compile --use_parallel_vae --enable_tiling" \
  "u8_compile_pvae|--ulysses_degree 8 --use_torch_compile --use_parallel_vae --enable_tiling" >> /work/chain2.log 2>&1
echo "chain DONE" >> /work/chain2.log
