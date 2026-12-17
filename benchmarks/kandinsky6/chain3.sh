#!/bin/bash
cd /app/xDiT
/opt/brr/brr run --gpus 4 --max-wait 4h -- python -m pytest -q -p no:cacheprovider \
  tests/integration/accelerator/model_executor/models/test_sequence_parallel_padding.py -k kandinsky6 > /work/test_mgpu_final.log 2>&1
echo "mgpu EXIT $?" >> /work/chain3.log
cd /work
/opt/brr/brr run --gpus 8 --max-wait 4h -- torchrun --nproc_per_node 8 --master_port 29741 /work/scripts/k6_parity.py \
  --dump /work/ref/odd --ulysses 8 --backend AITER_BF16 --calls 0,1,2,3,4,5,6,7,8,9 \
  --json_out /work/parity/sp_tf_u8_bf16.json > /work/parity/sp_tf_u8_bf16.log 2>&1
echo "tf_bf16 EXIT $?" >> /work/chain3.log
/work/scripts/bench_sweep.sh "u8_bf16_pvae|--ulysses_degree 8 --attention_backend AITER_BF16 --use_parallel_vae --enable_tiling" >> /work/chain3.log 2>&1
echo "chain DONE" >> /work/chain3.log
