#!/bin/bash
# Run the multi_gpu SP test under three mutations of the pad handling; each must fail. Restores the file after each.
F=/app/xDiT/xfuser/model_executor/models/customized/sana_video25/transformer.py
cp $F /tmp/orig.py
run() {
  echo "== mutation: $1"
  cd /app/xDiT && /opt/brr/brr run --gpus 4 -- python -m pytest -q -p no:cacheprovider -x tests/integration/accelerator/model_executor/test_sana_video25_parallel.py -m "accelerator and multi_gpu and not nvidia" 2>&1 | grep -E "passed|failed|AssertionError|Mismatched" | head -3
  cp /tmp/orig.py $F
}
sed -i 's/            valid = shard.valid_local/            valid = shard.local/' $F; run "linear attention sums pad tokens"
sed -i 's/kwargs = {"valid_kv_len": shard.length} if shard.pad else None/kwargs = None/' $F; run "softmax anchors attend pad keys"
sed -i 's/k, v = shard.gather(k, dim=2), shard.gather(v, dim=2)/k, v = (get_sp_group().all_gather(t.contiguous(), dim=2) if shard.world_size > 1 else t for t in (k, v))/' $F; run "audio attends gathered pad video keys"
cmp -s /tmp/orig.py $F && echo RESTORED
