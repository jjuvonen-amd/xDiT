#!/bin/bash
F=/app/xDiT/xfuser/model_executor/models/customized/sana_video25/transformer.py
cp $F /tmp/orig.py
run() {
  echo "== $1"
  cd /app/xDiT && /opt/brr/brr run --gpus 4 -- python -m pytest -q -p no:cacheprovider -x tests/integration/accelerator/model_executor/test_sana_video25_parallel.py -m "accelerator and multi_gpu and not nvidia" 2>&1 | grep -E "passed|failed|Mismatched" | head -2
}
# identity rotation for pad tokens' RoPE rows (instead of zeros)
python - <<'PY'
p = "/app/xDiT/xfuser/model_executor/models/customized/sana_video25/transformer.py"; s = open(p).read()
a = '''        rope_linear = shard.split(v.rope_linear(thw, x.device), dim=2)'''
b = '''        rope_linear = shard.split(v.rope_linear(thw, x.device), dim=2)
        if shard.pad and shard.valid_local < shard.local:  # MUTATION: identity rotation on pad rows
            rope_linear = rope_linear.clone()
            rope_linear[:, :, shard.valid_local :] = 1'''
assert s.count(a) == 1; open(p, "w").write(s.replace(a, b))
PY
cp $F /tmp/identity_rope.py
run "control: identity RoPE on pad rows, slice kept (must pass)"
sed -i 's/            valid = shard.valid_local/            valid = shard.local/' $F
run "mutation: identity RoPE on pad rows, slice removed (must fail)"
cp /tmp/orig.py $F; cmp -s /tmp/orig.py $F && echo RESTORED
