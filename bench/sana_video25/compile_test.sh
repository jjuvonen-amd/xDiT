#!/bin/bash
F=/app/xDiT/xfuser/model_executor/models/customized/sana_video25/transformer.py
T=tests/integration/accelerator/model_executor/test_sana_video25_compile.py
cd /app/xDiT
echo "== as shipped"; /opt/brr/brr run --gpus 1 -- python -m pytest -q -p no:cacheprovider $T 2>&1 | grep -E "passed|failed|skipped|assert" | head -3
cp $F /tmp/tf_orig.py
sed -i '/torch._dynamo.maybe_mark_dynamic(text/d' $F; echo "hints left: $(grep -c maybe_mark_dynamic $F)"
echo "== mutation: no dynamic hint"; /opt/brr/brr run --gpus 1 -- python -m pytest -q -p no:cacheprovider $T 2>&1 | grep -E "passed|failed|assert" | head -3
cp /tmp/tf_orig.py $F; cmp -s /tmp/tf_orig.py $F && echo RESTORED
