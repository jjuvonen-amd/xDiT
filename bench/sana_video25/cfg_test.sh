#!/bin/bash
# CFG-parallel test, then the same with the branches swapped (must fail).
F=/app/xDiT/xfuser/model_executor/models/customized/sana_video25/pipeline.py
T="tests/integration/accelerator/model_executor/test_sana_video25_parallel.py"
cd /app/xDiT
echo "== as shipped"; /opt/brr/brr run --gpus 4 -- python -m pytest -q -p no:cacheprovider $T -k cfg -m "accelerator and multi_gpu and not nvidia" 2>&1 | grep -E "passed|failed|Mismatched" | head -3
cp $F /tmp/pipeline_orig.py
sed -i 's/    return (video\[:batch\], audio\[:batch\]), (video\[batch:\], audio\[batch:\])/    return (video[batch:], audio[batch:]), (video[:batch], audio[:batch])  # MUTATION/' $F
grep -c MUTATION $F
echo "== mutation: branches swapped"; /opt/brr/brr run --gpus 4 -- python -m pytest -q -p no:cacheprovider $T -k cfg -m "accelerator and multi_gpu and not nvidia" 2>&1 | grep -E "passed|failed|Mismatched" | head -3
cp /tmp/pipeline_orig.py $F; cmp -s /tmp/pipeline_orig.py $F && echo RESTORED
