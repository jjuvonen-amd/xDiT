#!/bin/bash
# usage: sp_sweep.sh "<name> <ngpu> <ulysses> <ring> <backend>" ...
for spec in "$@"; do
  set -- $spec
  name=$1; n=$2; u=$3; r=$4; b=$5
  /opt/brr/brr run --gpus $n --max-wait 2h -- torchrun --nproc_per_node $n --master_port $((29620 + RANDOM % 200)) \
    /work/scripts/k6_parity.py --dump /work/ref/odd --ulysses $u --ring $r --backend "$b" --calls ${CALLS:-0,5,9} \
    --json_out /work/parity/sp_$name.json > /work/parity/sp_$name.log 2>&1
  echo "$name exit $?"; grep "^call " /work/parity/sp_$name.log
done
