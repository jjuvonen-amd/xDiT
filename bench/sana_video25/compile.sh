#!/bin/bash
# usage: compile.sh <name> <nproc> <tag> -- <runner args>
name=$1; n=$2; tag=$3; shift 4
log=/work/logs/compile_$name.log
cd /app/xDiT
export TORCH_LOGS=recompiles,graph_breaks TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$name
rm -rf /tmp/inductor_$name
( /opt/brr/brr run --gpus $n -- torchrun --standalone --nproc_per_node=$n /work/compile_check.py --tag $tag --name $name -- "$@"; echo "EXIT $?" ) > $log 2>&1
