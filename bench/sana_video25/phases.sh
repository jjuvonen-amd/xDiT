#!/bin/bash
# usage: phases.sh <name> <nproc> -- <runner args>   (whole node; timing; recompiles logged)
name=$1; n=$2; shift 3
log=/work/logs/phases_$name.log
cd /app/xDiT
export TORCH_LOGS=recompiles TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_phases_$name
rm -rf $TORCHINDUCTOR_CACHE_DIR
( cat /proc/loadavg; /opt/brr/brr run --node -- torchrun --standalone --nproc_per_node=$n /work/phases.py --name $name -- "$@"; echo "EXIT $?"; cat /proc/loadavg ) > $log 2>&1
