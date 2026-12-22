#!/bin/bash
# usage: sp.sh <logname> <nproc> <sp_check.py own args> -- <runner args>
log=/work/logs/$1.log; n=$2; shift 2
cd /app/xDiT
/opt/brr/brr run --gpus $n -- torchrun --standalone --nproc_per_node=$n /work/sp_check.py "$@" > $log 2>&1
echo "EXIT $?" >> $log
