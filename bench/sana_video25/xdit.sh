#!/bin/bash
# usage: xdit.sh <logname> <nproc> <brr mode args (e.g. "--gpus 2" or "--node")> -- <runner args>
log=/work/logs/$1.log; n=$2; mode=$3; shift 4
cd /app/xDiT
prompt="$(python -c 'import torch;print(torch.load("/ref/fewstep_a/text.pt")["prompt"])')"
( cat /proc/loadavg; /opt/brr/brr run $mode -- torchrun --standalone --nproc_per_node=$n -m xfuser.runner --prompt "$prompt" "$@"; echo "EXIT $?"; cat /proc/loadavg ) > $log 2>&1
