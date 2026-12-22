#!/bin/bash
# usage: profile_request.sh <name> <nproc> -- <runner args>   (whole node)
name=$1; n=$2; shift 3
cd /app/xDiT
export TORCHINDUCTOR_CACHE_DIR=/tmp/ind_prof_$name
( /opt/brr/brr run --node -- torchrun --standalone --nproc_per_node=$n /work/profile_request.py --name $name -- "$@"; echo "EXIT $?"
  python /work/analyze_trace.py /work/results/profile/$name.json ) > /work/logs/profile_$name.log 2>&1
