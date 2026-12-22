#!/bin/bash
# usage: par.sh <logname> <parity.py args...>
log=/work/logs/$1.log; shift
cd /app/xDiT
export PYTHONPATH=/work/stubs:/app/Sana DISABLE_XFORMERS=1 SANA_STUB_MODULES=$(cat /work/stubs/STUB_MODULES)
/opt/brr/brr run --gpus 1 -- python /work/parity.py "$@" > $log 2>&1
echo "EXIT $?" >> $log
