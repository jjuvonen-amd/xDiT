#!/bin/bash
# usage: ref.sh <logname> <ref_run.py args...>
log=/work/logs/$1.log; shift
cd /app/Sana
export PYTHONPATH=/work/stubs:/app/Sana DISABLE_XFORMERS=1 SANA_STUB_MODULES=$(cat /work/stubs/STUB_MODULES)
/opt/brr/brr run --gpus 1 -- python /work/ref_run.py "$@" > $log 2>&1
echo "EXIT $?" >> $log
