#!/bin/bash
# Pro-5s reference + A/B, fp32 references for both checkpoints, eager vs compiled teacher-forced parity.
set -u
cd /work
L=/work/chain_pro.log
PRO=kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers
DIS=kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers
B="/opt/brr/brr run --max-wait 4h"
step() { echo "$(date -Is) START $1" >> $L; }
done_() { echo "$(date -Is) $1 EXIT $2" >> $L; }
mkdir -p /work/ref/pro_odd /work/ref/pro_odd2 /work/parity

step ref1; $B --gpus 1 -- python /work/scripts/ref_run.py --model $PRO --guidance 5.0 --steps 20 \
  --height 336 --width 592 --num_frames 25 --out /work/ref/pro_odd --decode > /work/ref/pro_odd/run.log 2>&1; done_ ref1 $?
step ref2; $B --gpus 1 -- python /work/scripts/ref_run.py --model $PRO --guidance 5.0 --steps 20 \
  --height 336 --width 592 --num_frames 25 --out /work/ref/pro_odd2 > /work/ref/pro_odd2/run.log 2>&1; done_ ref2 $?
python /work/scripts/compare_ref.py /work/ref/pro_odd /work/ref/pro_odd2 > /work/parity/pro_ref_noise.log 2>&1; done_ noise $?

step ab; $B --gpus 1 -- torchrun --nproc_per_node 1 --master_port 29811 /work/scripts/k6_parity.py --model $PRO \
  --dump /work/ref/pro_odd --ab --calls 0,1,20,39 --json_out /work/parity/pro_ab_sdpa.json > /work/parity/pro_ab_sdpa.log 2>&1; done_ ab $?

step truth_pro; $B --gpus 1 -- python /work/scripts/k6_parity.py --model $PRO --dump /work/ref/pro_odd --fp32_truth \
  --calls all > /work/parity/pro_truth.log 2>&1; done_ truth_pro $?
step truth_dis; $B --gpus 1 -- python /work/scripts/k6_parity.py --model $DIS --dump /work/ref/odd --fp32_truth \
  --calls all > /work/parity/dis_truth.log 2>&1; done_ truth_dis $?

port=29821
for model in dis pro; do
  if [ $model = pro ]; then M=$PRO; D=/work/ref/pro_odd; else M=$DIS; D=/work/ref/odd; fi
  for cfg in "u8_bf16|--ulysses 8 --backend AITER_BF16" \
             "u8_bf16_compile|--ulysses 8 --backend AITER_BF16 --compile" \
             "u8_bf16_compile_emul|--ulysses 8 --backend AITER_BF16 --compile --emulate_casts" \
             "u1_sdpa_compile|--backend SDPA --compile"; do
    name="${cfg%%|*}"; flags="${cfg#*|}"; n=$(echo "$flags" | grep -o "ulysses [0-9]*" | cut -d" " -f2); n=${n:-1}
    port=$((port+1))
    step tf_${model}_$name
    # shellcheck disable=SC2086
    $B --gpus $n -- torchrun --nproc_per_node $n --master_port $port /work/scripts/k6_parity.py --model $M \
      --dump $D --calls all $flags --json_out /work/parity/tf_${model}_$name.json > /work/parity/tf_${model}_$name.log 2>&1
    done_ tf_${model}_$name $?
  done
done
echo "$(date -Is) CHAIN DONE" >> $L
