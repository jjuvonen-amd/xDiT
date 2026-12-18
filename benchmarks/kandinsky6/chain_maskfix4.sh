#!/bin/bash
# Fresh Inductor cache per run. Six prompts (short, short, long, long, short, short). Recompiles across prompt lengths under compile, before/after the varlen-mask fix, per model.
set -u
cd /work
L=/work/chain_maskfix4.log
OUT=/work/maskfix
mkdir -p $OUT
P1="A fox."
P2="A red fox trots through a snowy pine forest at dawn, steam rising from its breath."
P3="A cinematic shot of a lighthouse on a rocky coast during a violent storm at night. Huge waves crash against the rocks and spray rises high into the air. The beam of the lighthouse sweeps across the dark sea while lightning flashes behind thick clouds. Rain streaks across the frame and the camera slowly pushes in toward the tower."
P5="Snow falls on a quiet street."
P6="A golden retriever puppy runs through tall summer grass in slow motion, ears flapping, the sun low and warm behind it."
P4="An aerial drone shot gliding over a vast autumn forest in the mountains at golden hour. The trees are a patchwork of deep red, bright orange, yellow and evergreen. A winding river reflects the warm sky, and thin mist hangs in the valleys between the ridges. Flocks of birds fly in formation below the camera. Far away, snow covers the highest peaks, and the long shadows of the hills stretch across the landscape as the sun sets slowly on the horizon, painting the clouds pink and purple."
run() {  # tag tree model flags...
  local tag=$1 tree=$2 model=$3; shift 3
  local d=$OUT/${tag}_clean; rm -rf /tmp/inductor_$tag; mkdir -p $d
  echo "$(date -Is) START $tag" >> $L
  TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$tag PYTHONPATH=$tree TORCH_LOGS=recompiles /opt/brr/brr run --gpus 1 --max-wait 4h -- xdit --model $model \
    --output_directory $d --prompt "$P1" "$P2" "$P3" "$P4" "$P5" "$P6" --batch_size 1 --use_torch_compile --seed 0 "$@" \
    > $d/run.log 2>&1
  echo "$(date -Is) $tag EXIT $?" >> $L
}
for side in before after; do
  if [ $side = before ]; then T=/app/xDiT; else T=/work/xDiT-k6fix; fi
  run k6_$side $T Kandinsky-6.0-Pro --height 336 --width 592 --num_frames 25 --num_inference_steps 2
  run ltx25_$side $T LTX-2.5-distilled --height 256 --width 384 --task t2v
  run krea2_$side $T Krea-2-Turbo --height 512 --width 512
done
echo "$(date -Is) CHAIN DONE" >> $L
