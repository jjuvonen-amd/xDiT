#!/bin/bash
# End-to-end runner checks after the Pro-5s / CFG-parallel / default-backend changes.
set -u
cd /work
L=/work/chain_e2e.log
E=/work/e2e
mkdir -p $E
PROMPT="$(cat /work/scripts/prompt.txt)"
B="/opt/brr/brr run --max-wait 4h"
SMALL="--height 336 --width 592 --num_frames 25 --seed 42"
step() { echo "$(date -Is) START $1" >> $L; }
done_() { echo "$(date -Is) $1 EXIT $2" >> $L; }
run() {  # name gpus flags...
  local name=$1 n=$2; shift 2
  mkdir -p $E/$name; step $name
  # shellcheck disable=SC2068
  $B --gpus $n -- xdit --output_directory $E/$name "$@" > $E/$name/run.log 2>&1; done_ $name $?
}
# The first frame of the Pro reference, as the image for image-to-video+audio.
python -c "import PIL.Image as I; I.open('/work/ref/pro_odd/tiles.png').crop((0,0,592,336)).save('$E/first_frame.png')"

# Pro-5s, 1 GPU eager with SDPA: the runner against the diffusers reference.
# run pro_u1_sdpa (done directly as /work/e2e/cli20) 1 --model Kandinsky-6.0-Pro --prompt "$PROMPT" $SMALL --num_inference_steps 20 --attention_backend SDPA
# Pro-5s, CFG 2 x Ulysses 4, compile, default backend (AITER_BF16 on gfx950).
run pro_cfg2u4_compile 8 --model Kandinsky-6.0-Pro --prompt "$PROMPT" $SMALL --num_inference_steps 20 \
  --use_cfg_parallel --ulysses_degree 4 --use_torch_compile --use_parallel_vae --enable_tiling
# Same layout, image-to-video+audio.
run pro_i2v_cfg2u4_compile 8 --model Kandinsky-6.0-Pro --prompt "$PROMPT" $SMALL --num_inference_steps 20 \
  --input_images $E/first_frame.png --use_cfg_parallel --ulysses_degree 4 --use_torch_compile --use_parallel_vae --enable_tiling
# Distill after the refactor: u8 + compile, default backend.
run dis_u8_compile 8 --model Kandinsky-6.0-Pro-distill --prompt "$PROMPT" $SMALL --num_inference_steps 10 \
  --ulysses_degree 8 --use_torch_compile --use_parallel_vae --enable_tiling
# Recompiles: three prompts of different lengths in one process, CFG parallel + Ulysses + compile.
mkdir -p $E/recompiles; step recompiles
TORCH_LOGS=recompiles $B --gpus 8 -- xdit --model Kandinsky-6.0-Pro --output_directory $E/recompiles \
  --prompt "A fox." "A red fox trots through a snowy pine forest at dawn. Audio: crunching snow." "$PROMPT" \
  --batch_size 1 $SMALL --num_inference_steps 4 --use_cfg_parallel --ulysses_degree 4 --use_torch_compile \
  > $E/recompiles/run.log 2>&1; done_ recompiles $?

for r in cli20 pro_cfg2u4_compile; do
  f=$(ls $E/$r/*.mp4 | head -1); echo "== $r vs diffusers ref" >> $L
  python /work/scripts/compare_mp4.py "$f" /work/ref/pro_odd/ref.mp4 >> $L 2>&1
done
echo "$(date -Is) CHAIN DONE" >> $L
