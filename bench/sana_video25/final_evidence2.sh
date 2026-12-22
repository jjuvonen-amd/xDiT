#!/bin/bash
# All evidence for the PR on the committed tree, one job at a time on exclusive GPUs. Mutation checks last.
set -u
L=/work/logs/final2; mkdir -p $L /work/results/final2
cd /app/xDiT; git config --global --add safe.directory /app/xDiT
echo "commit $(git -C /app/xDiT log -1 --format=%H) dirty=$(git -C /app/xDiT status --porcelain | wc -l)" > $L/commit.txt
export PYTHONPATH_REF=/work:/work/stubs:/app/Sana
brr() { /opt/brr/brr run --exclusive --gpus "$@"; }
par() { name=$1; shift; ( PYTHONPATH=$PYTHONPATH_REF DISABLE_XFORMERS=1 SANA_STUB_MODULES=$(cat /work/stubs/STUB_MODULES) brr 1 -- python /work/parity.py "$@"; echo "EXIT $?" ) > $L/$name.log 2>&1; }
spc() { name=$1; n=$2; shift 2; ( brr $n -- torchrun --standalone --nproc_per_node=$n /work/sp_check.py "$@"; echo "EXIT $?" ) > $L/$name.log 2>&1; }
cmp_() { name=$1; n=$2; tag=$3; shift 4; ( export TORCH_LOGS=recompiles TORCHINDUCTOR_CACHE_DIR=/tmp/ind_final2_$name; rm -rf $TORCHINDUCTOR_CACHE_DIR; brr $n -- torchrun --standalone --nproc_per_node=$n /work/compile_check.py --tag $tag --name final2_$name -- "$@"; echo "EXIT $?" ) > $L/$name.log 2>&1; }
e2e() { name=$1; n=$2; shift 2; prompt="$(python -c 'import torch;print(torch.load("/ref/fewstep_a/text.pt")["prompt"])')"; ( brr $n -- torchrun --standalone --nproc_per_node=$n -m xfuser.runner --prompt "$prompt" "$@" --output_directory /output/final2_$name; echo "EXIT $?" ) > $L/$name.log 2>&1; }

par parity_fewstep fewstep --backend SDPA --trim_upstream
par parity_base base --backend SDPA --trim_upstream
F="--model SANA-Video-2.5-fewstep --prompt x --height 384 --width 672 --num_frames 48 --num_inference_steps 4 --seed 42"
B="--model SANA-Video-2.5 --prompt x --height 384 --width 672 --num_frames 48 --num_inference_steps 30 --seed 42"
spc sp_fewstep_u1 1 --mode calls --tag fewstep --name final2_fewstep_u1_SDPA -- $F --attention_backend SDPA
spc sp_fewstep_u4 4 --mode calls --tag fewstep --name final2_fewstep_u4_SDPA -- $F --attention_backend SDPA --ulysses_degree 4
spc sp_fewstep_u8 8 --mode calls --tag fewstep --name final2_fewstep_u8_SDPA -- $F --attention_backend SDPA --ulysses_degree 8
spc sp_fewstep_r2 2 --mode calls --tag fewstep --name final2_fewstep_r2_SDPA_EFFICIENT -- $F --attention_backend SDPA_EFFICIENT --ring_degree 2
spc sp_fewstep_u2r2 4 --mode calls --tag fewstep --name final2_fewstep_u2r2_SDPA_EFFICIENT -- $F --attention_backend SDPA_EFFICIENT --ring_degree 2 --ulysses_degree 2
spc sp_base_u8 8 --mode calls --tag base --name final2_base_u8_SDPA -- $B --attention_backend SDPA --ulysses_degree 8
spc sp_base_cfg2u4 8 --mode calls --tag base --name final2_base_cfg2u4_SDPA -- $B --attention_backend SDPA --ulysses_degree 4 --use_cfg_parallel
cmp_ compile_fewstep 1 fewstep -- $F --attention_backend SDPA --use_torch_compile
cmp_ compile_base 1 base -- $B --attention_backend SDPA --use_torch_compile
e2e e2e_fewstep_small_u1 1 --model SANA-Video-2.5-fewstep --height 384 --width 672 --num_frames 48 --num_inference_steps 4 --seed 42 --attention_backend SDPA
e2e e2e_fewstep_small_u4 4 --model SANA-Video-2.5-fewstep --height 384 --width 672 --num_frames 48 --num_inference_steps 4 --seed 42 --attention_backend SDPA --ulysses_degree 4
e2e e2e_fewstep_5s_u8 8 --model SANA-Video-2.5-fewstep --seed 42 --attention_backend SDPA --ulysses_degree 8
e2e e2e_base_5s_cfg2u4 8 --model SANA-Video-2.5 --seed 42 --attention_backend SDPA --use_cfg_parallel --ulysses_degree 4
( cd /work
  for n in e2e_fewstep_small_u1 e2e_fewstep_small_u4 e2e_fewstep_5s_u8 e2e_base_5s_cfg2u4; do python mp4_frames.py /output/final2_$n/*.mp4 /work/results/final2/${n}_frames.pt; done
  python audio_cmp.py /work/results/ref_fewstep_mp4_frames_audio.npy /work/results/final2/e2e_fewstep_small_u1_frames_audio.npy /work/results/final2/e2e_fewstep_small_u4_frames_audio.npy > /work/results/final2/audio_fewstep_small.json
  python audio_cmp.py /ref/fewstep_5s/waveform.npy /work/results/final2/e2e_fewstep_5s_u8_frames_audio.npy > /work/results/final2/audio_fewstep_5s_u8.json
  python audio_cmp.py /ref/base_5s/waveform.npy /work/results/final2/e2e_base_5s_cfg2u4_frames_audio.npy > /work/results/final2/audio_base_5s_cfg2u4.json
  python tiles.py /work/results/final2/tiles_fewstep_small.png /ref/fewstep_a/frames.pt /work/results/final2/e2e_fewstep_small_u1_frames.pt /work/results/final2/e2e_fewstep_small_u4_frames.pt
  python tiles.py /work/results/final2/tiles_fewstep_5s.png /ref/fewstep_5s/frames.pt /work/results/final2/e2e_fewstep_5s_u8_frames.pt
  python tiles.py /work/results/final2/tiles_base_5s.png /ref/base_5s/frames.pt /work/results/final2/e2e_base_5s_cfg2u4_frames.pt
) > $L/compare.log 2>&1
( python -m pytest -q -p no:cacheprovider tests/unit/model_executor/runner_models/test_sana_video25_runner.py; echo "EXIT $?" ) > $L/test_unit.log 2>&1
( brr 4 -- python -m pytest -q -p no:cacheprovider tests/integration/accelerator/model_executor/test_sana_video25_parallel.py tests/integration/accelerator/model_executor/test_sana_video25_compile.py -m "accelerator and not nvidia"; echo "EXIT $?" ) > $L/test_accelerator.log 2>&1
# Mutation checks (edit the tree, restore after each)
R=/app/xDiT/xfuser/model_executor/models/runner_models/sana_video25.py; cp $R /tmp/r_orig.py
sed -i 's/        return 4$/        return 2/' $R
( echo "mutation: few-step compile warmup back to 2 steps"; grep -c "return 2$" $R; python -m pytest -q -p no:cacheprovider tests/unit/model_executor/runner_models/test_sana_video25_runner.py -k warmup 2>&1 | tail -1 ) > $L/mutation_warmup.log 2>&1
cp /tmp/r_orig.py $R; cmp -s /tmp/r_orig.py $R && echo RESTORED >> $L/mutation_warmup.log
/work/compile_test.sh > $L/mutation_compile_hint.log 2>&1
/work/mutate.sh > $L/mutation_pad.log 2>&1
/work/mutate2.sh > $L/mutation_linear_slice.log 2>&1
/work/cfg_test.sh > $L/mutation_cfg_swap.log 2>&1
# Depth-mixing test mutations
T=tests/unit/model_executor/models/customized/test_sana_video25_depth_sources.py
X=/app/xDiT/xfuser/model_executor/models/customized/sana_video25/transformer.py; cp $X /tmp/x_orig.py
( python -m pytest -q -p no:cacheprovider $T 2>&1 | tail -1
  sed -i 's/            values = values + \[partial_block\]/            values = values  # MUTATION/' $X; echo "mutation partial dropped: $(grep -c MUTATION $X)"; python -m pytest -q -p no:cacheprovider $T 2>&1 | tail -1; cp /tmp/x_orig.py $X
  sed -i 's/            self.logits\[name\].append(self._logit(name, key))/            self.logits[name].append(self._logit("attn_proj", key))  # MUTATION/' $X; echo "mutation wrong projection cached: $(grep -c MUTATION $X)"; python -m pytest -q -p no:cacheprovider $T 2>&1 | tail -1; cp /tmp/x_orig.py $X
  cmp -s /tmp/x_orig.py $X && echo RESTORED ) > $L/mutation_depth_sources.log 2>&1
# Timings (whole node)
FT="--model SANA-Video-2.5-fewstep --prompt x --seed 42 --use_torch_compile --attention_backend SDPA"
/work/phases.sh final2_fewstep5s_u8_tc 8 -- $FT --ulysses_degree 8
/work/phases.sh final2_fewstep5s_u1_tc 1 -- $FT
/work/phases.sh final2_base5s_cfg2u4_tc 8 -- --model SANA-Video-2.5 --prompt x --seed 42 --use_torch_compile --attention_backend SDPA --use_cfg_parallel --ulysses_degree 4
echo "dirty_after=$(git -C /app/xDiT status --porcelain | wc -l)" >> $L/commit.txt
echo DONE > $L/DONE
