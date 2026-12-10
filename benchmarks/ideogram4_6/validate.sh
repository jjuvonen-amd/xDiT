#!/bin/bash
# End-to-end validation runs of the xDiT Ideogram 4.6 runner, each in its own brr allocation.
# bash validate.sh <case>...  (cases below); logs in /output/val/<case>.log
cd /output || exit 1
mkdir -p val
POSTER=$(cat inputs/poster_prompt.txt)
EDIT="Make the astronaut's suit bright red, keep everything else the same"
MULTI="The cat from the second image sits on the astronaut's shoulder, keep the scene of the first image"
run() {  # run <case> <gpus> [env...] -- <runner args>
    local name=$1 gpus=$2; shift 2
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    env "${envs[@]}" /opt/brr/brr run --gpus "$gpus" --max-wait 3h -- torchrun --nproc_per_node "$gpus" \
        ref_tools/xdit_run.py --seed 0 --output_directory "/output/val/$name" "$@" > "val/$name.log" 2>&1
    echo "$name exit $?"
}
for case in "$@"; do
    case $case in
    edit_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/edit_astro/r1 -- --model Ideogram-4.6 --prompt "$EDIT" --input_images inputs/astronaut.jpg --attention_backend SDPA ;;
    edit_u2) run $case 2 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/edit_astro/r1 -- --model Ideogram-4.6 --prompt "$EDIT" --input_images inputs/astronaut.jpg --attention_backend SDPA --ulysses_degree 2 ;;
    edit_u6) run $case 6 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/edit_astro/r1 -- --model Ideogram-4.6 --prompt "$EDIT" --input_images inputs/astronaut.jpg --attention_backend SDPA --ulysses_degree 6 ;;
    edit_e2e_u2) run $case 2 NO_UPSAMPLE=1 TIMING=1 -- --model Ideogram-4.6 --prompt "$EDIT" --input_images inputs/astronaut.jpg --attention_backend SDPA --ulysses_degree 2 ;;
    multi_u3) run $case 3 NO_UPSAMPLE=1 TIMING=1 -- --model Ideogram-4.6 --prompt "$MULTI" --input_images inputs/astronaut.jpg inputs/cat.png --height 1024 --width 1344 --attention_backend SDPA --ulysses_degree 3 ;;
    upsample_u2) run $case 2 TIMING=1 -- --model Ideogram-4.6 --prompt "a poster for a bake sale that says 'Sweet Saturday'" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 ;;
    upsample_edit_u2) run $case 2 TIMING=1 -- --model Ideogram-4.6 --prompt "make the suit red" --input_images inputs/astronaut.jpg --attention_backend SDPA --ulysses_degree 2 ;;
    fp8_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model ideogram-ai/Ideogram-4.6-dev-fp8 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA ;;
    fp8_e2e_u2) run $case 2 NO_UPSAMPLE=1 TIMING=1 -- --model ideogram-ai/Ideogram-4.6-dev-fp8 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 ;;
    fp8_meta_u2) run $case 2 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model ideogram-ai/Ideogram-4.6-dev-fp8 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 --memory_efficient_replicated_load ;;
    bf16_meta_u2) run $case 2 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 --memory_efficient_replicated_load ;;
    fsdp_u2) run $case 2 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 --fully_shard_degree 2 ;;
    fsdp_meta_u2) run $case 2 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --ulysses_degree 2 --fully_shard_degree 2 --memory_efficient_sharding ;;
    fp8attn_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_FP8 ;;
    hybattn_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --use_hybrid_attn_schedule --hybrid_attn_high_precision_backend SDPA --hybrid_attn_low_precision_backend AITER_FP8 --num_hybrid_attn_high_precision_steps 2 ;;
    fp8gemm_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --use_fp8_gemms ;;
    hybgemm_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --gemm_quantization low=fp4,high=fp8 --use_hybrid_gemm_schedule --num_hybrid_gemm_high_precision_steps 2 ;;
    fp4gemm_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --use_fp4_gemms ;;
    u2r2_eff) run $case 4 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA_EFFICIENT --ulysses_degree 2 --ring_degree 2 ;;
    e2e_fp8attn) run $case 1 NO_UPSAMPLE=1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_FP8 ;;
    e2e_hybattn) run $case 1 NO_UPSAMPLE=1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --use_hybrid_attn_schedule --hybrid_attn_high_precision_backend SDPA --hybrid_attn_low_precision_backend AITER_FP8 --num_hybrid_attn_high_precision_steps 2 ;;
    e2e_fp8gemm) run $case 1 NO_UPSAMPLE=1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA --use_fp8_gemms ;;
    e2e_sdpa) run $case 1 NO_UPSAMPLE=1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend SDPA ;;
    upsample_tc_u6) run $case 6 TIMING=1 -- --model Ideogram-4.6 --prompt "a poster for a bake sale that says 'Sweet Saturday'" --height 2048 --width 2048 --ulysses_degree 6 --ulysses_a2a sdma --use_torch_compile --warmup_calls 1 ;;
    hybattn_u8) run $case 8 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --ulysses_degree 8 --use_hybrid_attn_schedule --hybrid_attn_high_precision_backend SDPA --hybrid_attn_low_precision_backend AITER_FP8 --num_hybrid_attn_high_precision_steps 2 ;;
    u8_pad) run $case 8 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --ulysses_degree 8 ;;
    v4bf16_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_BF16 ;;
    v4bf16_u8) run $case 8 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_BF16 --ulysses_degree 8 ;;
    v4bf16_u2r2) run $case 4 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_BF16 --ulysses_degree 2 --ring_degree 2 ;;
    v4mxfp8_u1) run $case 1 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_MXFP8 ;;
    e2e_v4mxfp8) run $case 1 NO_UPSAMPLE=1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --attention_backend AITER_MXFP8 ;;
    fp8comms_sdma_u6) run $case 6 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --ulysses_degree 6 --ulysses_a2a sdma --attention_backend AITER_FP8 --use_fp8_comms ;;
    fp8attn_sdma_u6) run $case 6 NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 -- --model Ideogram-4.6 --prompt "$POSTER" --height 1024 --width 1024 --ulysses_degree 6 --ulysses_a2a sdma --attention_backend AITER_FP8 ;;
    *) echo "unknown case $case" ;;
    esac
done
