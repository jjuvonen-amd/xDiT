# Ideogram 4.6 parity and benchmark scripts

Scripts used to validate and measure the Ideogram 4.6 runner. They are not part of the
runner. They assume a container that mounts its working directory at `/output`,
with the reference image inputs in `/output/inputs` and the scripts in `/output/ref_tools`.
GPU jobs go through `brr` (`/opt/brr/brr`).

| Script | Purpose |
| --- | --- |
| `ref_run.py` | Stock diffusers `Ideogram46Pipeline` run that dumps every transformer call and the final latents |
| `xdit_run.py` | The xDiT runner with dumps (`DUMP_DIR`), teacher forcing (`TEACHER_DIR`), per-stage timing (`TIMING`), no upsampling (`NO_UPSAMPLE`) |
| `stock_time.py` | Stock diffusers request time by stage, without dumps (`ref_run.py`'s dumps slow it) |
| `stock_gap.py` | Stock transformer forward with and without its segment mask, against the wrapper |
| `compare_dumps.py` | Step-by-step comparison of two dump directories, plus image PSNR |
| `parity_forward.py` | In-process upstream vs wrapper forward on one dumped step, layer by layer (`--inject-embed` isolates the embedding) |
| `embed_check.py` | Embedding GEMM-shape rounding of upstream vs wrapper against fp32 |
| `attn_bench.py` | Attention backends at head dimension 256 through the xDiT registry |
| `mha_v4_hd256.py` | MHA v4 rows at head dimension 256 through xDiT's launch path, against SDPA |
| `a2a_bench.py` | Bare `all_to_all_single` at the Ulysses payload |
| `prof_forward.py` | One transformer forward, timed and profiled by kernel category |
| `upsample_bench.py` | Magic-prompt upsampler decode speed (eager and static KV cache) |
| `bench.sh` | One exclusive timed runner call with a warmup; logs the host load |
| `validate.sh` | Named end-to-end validation cases (teacher forcing, load paths, FSDP, FP8 options, upsampling) |
| `trace_summary.py` | Kernel-time summary of a profiler trace |

Example: teacher forcing at Ulysses 6 against a stock dump.

```bash
python ref_run.py --out /output/ref/t2i_1024 --height 1024 --width 1024
NO_UPSAMPLE=1 TEACHER_DIR=/output/ref/t2i_1024/r1 torchrun --nproc_per_node 6 xdit_run.py \
    --model Ideogram-4.6 --prompt "$(cat /output/inputs/poster_prompt.txt)" \
    --height 1024 --width 1024 --seed 0 --ulysses_degree 6
```
