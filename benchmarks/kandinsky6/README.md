# Kandinsky 6.0 Pro and Pro distill: parity and benchmark scripts

Probe and benchmark scripts behind the Kandinsky 6.0 integration. They expect the container
layout used during development: the fork at `/app/xDiT`, these scripts at `/work/scripts`,
dumps under `/work/ref`, and GPUs shared through brr.

| Script | Purpose |
|---|---|
| `ref_run.py` | Unmodified diffusers pipeline (`--model`, `--guidance`, `--negative_prompt`); dumps every transformer call (cond and uncond) and the final latents. |
| `compare_ref.py` | Run-to-run comparison of two reference dumps. |
| `k6_parity.py` | `--ab`: diffusers vs xDiT wrapper block by block. Otherwise SP layouts on dumped calls (teacher forcing), optionally compiled (`--compile`, `--emulate_casts`). `--fp32_truth` evaluates diffusers in fp32 on every dumped call; later runs then also score against it. |
| `sp_sweep.sh` | Runs `k6_parity.py` over SP layouts and backends. |
| `probe/sitecustomize.py` | With `K6_DUMP=<dir>` on `PYTHONPATH`, dumps transformer calls and decoder tensors inside an `xdit` run. |
| `compare_e2e.py`, `compare_mp4.py`, `decode_check.py` | Compare xdit runs with the reference, and decode determinism. |
| `attn_bench.py` | Every attention backend at the model's per-rank shapes: speed and error vs fp32. |
| `bench_sweep.sh`, `chain*.sh` | Whole-node end-to-end sweep (`brr --node`, one warmup call). |
| `chain_pro.sh` | Pro-5s reference x2, block A/B, fp32 references for both checkpoints, eager vs compiled teacher forcing. |
| `summarize_truth.py` | Per config: max/mean error vs the fp32 reference, next to eager bf16 diffusers. |
| `chain_e2e.sh` | `xdit` end to end: CFG parallel x Ulysses + compile (T2AV and I2AV), distill, recompiles over three prompts. |
| `compare_audio_spec.py` | Audio of two mp4s by STFT magnitude and RMS envelope (phase-insensitive). |
| `diag_load.py`, `diag_run.py`, `diag_steps.py` | Load as `xdit` does; report dtypes, time one call, profile or time pipeline calls by step count. |
