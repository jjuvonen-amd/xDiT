# Kandinsky 6.0 Pro distill: parity and benchmark scripts

Probe and benchmark scripts behind the Kandinsky 6.0 integration. They expect the container
layout used during development: the fork at `/app/xDiT`, these scripts at `/work/scripts`,
dumps under `/work/ref`, and GPUs shared through brr.

| Script | Purpose |
|---|---|
| `ref_run.py` | Unmodified diffusers pipeline; dumps every transformer call and the final latents. |
| `compare_ref.py` | Run-to-run comparison of two reference dumps. |
| `k6_parity.py` | `--ab`: diffusers vs xDiT wrapper block by block. Otherwise SP layouts on dumped calls (teacher forcing). |
| `sp_sweep.sh` | Runs `k6_parity.py` over SP layouts and backends. |
| `probe/sitecustomize.py` | With `K6_DUMP=<dir>` on `PYTHONPATH`, dumps transformer calls and decoder tensors inside an `xdit` run. |
| `compare_e2e.py`, `compare_mp4.py`, `decode_check.py` | Compare xdit runs with the reference, and decode determinism. |
| `attn_bench.py` | Every attention backend at the model's per-rank shapes: speed and error vs fp32. |
| `bench_sweep.sh`, `chain*.sh` | Whole-node end-to-end sweep (`brr --node`, one warmup call). |
