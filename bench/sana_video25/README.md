# SANA-Video 2.5 probes and benchmarks

Scripts used to enable and check SANA-Video 2.5 in xDiT. They are not part of the package. They expect the
container layout below; paths are hard-coded.

| Mount | Content |
| --- | --- |
| `/app/xDiT` | this repository |
| `/app/Sana` | a checkout of NVlabs/Sana (the upstream reference) |
| `/work` | these scripts, `logs/`, `results/` |
| `/ref` | reference dumps written by `ref_run.py` |
| `/opt/brr` | a GPU job launcher wrapper (`/opt/brr/brr run ...`); replace it with your own launcher, or drop the prefix to run the command directly |

- `ref_run.py` (`ref.sh`): unmodified upstream inference with per-call dumps. Upstream imports packages the
  xDiT image lacks; `stubs/` (a timm stand-in and an auto-stub `sitecustomize.py` for `STUB_MODULES`) covers them.
- `fp32_ref.py`, `noise_floor.py`: the fp32 reference of every dumped call and the run-to-run spread.
- `parity.py` (`par.sh`), `ab_layer0.py`: in-process A/B against upstream with layer hooks; port against the dumps.
- `sp_check.py` (`sp.sh`): dumped calls through the runner at any Ulysses/ring/CFG layout, scored against fp32.
- `compile_check.py` (`compile.sh`): recompiles across prompt lengths and compiled accuracy against fp32.
- `phases.py` (`phases.sh`): per-phase timing of one request after a warmup, on the whole node.
- `probe_backends.py`, `profile_forward.py`, `trace_kernels.py`, `kv_gemm_bench.py`: attention backends at the
  model's shapes, a forward profile and its kernel breakdown, and the linear-attention state GEMM.
- `mutate.sh`, `mutate2.sh`, `cfg_test.sh`, `compile_test.sh`: mutation checks of the tests.
- `final_evidence.sh`: every check above, in sequence on exclusive GPUs, on the committed tree; mutation checks last.
- `xdit.sh`, `mp4_frames.py`, `tiles.py`, `audio_cmp.py`, `vae_lastframe.py`: end-to-end runs and their comparison
  by frame tiles and by audio spectrum and envelope.
- `profile_request.py` (`profile_request.sh`), `analyze_trace.py`, `exposed_comm.py`, `comm_split.py`,
  `gemm_shapes.py`, `attnres_bench.py`: the request-level timeline breakdown (phases, kernel categories, exposed collectives, GEMM shapes).
- `final_evidence2.sh`: the checks above for the optimization commit, plus whole-node timings.
- `sweep.sh`, `sweep_summary.py`: the 1344x768 timing sweep (5 s and 15 s, both models, 1 and 8 GPUs, SDPA and
  AITER_BF16 on the softmax layers); each configuration is one warmup request and two timed requests through
  `phases.py`. `sweep4.sh` runs the few-step model at 4 steps the same way.
