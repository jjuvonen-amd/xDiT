"""Phase timing of one SANA-Video 2.5 request through the real runner, after a warmup call (torchrun).

Times text encoding, denoising (per step), audio decode and video decode, with device syncs at the boundaries.
usage: torchrun --nproc_per_node=N phases.py --name X [--iters 2] -- <xdit runner args>
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--iters", type=int, default=2)
    args = p.parse_args(argv[:cut])

    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
    from xfuser.model_executor.models.customized.sana_video25 import pipeline as pipeline_module
    from xfuser.runner import xFuserModelRunner

    xargs = vars(xFuserArgs.add_runner_args(FlexibleArgumentParser()).parse_args(argv[cut + 1 :]))
    xargs["prompt"] = torch.load("/ref/fewstep_a/text.pt")["prompt"]
    vae_mode = os.environ.get("SANA_VAE_COMPILE", "")  # experiment: "", "plain" or "nhwc"
    if vae_mode:
        from xfuser.model_executor.models.runner_models import sana_video25 as runner_module

        for cls in (runner_module.xFuserSanaVideo25Model, runner_module.xFuserSanaVideo25FewStepModel):
            cls._compiles_vae_decoder = lambda self: True
            cls._vae_decoder_compile_options = lambda self, m=vae_mode: {"nhwc_convs": m == "nhwc", "static_shapes": True}
    runner = xFuserModelRunner(xargs)
    input_args = runner.preprocess_args(xargs)
    runner.initialize(input_args)
    model = runner.model

    times = {}

    def timed(name, fn):
        def wrapper(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            times.setdefault(name, []).append(time.perf_counter() - t0)
            return out
        return wrapper

    pipe = model.pipe
    pipe.encode_prompt = timed("text_encode", pipe.encode_prompt)
    pipeline_module.decode_video = timed("video_decode", pipeline_module.decode_video)
    pipeline_module.decode_stereo_audio = timed("audio_decode", pipeline_module.decode_stereo_audio)
    pipeline_module.sample_av = timed("denoise", pipeline_module.sample_av)
    pipeline_module.sample_av_fewstep = timed("denoise", pipeline_module.sample_av_fewstep)

    runs = []
    for i in range(args.iters + 1):  # the first is the warmup
        times.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():  # as the runner's run(), so compiled graphs see the warmup's tensors
            output = model._run_pipe(input_args)
        if os.environ.get("SANA_SAVE_FRAMES") and dist.get_rank() == 0:
            torch.save(torch.from_numpy(output.videos[0]), os.environ["SANA_SAVE_FRAMES"])
        torch.cuda.synchronize()
        runs.append({"total": time.perf_counter() - t0, **{k: sum(v) for k, v in times.items()}})
    steps = input_args["num_inference_steps"]
    res = {"name": args.name, "world_size": dist.get_world_size(), "steps": steps,
           "args": {k: input_args.get(k) for k in ("height", "width", "num_frames", "attention_backend",
                                                   "ulysses_degree", "ring_degree", "use_cfg_parallel")},
           "warmup": runs[0], "timed": runs[1:],
           "loadavg": open("/proc/loadavg").read().strip()}
    if dist.get_rank() == 0:
        os.makedirs("/work/results/timing", exist_ok=True)
        json.dump(res, open(f"/work/results/timing/{args.name}.json", "w"), indent=1)
        print("PHASES", json.dumps({"warmup": runs[0], "timed": runs[1:]}), flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
