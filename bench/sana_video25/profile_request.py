"""Timeline profile of one whole SANA-Video 2.5 request through the runner (torchrun), after a warmup request.

Phases are marked with record_function (text_encode, denoise, audio_decode, video_decode); each transformer call is
marked too. Rank 0 writes the chrome trace; the analysis (analyze_trace.py) splits device time by phase and kernel
category and measures GPU idle time inside each phase.
usage: torchrun ... profile_request.py --name X -- <xdit runner args>
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist


@torch.inference_mode()
def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    args = p.parse_args(argv[:cut])

    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
    from xfuser.model_executor.models.customized.sana_video25 import pipeline as pipeline_module
    from xfuser.runner import xFuserModelRunner

    xargs = vars(xFuserArgs.add_runner_args(FlexibleArgumentParser()).parse_args(argv[cut + 1 :]))
    xargs["prompt"] = torch.load("/ref/fewstep_a/text.pt")["prompt"]
    runner = xFuserModelRunner(xargs)
    input_args = runner.preprocess_args(xargs)
    runner.initialize(input_args)
    model = runner.model
    pipe = model.pipe

    def marked(name, fn):
        def wrapper(*a, **k):
            with torch.profiler.record_function(f"phase::{name}"):
                return fn(*a, **k)
        return wrapper

    pipe.encode_prompt = marked("text_encode", pipe.encode_prompt)
    pipeline_module.decode_video = marked("video_decode", pipeline_module.decode_video)
    pipeline_module.decode_stereo_audio = marked("audio_decode", pipeline_module.decode_stereo_audio)
    pipeline_module.sample_av = marked("denoise", pipeline_module.sample_av)
    pipeline_module.sample_av_fewstep = marked("denoise", pipeline_module.sample_av_fewstep)

    model._run_pipe(input_args)  # warmup request
    torch.cuda.synchronize()
    dist.barrier()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        model._run_pipe(input_args)
        torch.cuda.synchronize()
    if dist.get_rank() == 0:
        os.makedirs("/work/results/profile", exist_ok=True)
        path = f"/work/results/profile/{args.name}.json"
        prof.export_chrome_trace(path)
        print("TRACE", path, flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
