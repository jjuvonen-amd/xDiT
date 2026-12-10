"""Run the xDiT runner for Ideogram 4.6 with optional dumps, teacher forcing and timings.

[DUMP_DIR=dir] [TEACHER_DIR=dir] [TIMING=1] [NO_UPSAMPLE=1] [COMPILE_MODE=m]
    torchrun --nproc_per_node N xdit_run.py <xfuser.runner args>

DUMP_DIR:    save every transformer call's kwargs + output (rank 0).
TEACHER_DIR: feed each step the reference dump's input latents and score the output's
             image rows against the reference's (rank 0 prints rel-L2 per step).
TIMING:      time the text encoder, each transformer call and the VAE decode with CUDA
             events and print a per-request breakdown on rank 0.
NO_UPSAMPLE: skip the magic-prompt upsampler (the reference runs never upsample).
"""

import functools
import os
import sys

import torch
from diffusers import AutoencoderKLFlux2
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
    get_ideogram46_transformer_wrapper_class,
)

Wrapper = get_ideogram46_transformer_wrapper_class()
RANK = int(os.environ.get("RANK", "0"))
dump_dir = os.environ.get("DUMP_DIR")
teacher_dir = os.environ.get("TEACHER_DIR")
timing = bool(os.environ.get("TIMING"))
counter = {"step": 0}
events = []


def timed(stage):
    """Bracket each call with CUDA events; they are read once per request, after the VAE decode."""

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            if not timing:
                return fn(*args, **kwargs)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            events.append((stage, start, end))
            if stage == "vae" and events[0][0] != "vae":
                end.synchronize()
                totals = {"text": 0.0, "denoise": 0.0, "vae": 0.0}
                for name, s, e in events:
                    totals[name] += s.elapsed_time(e) / 1000
                steps = sum(1 for name, _, _ in events if name == "denoise")
                request = events[0][1].elapsed_time(end) / 1000
                if RANK == 0:
                    print(
                        f"[timing] request {request:.3f} s | text {totals['text']:.3f} s | denoise "
                        f"{totals['denoise']:.3f} s ({totals['denoise'] / max(steps, 1):.3f} s/step x {steps}) "
                        f"| vae {totals['vae']:.3f} s | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                        flush=True,
                    )
                events.clear()
            elif stage == "vae":
                events.clear()
            return out

        return inner

    return wrap


forward = Wrapper.forward


@functools.wraps(forward)
def dumping_forward(self, *args, **kwargs):
    if teacher_dir:
        # Steps are counted over the whole process; a request's steps restart at 0 when the
        # step file runs out (warmup calls, then the timed call).
        step = counter["step"]
        path = os.path.join(teacher_dir, f"step{step}.pt")
        if not os.path.exists(path):
            counter["step"] = step = 0
            path = os.path.join(teacher_dir, "step0.pt")
        ref = torch.load(path)
        device = kwargs["hidden_states"].device
        kwargs["hidden_states"] = ref["kwargs"]["hidden_states"].to(device)
        out = forward(self, *args, **kwargs)
        indicator = ref["kwargs"]["indicator"]
        image = (indicator == 2)[0]
        sample = (out[0] if isinstance(out, tuple) else out.sample).float().cpu()[:, image]
        expected = ref["output"].float()[:, image]
        if RANK == 0:
            rel = ((sample - expected).norm() / expected.norm()).item()
            print(f"[teacher] step {step}: rel-L2 {rel:.3e}", flush=True)
        counter["step"] += 1
        return out
    out = forward(self, *args, **kwargs)
    if dump_dir and RANK == 0:
        os.makedirs(dump_dir, exist_ok=True)
        sample = out[0] if isinstance(out, tuple) else out.sample
        torch.save(
            {
                "kwargs": {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()},
                "output": sample.detach().cpu(),
            },
            os.path.join(dump_dir, f"step{counter['step']}.pt"),
        )
    counter["step"] += 1
    return out


Wrapper.forward = timed("denoise")(dumping_forward)
Qwen3VLModel.forward = timed("text")(Qwen3VLModel.forward)
AutoencoderKLFlux2.decode = timed("vae")(AutoencoderKLFlux2.decode)

from xfuser.model_executor.models.runner_models.ideogram4_6 import xFuserIdeogram46Model  # noqa: E402

if os.environ.get("NO_UPSAMPLE"):
    xFuserIdeogram46Model._load_prompt_upsampler = lambda self, pipe, model_id: None
if os.environ.get("COMPILE_MODE"):
    xFuserIdeogram46Model._get_compile_mode = lambda self: os.environ["COMPILE_MODE"]

from xfuser.runner import main  # noqa: E402

sys.argv = ["xfuser.runner", *sys.argv[1:]]
main()
