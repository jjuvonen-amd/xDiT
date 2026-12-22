"""Which GEMMs a SANA-Video 2.5 forward runs, with shapes, time and achieved TFLOPS (1 GPU, eager, 5 s 768p).

Maps each aten mm/addmm/bmm/linear call (with input shapes) to the device time of its kernels.
usage: gemm_shapes.py [--frames 16] [--tokens_div 1]   (tokens_div 8 emulates the per-rank length under Ulysses 8)
"""

import argparse
import collections
import json
import math
import os

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from parity import init_xdit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=16)
    args = p.parse_args()
    init_xdit("SDPA")
    from xfuser.model_executor.models.customized.sana_video25 import SanaVideo25Transformer

    root = snapshot_download("Efficient-Large-Model/SANA-Video_2.5", allow_patterns=["checkpoints/*"])
    with init_empty_weights(include_buffers=False):
        model = SanaVideo25Transformer()
    model.enable_fewstep()
    model.load_state_dict(load_file(os.path.join(root, "checkpoints/SANA_Video_2.5_fewstep.safetensors"),
                                    device="cuda"), strict=True, assign=True)
    model = model.cuda().eval()
    text = torch.load("/ref/fewstep_a/text.pt")
    g = torch.Generator("cuda").manual_seed(0)
    video = torch.randn(1, 128, args.frames, 24, 42, device="cuda", generator=g)
    audio = torch.randn(1, (args.frames - 1) * 8 // 24 * 40, 64, device="cuda", generator=g)
    s, z = torch.tensor([0.9], device="cuda"), torch.zeros(1, device="cuda")
    inputs = (video, audio, s, s, text["text"].cuda(), text["text_mask"].cuda(), torch.tensor([24.0], device="cuda"))

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(*inputs, target_video_sigma=z, target_audio_sigma=z)

    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True) as prof:
        run()
        torch.cuda.synchronize()
    rows = collections.defaultdict(lambda: {"calls": 0, "us": 0.0})
    for e in prof.key_averages(group_by_input_shape=True):
        if e.key not in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul_out", "aten::_scaled_mm"):
            continue
        if e.device_time_total <= 0:
            continue
        r = rows[(e.key, str(e.input_shapes))]
        r["calls"] += e.count
        r["us"] += e.device_time_total
    out = []
    for (op, shapes), r in rows.items():
        dims = eval(shapes)  # noqa: S307 - profiler shape strings
        mats = [d for d in dims if isinstance(d, list) and len(d) >= 2]
        flops = None
        if op == "aten::addmm" and len(mats) >= 2:
            a, b = mats[-2], mats[-1]
            flops = 2 * a[0] * a[1] * b[1]
        elif op == "aten::mm" and len(mats) >= 2:
            a, b = mats[0], mats[1]
            flops = 2 * a[0] * a[1] * b[1]
        elif op == "aten::bmm" and len(mats) >= 2:
            a, b = mats[0], mats[1]
            flops = 2 * a[0] * a[1] * a[2] * b[2]
        per_call = r["us"] / r["calls"]
        out.append({"op": op, "shapes": shapes, "calls": r["calls"], "ms_total": r["us"] / 1e3, "us_per_call": per_call,
                    "tflops": (flops / (per_call * 1e-6) / 1e12) if flops else None})
    out.sort(key=lambda r: -r["ms_total"])
    total = sum(r["ms_total"] for r in out)
    print(f"GEMM total {total:.1f} ms per forward")
    for r in out[:20]:
        tf = f"{r['tflops']:.0f}" if r["tflops"] else "-"
        print(f"{r['ms_total']:8.2f} ms {r['calls']:4d}x {r['us_per_call']:8.1f} us {tf:>5s} TF  {r['op']} {r['shapes']}")
    json.dump(out, open(f"/work/results/profile/gemm_shapes_f{args.frames}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
