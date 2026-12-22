"""Profile one SANA-Video 2.5 transformer forward at 1344x768 x 5 s on one GPU (few-step weights).

Writes a chrome trace and a table of the top ops by device time; groups kernels into categories.
usage: profile_forward.py [--backend SDPA] [--cross SDPA] [--name X]
"""

import argparse
import json
import os
import re

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from parity import init_xdit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="SDPA")
    p.add_argument("--cross", default=None)
    p.add_argument("--name", default="fwd")
    p.add_argument("--frames", type=int, default=16)
    args = p.parse_args()
    init_xdit(args.backend)
    if args.cross:
        from xfuser.core.attention.spec import AttentionBackendType
        from xfuser.core.distributed import get_runtime_state

        get_runtime_state().cross_attention_backend = AttentionBackendType[args.cross]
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
    s = torch.tensor([0.9], device="cuda")
    z = torch.zeros(1, device="cuda")
    inputs = (video, audio, s, s, text["text"].cuda(), text["text_mask"].cuda(), torch.tensor([24.0], device="cuda"))

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(*inputs, target_video_sigma=z, target_audio_sigma=z)

    for _ in range(2):
        run()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(3):
        run()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / 3
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                            torch.profiler.ProfilerActivity.CPU]) as prof:
        run()
        torch.cuda.synchronize()
    os.makedirs("/work/results/profile", exist_ok=True)
    prof.export_chrome_trace(f"/work/results/profile/{args.name}.json")
    events = [e for e in prof.key_averages() if e.device_time_total > 0]
    total = sum(e.self_device_time_total for e in events)
    cats = {}
    rules = [("gemm", r"gemm|Cijk|matmul|addmm|mm_|hipblaslt|wvSplitK|_gemm"), ("attention", r"attn|fmha|flash|mha"),
             ("fp64/complex (RoPE)", r"complex|double|mul.*c10::complex|view_as"),
             ("norm", r"norm|rsqrt"), ("elementwise", r"elementwise|vectorized|unrolled"),
             ("reduce", r"reduce"), ("copy/cat", r"copy|cat|Cat")]
    rows = []
    for e in sorted(events, key=lambda e: -e.self_device_time_total):
        if e.self_device_time_total <= 0:
            continue
        cat = next((c for c, r in rules if re.search(r, e.key, re.I)), "other")
        cats[cat] = cats.get(cat, 0) + e.self_device_time_total
        rows.append({"op": e.key[:120], "ms": e.self_device_time_total / 1e3, "calls": e.count, "cat": cat})
    res = {"name": args.name, "forward_ms": ms, "profiled_device_ms": total / 1e3,
           "categories_ms": {k: v / 1e3 for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}, "top": rows[:40]}
    json.dump(res, open(f"/work/results/profile/{args.name}.json.summary", "w"), indent=1)
    print("FORWARD_MS", ms)
    print("CATEGORIES", json.dumps(res["categories_ms"]))
    for r in rows[:25]:
        print(f"{r['ms']:9.2f} ms {r['calls']:5d}  {r['cat']:20s} {r['op']}")


if __name__ == "__main__":
    main()
