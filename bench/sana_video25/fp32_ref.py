"""fp32 reference: rerun every dumped upstream call through upstream's model in fp32 (no autocast).

Writes /ref/<tag>_a/fp32_calls.pt (outputs) and /work/results/<tag>_bf16_vs_fp32.json (upstream bf16's own error,
the yardstick for the port, SP, compile, FP8).
usage: fp32_ref.py fewstep|base
"""

import json
import os
import sys

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from diffusion.model.nets.sana_video25 import SanaVideo25, enable_fewstep


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    tag = sys.argv[1]
    d = f"/ref/{tag}_a"
    root = snapshot_download("Efficient-Large-Model/SANA-Video_2.5", allow_patterns=["checkpoints/*"])
    with init_empty_weights():
        model = SanaVideo25()
    ckpt = "SANA_Video_2.5_fewstep.safetensors" if tag == "fewstep" else "SANA_Video_2.5.safetensors"
    if tag == "fewstep":
        enable_fewstep(model)
    model.load_state_dict(load_file(os.path.join(root, "checkpoints", ckpt)), strict=True, assign=True)
    model = model.to("cuda", torch.float32).eval()
    text = torch.load(f"{d}/text.pt")
    calls = torch.load(f"{d}/calls.pt")
    outs, video_err, audio_err = [], [], []
    with torch.no_grad():
        for c in calls:
            t, m = (text["text"], text["text_mask"]) if c["branch"] == "cond" else (text["null_text"], text["null_mask"])
            kw = {k: c[k].cuda().float() for k in ("target_video_sigma", "target_audio_sigma") if k in c}
            v, a = model(
                c["video"].cuda().float(), c["audio"].cuda().float(), c["video_sigma"].cuda().float(),
                c["audio_sigma"].cuda().float(), t.cuda().float(), m.cuda(), c["fps"].cuda().float(), **kw,
            )
            outs.append({"out_video": v.cpu(), "out_audio": a.cpu()})
            video_err.append(rel(c["out_video"], v.cpu()))
            audio_err.append(rel(c["out_audio"], a.cpu()))
    torch.save(outs, f"{d}/fp32_calls.pt")
    res = {
        "tag": tag, "num_calls": len(calls),
        "video_rel_l2": {"max": max(video_err), "mean": sum(video_err) / len(video_err)},
        "audio_rel_l2": {"max": max(audio_err), "mean": sum(audio_err) / len(audio_err)},
        "per_call_video": video_err, "per_call_audio": audio_err,
    }
    os.makedirs("/work/results", exist_ok=True)
    json.dump(res, open(f"/work/results/{tag}_bf16_vs_fp32.json", "w"), indent=1)
    print("FP32_DONE", json.dumps({k: res[k] for k in ("video_rel_l2", "audio_rel_l2")}))


if __name__ == "__main__":
    main()
