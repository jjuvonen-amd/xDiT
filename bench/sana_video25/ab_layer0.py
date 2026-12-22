"""Localize the first upstream/port difference: hook same-named submodules in both trees on the first dumped call.

Modules that see the text sequence (trimmed in the port) are compared on the shared prefix of their outputs.
usage: ab_layer0.py fewstep [--backend SDPA] [--layers 0]
"""

import argparse
import json
import os

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from parity import init_xdit, rel  # noqa: E402  (same directory)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--backend", default="SDPA")
    p.add_argument("--layers", type=int, nargs="*", default=[0])
    args = p.parse_args()
    init_xdit(args.backend)
    from diffusion.model.nets.sana_video25 import SanaVideo25, enable_fewstep

    from xfuser.model_executor.models.customized.sana_video25 import SanaVideo25Transformer

    d = f"/ref/{args.tag}_a"
    root = snapshot_download("Efficient-Large-Model/SANA-Video_2.5", allow_patterns=["checkpoints/*"])
    ckpt = "SANA_Video_2.5_fewstep.safetensors" if args.tag == "fewstep" else "SANA_Video_2.5.safetensors"
    state = load_file(os.path.join(root, "checkpoints", ckpt), device="cuda")
    with init_empty_weights(include_buffers=False):
        port = SanaVideo25Transformer()
    with init_empty_weights():
        up = SanaVideo25()
    if args.tag == "fewstep":
        port.enable_fewstep()
        enable_fewstep(up)
    port.load_state_dict(state, strict=True, assign=True)
    up.load_state_dict(state, strict=True, assign=True)
    port, up = port.cuda().eval(), up.cuda().to(torch.bfloat16).eval()

    names = ["video.x_embedder", "video.t_embedder", "video.t_block", "video.text_conditioning_projection",
             "video.y_embedder.y_proj", "video.attention_y_norm", "audio.x_embedder", "audio.y_proj"]
    for i in args.layers:
        for sub in ["norm1", "attn", "attn.qkv", "attn.q_norm", "attn.k_norm", "attn.beta_proj", "attn.o_norm",
                    "attn.output_gate", "attn.proj", "cross_attn", "cross_attn.q_linear", "cross_attn.kv_linear",
                    "cross_attn.proj", "mlp"]:
            names.append(f"video.blocks.{i}.{sub}")
        for sub in ["norm1", "attn", "attn.q", "attn.out", "cross_attn", "cross_attn.k", "cross_attn.out",
                    "av_cross_attn", "av_cross_attn.to_audio", "av_cross_attn.to_audio.out", "av_cross_attn.to_video",
                    "mlp", ""]:
            names.append(f"audio.blocks.{i}" + (f".{sub}" if sub else ""))
    rec = {"up": {}, "port": {}}

    def hook(tree, name):
        def fn(module, inputs, output):
            out = output if isinstance(output, tuple) else (output,)
            rec[tree].setdefault(name, [t.detach().float().clone() for t in out if torch.is_tensor(t)])
        return fn

    handles = []
    for tree, model in (("up", up), ("port", port)):
        mods = dict(model.named_modules())
        for n in names:
            if n in mods:
                handles.append(mods[n].register_forward_hook(hook(tree, n)))
    text = torch.load(f"{d}/text.pt")
    c = torch.load(f"{d}/calls.pt")[0]
    kw = {k: c[k].cuda() for k in ("target_video_sigma", "target_audio_sigma") if k in c}
    inputs = (c["video"].cuda(), c["audio"].cuda(), c["video_sigma"].cuda(), c["audio_sigma"].cuda(),
              text["text"].cuda(), text["text_mask"].cuda(), c["fps"].cuda())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        up(*inputs, **kw)
        port(*inputs, **kw)
    rows = []
    for n in names:
        if n not in rec["up"] or n not in rec["port"]:
            rows.append({"module": n, "missing": [t for t in ("up", "port") if n not in rec[t]]})
            continue
        u, q = rec["up"][n][0], rec["port"][n][0]
        if u.shape != q.shape:  # text sequence trimmed in the port: compare the shared prefix along the token dim
            dim = next(i for i, (a, b) in enumerate(zip(u.shape, q.shape)) if a != b)
            u = u.narrow(dim, 0, q.shape[dim])
        rows.append({"module": n, "shape": list(q.shape), "rel": rel(q, u), "bitexact": bool(torch.equal(q, u)),
                     "dtype_up": str(rec["up"][n][0].dtype)})
    for r in rows:
        print(json.dumps(r))
    json.dump(rows, open(f"/work/results/ab_layers_{args.tag}_{args.backend}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
