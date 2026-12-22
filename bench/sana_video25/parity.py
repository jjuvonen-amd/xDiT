"""Phase 5.1-5.2: port vs upstream.

1. In-process A/B: upstream SanaVideo25Model and xDiT's SanaVideo25Transformer filled from one state dict; every
   layer's (video delta, audio) outputs compared with forward hooks on the dumped first calls.
2. Port vs dump: the port (bf16 under autocast, as the pipeline runs it) on every dumped call, scored against the
   fp32 reference; upstream bf16's own error against fp32 is the yardstick.

usage: parity.py fewstep|base [--backend SDPA]   (single process, world size 1)
"""

import argparse
import json
import os

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def init_xdit(backend):
    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    import socket

    with socket.socket() as sock:  # a free port: several single-rank checks may run side by side
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    init_distributed_environment(rank=0, world_size=1, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}")
    initialize_model_parallel()
    engine_config, _ = xFuserArgs(attention_backend=backend).create_config()
    initialize_runtime_state(engine_config=engine_config)
    get_runtime_state().set_attention_backend(backend)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["fewstep", "base"])
    p.add_argument("--backend", default="SDPA")
    p.add_argument("--skip_ab", action="store_true")
    p.add_argument("--trim_upstream", action="store_true",
                   help="feed upstream the text trimmed to its valid length (same math, different GEMM shapes)")
    args = p.parse_args()
    init_xdit(args.backend)
    if args.trim_upstream:
        # Upstream passes its (now all-valid) text masks to SDPA; a mask of all True / all zero changes nothing
        # mathematically but selects a different SDPA kernel. Drop such masks so both sides run the same kernels.
        import torch.nn.functional as F

        sdpa = F.scaled_dot_product_attention

        def sdpa_without_full_masks(q, k, v, attn_mask=None, **kwargs):
            if attn_mask is not None and (bool(attn_mask.all()) if attn_mask.dtype == torch.bool
                                          else not bool(attn_mask.any())):
                attn_mask = None
            return sdpa(q, k, v, attn_mask=attn_mask, **kwargs)

        F.scaled_dot_product_attention = sdpa_without_full_masks

    from diffusion.model.nets.sana_video25 import SanaVideo25, enable_fewstep

    from xfuser.model_executor.models.customized.sana_video25 import SanaVideo25Transformer

    d = f"/ref/{args.tag}_a"
    root = snapshot_download("Efficient-Large-Model/SANA-Video_2.5", allow_patterns=["checkpoints/*"])
    ckpt = "SANA_Video_2.5_fewstep.safetensors" if args.tag == "fewstep" else "SANA_Video_2.5.safetensors"
    state = load_file(os.path.join(root, "checkpoints", ckpt), device="cuda")

    with init_empty_weights(include_buffers=False):
        port = SanaVideo25Transformer()
    if args.tag == "fewstep":
        port.enable_fewstep()
    missing, unexpected = port.load_state_dict(state, strict=False, assign=True)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    port = port.to("cuda").eval()

    text = torch.load(f"{d}/text.pt")
    calls = torch.load(f"{d}/calls.pt")
    fp32 = torch.load(f"{d}/fp32_calls.pt")
    yard = json.load(open(f"/work/results/{args.tag}_bf16_vs_fp32.json"))

    def call_inputs(c, trim=False):
        t, m = (text["text"], text["text_mask"]) if c["branch"] == "cond" else (text["null_text"], text["null_mask"])
        if trim:
            n = int(m.sum())
            t, m = t[:, :n], m[:, :n]
        kw = {k: c[k].cuda() for k in ("target_video_sigma", "target_audio_sigma") if k in c}
        return (c["video"].cuda(), c["audio"].cuda(), c["video_sigma"].cuda(), c["audio_sigma"].cuda(), t.cuda(),
                m.cuda(), c["fps"].cuda()), kw

    res = {"tag": args.tag, "backend": args.backend}

    # 1. In-process A/B with per-layer hooks.
    if not args.skip_ab:
        with init_empty_weights():
            up = SanaVideo25()
        if args.tag == "fewstep":
            enable_fewstep(up)
        up.load_state_dict(state, strict=True, assign=True)
        up = up.to("cuda", torch.bfloat16).eval()
        records = {"up": [], "port": []}

        def hook(name):
            def fn(module, inputs, output):
                records[name].append(tuple(o.detach().float() for o in output))
            return fn

        handles = [b.register_forward_hook(hook("up")) for b in up.audio.blocks]
        handles += [b.register_forward_hook(hook("port")) for b in port.audio.blocks]
        ab = []
        picks = [0] + ([1] if args.tag == "base" else [])  # first cond call, and the first uncond for base
        for i in picks:
            inputs, kw = call_inputs(calls[i])
            up_inputs, _ = call_inputs(calls[i], trim=args.trim_upstream)
            records["up"].clear()
            records["port"].clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                uv, ua = up(*up_inputs, **kw)
                pv, pa = port(*inputs, **kw)
            layers = [
                {"video_delta": rel(p_[0], u_[0]), "audio": rel(p_[1], u_[1]),
                 "bitexact": bool(torch.equal(p_[0], u_[0]) and torch.equal(p_[1], u_[1]))}
                for p_, u_ in zip(records["port"], records["up"])
            ]
            first_diff = next((j for j, layer in enumerate(layers) if not layer["bitexact"]), None)
            ab.append({
                "call": i, "branch": calls[i]["branch"], "video_rel": rel(pv, uv), "audio_rel": rel(pa, ua),
                "bitexact": bool(torch.equal(pv, uv) and torch.equal(pa, ua)), "first_diff_layer": first_diff,
                "layers": layers,
            })
            print("AB", json.dumps({k: v for k, v in ab[-1].items() if k != "layers"}))
        for h in handles:
            h.remove()
        res["ab"] = ab
        if args.trim_upstream:
            ce_v, ce_a = [], []
            for c, f in zip(calls, fp32):
                up_inputs, kw = call_inputs(c, trim=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    v, a = up(*up_inputs, **kw)
                ce_v.append(rel(v.cpu(), f["out_video"]))
                ce_a.append(rel(a.cpu(), f["out_audio"]))
            res["upstream_trimmed_vs_fp32"] = {"video": ce_v, "audio": ce_a}
            print("CONTROL", json.dumps(res["upstream_trimmed_vs_fp32"]))
        del up
        torch.cuda.empty_cache()

    # 2. Port vs dump, scored against fp32.
    pv_err, pa_err, vs_up_v, vs_up_a = [], [], [], []
    for c, f in zip(calls, fp32):
        inputs, kw = call_inputs(c)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            v, a = port(*inputs, **kw)
        pv_err.append(rel(v.cpu(), f["out_video"]))
        pa_err.append(rel(a.cpu(), f["out_audio"]))
        vs_up_v.append(rel(v.cpu(), c["out_video"]))
        vs_up_a.append(rel(a.cpu(), c["out_audio"]))
    res["port_vs_fp32"] = {
        "video": {"max": max(pv_err), "mean": sum(pv_err) / len(pv_err)},
        "audio": {"max": max(pa_err), "mean": sum(pa_err) / len(pa_err)},
    }
    res["upstream_bf16_vs_fp32"] = {"video": yard["video_rel_l2"], "audio": yard["audio_rel_l2"]}
    res["port_vs_upstream_bf16"] = {"video_max": max(vs_up_v), "audio_max": max(vs_up_a)}
    # Pass rule: per call, the port's error is no worse than upstream bf16's (small slack for rounding noise).
    worse = [
        i for i in range(len(calls))
        if pv_err[i] > 1.05 * yard["per_call_video"][i] + 1e-4 or pa_err[i] > 1.05 * yard["per_call_audio"][i] + 1e-4
    ]
    res["calls_worse_than_upstream"] = worse
    res["pass"] = not worse
    res["per_call"] = {"port_video": pv_err, "port_audio": pa_err}
    out = f"/work/results/parity_{args.tag}_{args.backend}{'_trimup' if args.trim_upstream else ''}.json"
    json.dump(res, open(out, "w"), indent=1)
    print("PER_CALL", json.dumps({"port_video": pv_err, "upstream_video": yard["per_call_video"],
                                  "port_audio": pa_err, "upstream_audio": yard["per_call_audio"]}))
    print("PARITY", json.dumps({k: res[k] for k in ("port_vs_fp32", "upstream_bf16_vs_fp32", "port_vs_upstream_bf16",
                                                    "calls_worse_than_upstream", "pass")}))


if __name__ == "__main__":
    main()
