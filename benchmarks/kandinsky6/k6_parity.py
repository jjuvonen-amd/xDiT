"""Kandinsky 6 parity on a dumped transformer call.

--ab (world size 1): diffusers Kandinsky6Transformer3DModel vs the xDiT wrapper with the same weights, compared
block by block with forward hooks (expect bit-exact with --backend SDPA).

Otherwise (torchrun, N ranks): the xDiT wrapper with --ulysses/--ring degrees on the dumped call(s), each scored
against the dumped reference output (rel L2), printed by rank 0.

  torchrun --nproc_per_node 1 k6_parity.py --dump /work/ref/run1 --ab
  torchrun --nproc_per_node 8 k6_parity.py --dump /work/ref/odd --ulysses 8 --calls 0,5,9
"""

import argparse
import json
import os

import torch

MODEL = "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers"


def rel(a, b):
    a, b = a.float(), b.float().to(a.device)
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def init(ulysses, ring, backend):
    from xfuser.config.args import xFuserArgs
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    init_distributed_environment(rank=rank, world_size=world, local_rank=local)
    initialize_model_parallel(ring_degree=ring, ulysses_degree=ulysses)
    args = xFuserArgs()
    args.ulysses_degree = ulysses
    args.ring_degree = ring
    engine_config, _ = args.create_config()
    initialize_runtime_state(engine_config=engine_config)
    if backend:
        get_runtime_state().set_attention_backend(backend)
    return rank, engine_config


def call_kwargs(call, device):
    kw = {}
    for k, v in call.items():
        if k == "out":
            continue
        if isinstance(v, torch.Tensor):
            v = v.to(device)
        elif isinstance(v, tuple):
            v = tuple(t.to(device) for t in v)
        kw[k] = v
    kw["return_dict"] = False
    return kw


def block_list(model):
    return [
        *(("vtext", i, b) for i, b in enumerate(model.video_text_transformer_blocks)),
        *(("atext", i, b) for i, b in enumerate(model.audio_text_transformer_blocks)),
        *(("fused", i, b) for i, b in enumerate(model.visual_transformer_blocks)),
    ]


def fp32_truth(a, calls_all):
    """diffusers' transformer in fp32 on the dumped (bf16) inputs: the reference both bf16 paths are judged by."""
    from diffusers import Kandinsky6Transformer3DModel

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model = Kandinsky6Transformer3DModel.from_pretrained(
        a.model, subfolder="transformer", torch_dtype=torch.float32, local_files_only=True
    ).to(device).eval()
    calls = torch.load(f"{a.dump}/calls.pt")
    if calls_all is None:
        calls_all = list(range(len(calls)))
    truth = {}
    for ci in calls_all:
        kw = call_kwargs(calls[ci], device)
        kw = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in kw.items()}
        with torch.no_grad():
            out = model(**kw)
        truth[ci] = tuple(o.cpu() for o in out)
        print(f"call {ci}: dump vs fp32 rel {[rel(d, t) for d, t in zip(calls[ci]['out'], truth[ci])]}", flush=True)
    torch.save(truth, f"{a.dump}/truth_fp32.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump", required=True)
    p.add_argument("--ab", action="store_true")
    p.add_argument("--ulysses", type=int, default=1)
    p.add_argument("--ring", type=int, default=1)
    p.add_argument("--backend", default="SDPA")
    p.add_argument("--calls", default="0")
    p.add_argument("--json_out", default=None)
    p.add_argument("--compile", action="store_true", help="torch.compile each text/fused block, as the runner does")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--fp32_truth", action="store_true", help="run diffusers in fp32 on every call; save {dump}/truth_fp32.pt")
    p.add_argument("--emulate_casts", action="store_true", help="torch._inductor.config.emulate_precision_casts = True")
    a = p.parse_args()

    calls_all = [int(c) for c in a.calls.split(",")] if a.calls != "all" else None
    if a.fp32_truth:
        return fp32_truth(a, calls_all)
    if a.emulate_casts:
        import torch._inductor.config as inductor_config

        inductor_config.emulate_precision_casts = True
    rank, engine_config = init(a.ulysses, a.ring, a.backend)
    from types import SimpleNamespace

    from xfuser.core.distributed import get_runtime_state, initialize_runtime_state
    from xfuser.model_executor.models.transformers.transformer_kandinsky6 import (
        xFuserKandinsky6Transformer3DWrapper,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    port = xFuserKandinsky6Transformer3DWrapper.from_pretrained(
        a.model, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    view = SimpleNamespace(
        transformer=SimpleNamespace(
            config=SimpleNamespace(num_attention_heads=32, attention_head_dim=128, patch_size=2, in_channels=33)
        ),
        vae_scale_factor=8,
    )
    initialize_runtime_state(pipeline=view, engine_config=engine_config)
    if a.backend:
        get_runtime_state().set_attention_backend(a.backend)
    if a.compile:
        for name in ("video_text_transformer_blocks", "audio_text_transformer_blocks", "visual_transformer_blocks"):
            blocks = getattr(port, name)
            for i in range(len(blocks)):
                blocks[i] = torch.compile(blocks[i])
    calls = torch.load(f"{a.dump}/calls.pt")
    if calls_all is None:
        calls_all = list(range(len(calls)))
    truth_path = f"{a.dump}/truth_fp32.pt"
    truth = torch.load(truth_path) if os.path.exists(truth_path) else None
    results = {}

    if a.ab:
        from diffusers import Kandinsky6Transformer3DModel

        ref = Kandinsky6Transformer3DModel.from_pretrained(
            a.model, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()
        # Same weights, both loaded by from_pretrained (fp32 modules kept fp32 in both).
        ref_sd, port_sd = ref.state_dict(), port.state_dict()
        assert ref_sd.keys() == port_sd.keys(), set(ref_sd) ^ set(port_sd)
        assert all(torch.equal(ref_sd[k], port_sd[k]) and ref_sd[k].dtype == port_sd[k].dtype for k in ref_sd)
        for ci in calls_all:
            kw = call_kwargs(calls[ci], device)
            ref_outs, port_outs = [], []
            hooks = []
            for store, model in ((ref_outs, ref), (port_outs, port)):
                for name, i, blk in block_list(model):
                    hooks.append(
                        blk.register_forward_hook(
                            lambda m, args, out, store=store, name=name, i=i: store.append(
                                (f"{name}{i}", [o.detach().clone() for o in (out if isinstance(out, tuple) else (out,)) if o is not None])
                            )
                        )
                    )
            with torch.no_grad():
                ref_out = ref(**kw)
                port_out = port(**kw)
            for h in hooks:
                h.remove()
            first_diff = None
            for (n, ro), (_, po) in zip(ref_outs, port_outs):
                if not all(torch.equal(r, q) for r, q in zip(ro, po)):
                    first_diff = n
                    print(f"call {ci}: first differing block {n}: rel {[rel(q, r) for r, q in zip(ro, po)]}")
                    break
            exact = [torch.equal(r, q) for r, q in zip(ref_out, port_out)]
            dump_exact = [torch.equal(r.cpu(), d) for r, d in zip(ref_out, calls[ci]["out"])]
            res = {
                "port_vs_ref_bit_exact": exact,
                "port_vs_ref_rel_l2": [rel(q, r) for r, q in zip(ref_out, port_out)],
                "ref_vs_dump_bit_exact": dump_exact,
                "port_vs_dump_rel_l2": [rel(q, d) for q, d in zip(port_out, calls[ci]["out"])],
                "first_diff_layer": first_diff,
            }
            print(f"call {ci}: {json.dumps(res)}", flush=True)
            results[ci] = res
    else:
        for ci in calls_all:
            kw = call_kwargs(calls[ci], device)
            with torch.no_grad():
                out = port(**kw)
            res = {"rel_l2_vs_dump": [rel(o, d) for o, d in zip(out, calls[ci]["out"])]}
            if truth is not None:
                res["rel_l2_vs_fp32"] = [rel(o, t) for o, t in zip(out, truth[ci])]
                res["dump_rel_l2_vs_fp32"] = [rel(d, t) for d, t in zip(calls[ci]["out"], truth[ci])]
            if rank == 0:
                print(f"call {ci} u{a.ulysses} r{a.ring} {a.backend}{' compile' if a.compile else ''}: {json.dumps(res)}", flush=True)
            results[ci] = res
    if rank == 0 and a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"args": vars(a), "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
