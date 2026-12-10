"""Time and score xDiT attention backends at Ideogram 4.6's shapes (head dim 256).

python attn_bench.py [--backends AITER,SDPA,...] [--seq 4171,16459] [--heads 18,9,3]

Each backend runs through the registry (as USP calls it); rel-L2 against fp32 math SDPA.
Random q/k/v; RMS-normed q/k like the model's QK norm.
"""

import argparse

import torch
import torch.nn.functional as F

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType, AttnCall

parser = argparse.ArgumentParser()
parser.add_argument("--backends", default="SDPA,SDPA_FLASH,SDPA_EFFICIENT,AITER,AITER_FP8,AITER_FLYDSL,AITER_FLYDSL_FP8,AITER_SAGE")
parser.add_argument("--seq", default="4171,16459,65611")
parser.add_argument("--heads", default="18,9,6,3")
parser.add_argument("--iters", type=int, default=10)
args = parser.parse_args()


def timed(fn, iters):
    for _ in range(2):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


backends = []
for name in args.backends.split(","):
    backend = AttentionBackendType[name]
    spec = registry.find(backend)
    unmet = registry.available(backend) if spec is not None else "no spec"
    head_dims = spec.accepts.head_dims() if spec is not None else None
    if unmet is not None:
        print(f"{name}: unavailable ({unmet})")
        continue
    if head_dims is not None and 256 not in head_dims:
        print(f"{name}: does not accept head dim 256 (serves {head_dims})")
        continue
    registry.get(backend).resolved()
    backends.append(backend)

torch.manual_seed(0)
for seq in map(int, args.seq.split(",")):
    for heads in map(int, args.heads.split(",")):
        if seq > 20000 and heads < 18 and heads != 3:
            continue
        shape = (1, heads, seq, 256)
        q = F.rms_norm(torch.randn(shape, device="cuda"), (256,)).bfloat16()
        k = F.rms_norm(torch.randn(shape, device="cuda"), (256,)).bfloat16()
        v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()) if seq <= 20000 else None
        flops = 4 * heads * seq * seq * 256
        for backend in backends:
            spec = registry.get(backend)

            def call():
                return spec.run(q, k, v, AttnCall(dropout_p=0.0, is_causal=False, attention_kwargs={}))

            try:
                out = call()
                out = out[0] if isinstance(out, tuple) else out
                rel = float("nan") if ref is None else ((out.float() - ref).norm() / ref.norm()).item()
                ms = timed(call, args.iters)
                print(
                    f"S={seq:6d} H={heads:2d} {backend.name:18s} {ms:8.3f} ms  {flops / ms / 1e9:7.1f} TFLOP/s  rel {rel:.2e}",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                print(f"S={seq:6d} H={heads:2d} {backend.name:18s} failed: {type(error).__name__}: {str(error)[:150]}")
        del q, k, v, ref
        torch.cuda.empty_cache()
