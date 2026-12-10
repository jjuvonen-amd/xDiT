"""Does xDiT's MHA v4 launch path work at head dim 256? Accuracy and speed against SDPA.

python mha_v4_hd256.py
Calls the xDiT kernel function directly (the registry's HEAD_DIM(128) gate is bypassed), so the
launch, quantizers and LSE are xDiT's own. Q/K are RMS-normed like the model's QK norm.
"""

import torch
import torch.nn.functional as F

from xfuser.core.attention.backends.aiter_mha_v4 import kernel
from xfuser.core.attention.backends.aiter_mha_v4.spec import FORMATS
from xfuser.core.attention.spec import AttnCall

FMTS = {fmt.name: fmt for fmt in FORMATS}
CANDIDATES = ["BF16", "MXFP8", "F6F6", "MXFP4", "MXFP6", "BF16FP8"]


def timed(fn, iters=10):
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


def inputs(heads, seq_q, seq_k):
    q = F.rms_norm(torch.randn(1, heads, seq_q, 256, device="cuda"), (256,)).bfloat16()
    k = F.rms_norm(torch.randn(1, heads, seq_k, 256, device="cuda"), (256,)).bfloat16()
    v = torch.randn(1, heads, seq_k, 256, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def reference(q, k, v):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q.float(), k.float(), v.float())


call = AttnCall(dropout_p=0.0, is_causal=False, attention_kwargs={})
torch.manual_seed(0)

print("== correctness incl. short keys (H=18, Sq=256)")
for seq_k in (16, 64, 65, 300, 4171):
    q, k, v = inputs(18, 256, seq_k)
    ref = reference(q, k, v)
    row = []
    for name in CANDIDATES:
        try:
            out = kernel.mha_v4_dense(q, k, v, call, fmt=FMTS[name])[0]
            row.append(f"{name} {((out.float() - ref).norm() / ref.norm()).item():.2e}")
        except Exception as error:  # noqa: BLE001
            row.append(f"{name} refused ({type(error).__name__}: {str(error)[:70]})")
    sdpa = F.scaled_dot_product_attention(q, k, v)
    row.append(f"SDPA {((sdpa.float() - ref).norm() / ref.norm()).item():.2e}")
    print(f"Sk={seq_k:5d}: " + " | ".join(row), flush=True)

print("== speed (TFLOP/s) and rel-L2 at Ideogram shapes")
for seq, heads in ((16459, 18), (16459, 3), (4171, 18), (65611, 18), (65611, 3)):
    q, k, v = inputs(heads, seq, seq)
    ref = reference(q, k, v) if seq <= 20000 else None
    flops = 4 * heads * seq * seq * 256
    results = []
    ms = timed(lambda: F.scaled_dot_product_attention(q, k, v))
    results.append(f"SDPA {flops / ms / 1e9:6.0f}")
    for name in CANDIDATES:
        try:
            out = kernel.mha_v4_dense(q, k, v, call, fmt=FMTS[name])[0]
            rel = "" if ref is None else f" ({((out.float() - ref).norm() / ref.norm()).item():.1e})"
            ms = timed(lambda: kernel.mha_v4_dense(q, k, v, call, fmt=FMTS[name]))
            results.append(f"{name} {flops / ms / 1e9:6.0f}{rel}")
        except Exception as error:  # noqa: BLE001
            results.append(f"{name} refused")
    print(f"S={seq:6d} H={heads:2d}: " + " | ".join(results), flush=True)
    del q, k, v, ref
    torch.cuda.empty_cache()
