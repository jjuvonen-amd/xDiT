"""Where stock diffusers' transformer time goes, against the xDiT wrapper, on one dumped step.

python stock_gap.py <step.pt>
Eager, one GPU, SDPA everywhere. Rows: upstream as shipped (dense boolean segment mask, every
role projected over the whole packed row); upstream without the mask; the wrapper (no mask,
per-role projections).
"""

import sys

import torch
import torch.nn.functional as F
from diffusers import Ideogram46Transformer2DModel
from diffusers.models.transformers import transformer_ideogram4_6 as upstream_module

from xfuser.core.distributed import runtime_state
from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
    get_ideogram46_transformer_wrapper_class,
)

runtime_state._RUNTIME = runtime_state.ExternalRuntimeState()
step = torch.load(sys.argv[1])
kwargs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in step["kwargs"].items()}
kwargs["return_dict"] = False

upstream = Ideogram46Transformer2DModel.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev", subfolder="transformer", torch_dtype=torch.bfloat16
).to("cuda")
upstream.eval()
Wrapper = get_ideogram46_transformer_wrapper_class()
with torch.device("meta"):
    wrapper = Wrapper.from_config(upstream.config)
wrapper.load_state_dict(upstream.state_dict(), assign=True)
wrapper.rotary_emb.inv_freq = upstream.rotary_emb.inv_freq
wrapper.eval()
wrapper._processor.attention_function = lambda q, k, v, **_: F.scaled_dot_product_attention(q, k, v)


def timed(fn, iters=3):
    with torch.no_grad():
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
    return start.elapsed_time(end) / iters


print(f"upstream, masked SDPA:   {timed(lambda: upstream(**kwargs)):7.1f} ms", flush=True)
dispatch = upstream_module.dispatch_attention_fn
upstream_module.dispatch_attention_fn = lambda *a, attn_mask=None, **kw: dispatch(*a, attn_mask=None, **kw)
print(f"upstream, no mask:       {timed(lambda: upstream(**kwargs)):7.1f} ms", flush=True)
print(f"wrapper (per-role proj): {timed(lambda: wrapper(**kwargs)):7.1f} ms", flush=True)
