"""In-process A/B of upstream Ideogram46Transformer2DModel and the xDiT wrapper on one dumped step.

python parity_forward.py <step.pt> [--upstream-no-mask] [--wrapper-attn sdpa|sdpa_mask]

Both models share one GPU copy of the weights. Forward hooks record the first block's input
(the embedding) and every block's output; the first difference localizes a mismatch.
The wrapper's attention goes through plain SDPA here (no USP), so this checks its glue.
"""

import argparse

import torch
import torch.nn.functional as F
from diffusers import Ideogram46Transformer2DModel
from diffusers.models.transformers import transformer_ideogram4_6 as upstream_module

from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
    get_ideogram46_transformer_wrapper_class,
)

parser = argparse.ArgumentParser()
parser.add_argument("step")
parser.add_argument("--upstream-no-mask", action="store_true")
parser.add_argument("--wrapper-attn", default="sdpa", choices=["sdpa", "sdpa_mask"])
parser.add_argument("--inject-embed", action="store_true", help="feed the wrapper upstream's embedding")
args = parser.parse_args()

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

if args.upstream_no_mask:
    dispatch = upstream_module.dispatch_attention_fn

    def no_mask(*a, attn_mask=None, **kw):
        return dispatch(*a, attn_mask=None, **kw)

    upstream_module.dispatch_attention_fn = no_mask

full_mask = {}


def wrapper_attention(q, k, v, attention_kwargs=None, **_):
    if args.wrapper_attn == "sdpa_mask":
        mask = torch.ones(q.shape[0], 1, q.shape[2], k.shape[2], dtype=torch.bool, device=q.device)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return F.scaled_dot_product_attention(q, k, v)


wrapper._processor.attention_function = wrapper_attention

step = torch.load(args.step)
kwargs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in step["kwargs"].items()}
kwargs["return_dict"] = False
indicator = kwargs["indicator"][0]
keep = indicator != -1

records = {"upstream": {}, "wrapper": {}}


def hook(model_name, layer_name):
    def fn(module, inputs, output):
        records[model_name][layer_name] = output.detach()

    return fn


def pre_hook(model_name):
    def fn(module, inputs):
        records[model_name]["embed"] = inputs[0].detach()

    return fn


for name, model in (("upstream", upstream), ("wrapper", wrapper)):
    model.layers[0].register_forward_pre_hook(pre_hook(name))
    for index, block in enumerate(model.layers):
        block.register_forward_hook(hook(name, f"layer{index}"))
if args.inject_embed:
    wrapper.layers[0].register_forward_pre_hook(
        lambda module, inputs: (records["upstream"]["embed"][:, keep], *inputs[1:])
    )

with torch.no_grad():
    out_upstream = upstream(**kwargs)[0]
    out_wrapper = wrapper(**kwargs)[0]


def compare(name, a, b):
    exact = torch.equal(a, b)
    rel = ((a.float() - b.float()).norm() / b.float().norm()).item()
    print(f"{name:8s} rel {rel:.3e}  max abs {(a.float() - b.float()).abs().max().item():.3e}{'  EXACT' if exact else ''}")


compare("embed", records["wrapper"]["embed"] if not args.inject_embed else records["upstream"]["embed"][:, keep], records["upstream"]["embed"][:, keep])
for index in range(len(upstream.layers)):
    name = f"layer{index}"
    compare(name, records["wrapper"][name], records["upstream"][name][:, keep])
image = indicator == 2
compare("output", out_wrapper[:, image], out_upstream[:, image])
compare("vs dump", out_upstream[:, image].cpu(), step["output"][:, image.cpu()])
