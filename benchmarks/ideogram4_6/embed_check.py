"""Where do upstream's and the wrapper's embeddings differ, and which is closer to fp32?

python embed_check.py <step.pt>

The text projection (K = 53248) is the GEMM whose shape the wrapper changes most: upstream
runs it over every packed row, the wrapper over the text rows. Both are compared with the
same projection computed in fp32 from the same bf16 weights.
"""

import sys

import torch
from diffusers import Ideogram46Transformer2DModel

model = Ideogram46Transformer2DModel.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev", subfolder="transformer", torch_dtype=torch.bfloat16
).to("cuda")
step = torch.load(sys.argv[1])
kw = {k: v.to("cuda") for k, v in step["kwargs"].items() if isinstance(v, torch.Tensor)}
ind = kw["indicator"][0]
text = ind == 3
enc = kw["encoder_hidden_states"]


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


with torch.no_grad():
    mask = text.to(enc.dtype)[None, :, None]
    full = (model.llm_cond_proj(model.llm_cond_norm(enc * mask)) * mask)[:, text]
    rows = model.llm_cond_proj(model.llm_cond_norm(enc[:, text]))
    normed = model.llm_cond_norm(enc[:, text])
    exact = torch.nn.functional.linear(normed.float(), model.llm_cond_proj.weight.float(), model.llm_cond_proj.bias.float())
    print(f"text rows: {int(text.sum())} of {ind.numel()}")
    print(f"norm full vs rows equal: {torch.equal(model.llm_cond_norm(enc * mask)[:, text], normed)}")
    print(f"proj full-length vs text-rows: rel {rel(rows, full):.3e}  equal {torch.equal(rows, full)}")
    print(f"upstream (full-length) vs fp32: rel {rel(full, exact):.3e}")
    print(f"wrapper  (text rows)   vs fp32: rel {rel(rows, exact):.3e}")
    image = ind == 2
    x = kw["hidden_states"]
    img_full = (model.input_proj(x * image.to(x.dtype)[None, :, None]))[:, image]
    img_rows = model.input_proj(x[:, image])
    print(f"input_proj full-length vs image rows: rel {rel(img_rows, img_full):.3e}  equal {torch.equal(img_rows, img_full)}")
