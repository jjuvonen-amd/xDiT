"""Time one Ideogram 4.6 transformer forward on a dumped step, and break its kernel time down.

python prof_forward.py <step.pt> [--backend SDPA] [--compile] [--iters 5] [--profile]

Single GPU, the wrapper with its attention through the xDiT registry backend (no USP).
"""

import argparse
import collections

import torch

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType, AttnCall
from xfuser.core.distributed import runtime_state
from xfuser.model_executor.models.transformers.transformer_ideogram4_6 import (
    get_ideogram46_transformer_wrapper_class,
)

parser = argparse.ArgumentParser()
parser.add_argument("step")
parser.add_argument("--backend", default="SDPA")
parser.add_argument("--compile", default=None, help="torch.compile mode for each block")
parser.add_argument("--iters", type=int, default=5)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

# The wrapper counts steps on the runtime state; a standalone one has nothing to schedule.
runtime_state._RUNTIME = runtime_state.ExternalRuntimeState()

Wrapper = get_ideogram46_transformer_wrapper_class()
model = Wrapper.from_pretrained("ideogram-ai/Ideogram-4.6-dev", subfolder="transformer", torch_dtype=torch.bfloat16)
model = model.to("cuda").eval()
backend = AttentionBackendType[args.backend]
spec = registry.get(backend)
spec.resolved()


def attention(q, k, v, attention_kwargs=None, **_):
    out = spec.run(q, k, v, AttnCall(dropout_p=0.0, is_causal=False, attention_kwargs={}))
    return out[0] if isinstance(out, tuple) else out


model._processor.attention_function = attention
if args.compile:
    for index in range(len(model.layers)):
        model.layers[index] = torch.compile(model.layers[index], mode=args.compile)

step = torch.load(args.step)
kwargs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in step["kwargs"].items()}
kwargs["return_dict"] = False


def forward():
    with torch.no_grad():
        if args.compile == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        return model(**kwargs)[0]


for _ in range(3):
    forward()
torch.cuda.synchronize()
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(args.iters):
    forward()
end.record()
end.synchronize()
print(f"forward {start.elapsed_time(end) / args.iters:.1f} ms  (backend {args.backend}, compile {args.compile})")

if args.profile:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        forward()
        torch.cuda.synchronize()
    categories = collections.Counter()
    for event in prof.key_averages():
        name = event.key.lower()
        total = event.device_time_total / 1000
        if any(tag in name for tag in ("gemm", "cijk", "matmul", "_mm", "addmm", "hipblaslt", "mfma")):
            categories["gemm"] += total
        elif any(tag in name for tag in ("attn", "fmha", "flash", "attention", "sdpa")):
            categories["attention"] += total
        elif "norm" in name:
            categories["norm"] += total
        else:
            categories["other"] += total
    print("kernel time (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in categories.most_common()))
    print(prof.key_averages().table(sort_by="device_time_total", row_limit=15))
