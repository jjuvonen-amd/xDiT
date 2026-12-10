"""Time the magic-prompt upsampler: tokens per LoRA call and decode speed.

python upsample_bench.py [--static]
--static: ask generate for a static KV cache (cache_implementation="static"), which lets
          transformers compile the decode step.
"""

import argparse
import time

import torch
from diffusers import ModularPipeline
from peft.tuners.tuners_utils import cast_adapter_dtype
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLModel

parser = argparse.ArgumentParser()
parser.add_argument("--static", action="store_true")
parser.add_argument("--repeats", type=int, default=2)
parser.add_argument("--overlap", action="store_true", help="xDiT's compute/comm reorder passes, as the runner sets them")
parser.add_argument("--partition", action="store_true", help="xDiT's custom_should_partition_ops")
args = parser.parse_args()
if args.partition:
    ops = torch._inductor.config.custom_should_partition_ops
    torch._inductor.config.custom_should_partition_ops = [*ops, "prims::device_put"]
if args.overlap:
    torch._inductor.config.reorder_for_compute_comm_overlap = True
    torch._inductor.config.reorder_for_compute_comm_overlap_passes = [
        "reorder_compute_for_overlap",
        "sink_waits",
        "raise_comms",
    ]

repo = "ideogram-ai/Ideogram-4.6-dev"
text_encoder = Qwen3VLModel.from_pretrained(repo, subfolder="text_encoder", dtype=torch.bfloat16).to("cuda")
upsampler = ModularPipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-prompt-enhancer", trust_remote_code=True)
upsampler.update_components(text_encoder=text_encoder)
upsampler.load_components(names=["prompt_enhancer_head", "processor"], dtype=torch.bfloat16, trust_remote_code=True)
lora = {"adapter_name": "magic_prompt", "adapter_kwargs": {"subfolder": "magic_prompt_lora"}}
text_encoder.load_adapter(repo, **lora)
cast_adapter_dtype(text_encoder, "magic_prompt")
text_encoder.load_adapter(repo, **lora, hotswap=True)
upsampler.prompt_enhancer_head.to("cuda")
text_encoder.enable_adapters()

calls = []
generate = Qwen3VLForConditionalGeneration.generate


def timed_generate(self, *a, **kw):
    if args.static:
        kw["generation_config"].cache_implementation = "static"
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = generate(self, *a, **kw)
    torch.cuda.synchronize()
    new = out.shape[1] - kw["input_ids"].shape[1]
    calls.append((kw["input_ids"].shape[1], new, time.perf_counter() - start))
    return out


Qwen3VLForConditionalGeneration.generate = timed_generate
for repeat in range(args.repeats):
    calls.clear()
    start = time.perf_counter()
    caption = upsampler(
        prompt="a poster for a bake sale that says 'Sweet Saturday'",
        height=1024,
        width=1024,
        generator=torch.Generator("cuda").manual_seed(0),
        output="prompt",
    )[0]
    total = time.perf_counter() - start
    detail = ", ".join(f"prompt {p} new {n} in {s:.1f} s ({n / s:.1f} tok/s)" for p, n, s in calls)
    print(f"repeat {repeat}: {total:.1f} s; {detail}", flush=True)
print(caption[:300])
