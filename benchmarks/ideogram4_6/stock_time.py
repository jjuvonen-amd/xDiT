"""Time stock diffusers Ideogram46Pipeline without any dumping, by stage.

python stock_time.py [--height 2048 --width 2048] [--repeats 2]
CUDA events around the text encoder, each transformer call and the VAE decode; the rest of the
request is pipeline overhead (packing, the fp32 (B, len, 53248) prompt embeddings, the scheduler).
"""

import argparse
import functools
import time
from pathlib import Path

import torch
from diffusers import Ideogram46Pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--height", type=int, default=2048)
parser.add_argument("--width", type=int, default=2048)
parser.add_argument("--repeats", type=int, default=2)
args = parser.parse_args()

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", torch_dtype=torch.bfloat16).to("cuda")
events = []


def timed(stage, fn):
    @functools.wraps(fn)
    def inner(*a, **kw):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*a, **kw)
        end.record()
        events.append((stage, start, end))
        return out

    return inner


pipe.transformer.forward = timed("denoise", pipe.transformer.forward)
pipe.text_encoder.forward = timed("text", pipe.text_encoder.forward)
pipe.vae.decode = timed("vae", pipe.vae.decode)
prompt = Path("/output/inputs/poster_prompt.txt").read_text().strip()
for repeat in range(args.repeats):
    events.clear()
    torch.cuda.synchronize()
    start = time.perf_counter()
    pipe(prompt, height=args.height, width=args.width, generator=torch.Generator("cuda").manual_seed(0))
    torch.cuda.synchronize()
    total = time.perf_counter() - start
    stages = {"text": 0.0, "denoise": 0.0, "vae": 0.0}
    for name, s, e in events:
        stages[name] += s.elapsed_time(e) / 1000
    steps = sum(1 for name, _, _ in events if name == "denoise")
    print(
        f"repeat {repeat}: request {total:.2f} s | text {stages['text']:.3f} s | denoise {stages['denoise']:.2f} s "
        f"({stages['denoise'] / steps:.3f} s/step x {steps}) | vae {stages['vae']:.3f} s | "
        f"other {total - sum(stages.values()):.2f} s | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
        flush=True,
    )
