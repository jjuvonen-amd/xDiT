"""Unmodified diffusers Ideogram 4.6 dev run that dumps the tensors parity checks need.

python ref_run.py --out /output/ref/t2i_1024 --height 1024 --width 1024 [--image a.png --image b.png] [--repeats 2]

Per repeat r it writes r{r}/: step{i}.pt (transformer kwargs + output of every step),
latents.pt (the decoder input), image.png. With --image and no --height/--width the
output has the first reference's size, as in the model card.
"""

import argparse
import functools
import os
import time
from pathlib import Path

import torch
from diffusers import Ideogram46Pipeline
from diffusers.utils import load_image

PROMPT = (
    "A vintage travel poster for the coastal town of Saltwick: a red lighthouse on white cliffs at sunset, "
    "seagulls over turquoise water, bold art-deco lettering at the top that reads 'VISIT SALTWICK' and a small "
    "line at the bottom that reads 'By rail, 1932'."
)
EDIT_PROMPT = "Make the astronaut's suit bright red, keep everything else the same"
MULTI_PROMPT = "The cat from the second image sits on the astronaut's shoulder, keep the scene of the first image"


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="ideogram-ai/Ideogram-4.6-dev")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--no-snapback", action="store_true")
    args = parser.parse_args()

    pipe = Ideogram46Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.to("cuda")

    state = {"dir": None, "step": 0}
    forward = pipe.transformer.forward

    @functools.wraps(forward)
    def dumping_forward(*f_args, **kwargs):
        out = forward(*f_args, **kwargs)
        sample = out[0] if isinstance(out, tuple) else out.sample
        torch.save(
            {"kwargs": {k: cpu(v) for k, v in kwargs.items()}, "output": cpu(sample)},
            os.path.join(state["dir"], f"step{state['step']}.pt"),
        )
        state["step"] += 1
        return out

    pipe.transformer.forward = dumping_forward
    decode = pipe.vae.decode

    @functools.wraps(decode)
    def dumping_decode(z, *d_args, **d_kwargs):
        torch.save(cpu(z), os.path.join(state["dir"], "latents.pt"))
        return decode(z, *d_args, **d_kwargs)

    pipe.vae.decode = dumping_decode

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text().strip()
    else:
        prompt = args.prompt or {0: PROMPT, 1: EDIT_PROMPT}.get(len(args.image), MULTI_PROMPT)
    call = {"prompt": prompt, "height": args.height, "width": args.width, "snapback": not args.no_snapback}
    if args.image:
        call["reference_images"] = [[load_image(path) for path in args.image]]

    for repeat in range(args.repeats):
        state["dir"] = os.path.join(args.out, f"r{repeat}")
        state["step"] = 0
        os.makedirs(state["dir"], exist_ok=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = pipe(generator=torch.Generator("cuda").manual_seed(args.seed), **call).images[0]
        torch.cuda.synchronize()
        print(f"repeat {repeat}: {time.perf_counter() - start:.1f} s, size {image.size}", flush=True)
        image.save(os.path.join(state["dir"], "image.png"))
    print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
