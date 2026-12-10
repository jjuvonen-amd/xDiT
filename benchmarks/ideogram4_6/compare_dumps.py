"""Compare two Ideogram 4.6 dump dirs step by step (image rows of the transformer output and input).

python compare_dumps.py <reference dir> <candidate dir> [image_a.png image_b.png]
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


ref_dir, cand_dir = Path(sys.argv[1]), Path(sys.argv[2])
steps = sorted(ref_dir.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
for path in steps:
    ref = torch.load(path)
    cand = torch.load(cand_dir / path.name)
    image = (ref["kwargs"]["indicator"] == 2)[0]
    out_r, out_c = ref["output"][:, image], cand["output"][:, image]
    in_r, in_c = ref["kwargs"]["hidden_states"][:, image], cand["kwargs"]["hidden_states"][:, image]
    exact = torch.equal(out_r, out_c)
    print(
        f"{path.stem:7s} input rel {rel(in_c, in_r):.3e}  output rel {rel(out_c, out_r):.3e}"
        f"  max abs {(out_c.float() - out_r.float()).abs().max().item():.3e}{'  EXACT' if exact else ''}"
    )
if len(sys.argv) == 5:
    a = np.asarray(Image.open(sys.argv[3]).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(sys.argv[4]).convert("RGB"), dtype=np.float64)
    mse = ((a - b) ** 2).mean()
    print(f"image PSNR {10 * np.log10(255**2 / mse) if mse else float('inf'):.2f} dB")
