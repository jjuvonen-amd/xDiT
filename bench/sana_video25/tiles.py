# usage: tiles.py out.png frames.pt [frames.pt ...]  -> rows = inputs, columns = 6 evenly spaced frames
import sys, torch
from PIL import Image
out, paths = sys.argv[1], sys.argv[2:]
rows = []
for p in paths:
    f = torch.load(p) if p.endswith(".pt") else None
    idx = torch.linspace(0, f.shape[0] - 1, 6).long()
    rows.append(torch.cat([f[i] for i in idx], dim=1))
img = torch.cat(rows, dim=0).numpy()
Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(out)
print(out, img.shape)
