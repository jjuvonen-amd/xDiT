"""Compare two mp4s: frame PSNR / max abs diff and audio rel L2 (after decoding)."""
import sys
import av
import numpy as np

def load(path):
    c = av.open(path)
    frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)]).astype(np.float64)
    c = av.open(path)
    audio = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=-1) if c.streams.audio else None
    return frames, audio

a, b = load(sys.argv[1]), load(sys.argv[2])
fa, fb = a[0], b[0]
mse = ((fa - fb) ** 2).mean()
psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
print(f"frames {fa.shape} vs {fb.shape}: max_abs {np.abs(fa - fb).max():.0f} psnr {psnr:.2f} dB")
if a[1] is not None and b[1] is not None:
    n = min(a[1].shape[-1], b[1].shape[-1])
    x, y = a[1][..., :n], b[1][..., :n]
    print(f"audio {a[1].shape} vs {b[1].shape}: rel_l2 {np.linalg.norm(x - y) / np.linalg.norm(y):.3e}")
