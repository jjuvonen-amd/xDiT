"""Compare an xdit-run dump (probe) with a reference dump: per-step transformer inputs/outputs and decoder tensors."""
import sys, torch
def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()
X, R = sys.argv[1], sys.argv[2]
cx, cr = torch.load(f"{X}/calls.pt"), torch.load(f"{R}/calls.pt")
for i, (x, r) in enumerate(zip(cx, cr)):
    print(f"step {i}: in_video {rel(x['hidden_states'], r['hidden_states']):.3e} in_audio {rel(x['audio_hidden_states'], r['audio_hidden_states']):.3e} "
          f"text {rel(x['encoder_hidden_states'], r['encoder_hidden_states']):.3e} out_video {rel(x['out'][0], r['out'][0]):.3e} out_audio {rel(x['out'][1], r['out'][1]):.3e}")
fr = torch.load(f"{R}/final_latents.pt")
d = torch.load(f"{X}/decode.pt")
print("final video latents", rel(d["video_latents"] * 0 + d["video_latents"], fr["video"].float() / 1) if False else "")
for k, v in d.items():
    print(k, tuple(v.shape), v.dtype)
