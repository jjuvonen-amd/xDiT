"""Compare two reference dumps: per-call transformer outputs and final latents (rel L2)."""
import sys, torch
def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()
A, B = sys.argv[1], sys.argv[2]
ca, cb = torch.load(f"{A}/calls.pt"), torch.load(f"{B}/calls.pt")
for i, (x, y) in enumerate(zip(ca, cb)):
    print(f"call {i}: in_video {rel(x['hidden_states'], y['hidden_states']):.3e} "
          f"out_video {rel(x['out'][0], y['out'][0]):.3e} out_audio {rel(x['out'][1], y['out'][1]):.3e}")
fa, fb = torch.load(f"{A}/final_latents.pt"), torch.load(f"{B}/final_latents.pt")
print(f"final video {rel(fa['video'], fb['video']):.3e} audio {rel(fa['audio'], fb['audio']):.3e}")
