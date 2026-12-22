import json, sys, torch, numpy as np
def rel(a, b): a, b = a.double(), b.double(); return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
res = {}
for tag in ["fewstep", "base"]:
    A, B = f"/ref/{tag}_a", f"/ref/{tag}_b"
    la, lb = torch.load(f"{A}/latents.pt"), torch.load(f"{B}/latents.pt")
    ca, cb = torch.load(f"{A}/calls.pt"), torch.load(f"{B}/calls.pt")
    per = [max(rel(x["out_video"], y["out_video"]), rel(x["out_audio"], y["out_audio"])) for x, y in zip(ca, cb)]
    wa, wb = np.load(f"{A}/waveform.npy"), np.load(f"{B}/waveform.npy")
    res[tag] = {"latent_video_rel": rel(la["video"], lb["video"]), "latent_audio_rel": rel(la["audio"], lb["audio"]),
                "call_out_max_rel": max(per), "first_call_rel": per[0],
                "bitexact_calls": sum(p == 0 for p in per), "num_calls": len(per),
                "waveform_rel": float(np.linalg.norm(wa - wb) / np.linalg.norm(wb))}
print(json.dumps(res, indent=1))
json.dump(res, open("/work/results/noise_floor.json", "w"), indent=1)
