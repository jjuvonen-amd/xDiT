# Compare stereo waveforms by log-mel-ish spectrum and RMS envelope (never by waveform). usage: audio_cmp.py ref.npy a.npy [b.npy ...]
import sys, json, numpy as np, torch
def feats(w):
    w = torch.from_numpy(np.asarray(w, dtype=np.float32))[:, :]
    spec = torch.stft(w, 2048, 512, window=torch.hann_window(2048), return_complex=True).abs().pow(2).mean(0)  # (F, T)
    logspec = torch.log10(spec.mean(1) + 1e-10)  # average spectrum
    env = w.pow(2).mean(0).unfold(0, 1600, 800).mean(1).sqrt()  # 50 ms RMS envelope
    return logspec, env
ref = np.load(sys.argv[1]); rs, re = feats(ref)
out = {}
for p in sys.argv[2:]:
    w = np.load(p); n = min(w.shape[1], ref.shape[1]); s, e = feats(w[:, :n]); m = min(len(e), len(re))
    out[p] = {"spectrum_db_mae": float((s - rs).abs().mean() * 10),
              "envelope_corr": float(np.corrcoef(e[:m], re[:m])[0, 1]), "rms_ratio": float(e.mean() / re.mean())}
print(json.dumps(out, indent=1))
