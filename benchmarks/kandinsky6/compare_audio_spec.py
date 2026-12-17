"""Audio of two mp4s: STFT-magnitude rel L2 (phase-insensitive) and RMS-envelope correlation."""
import sys, av, numpy as np
def audio(p):
    c = av.open(p); return np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=-1).mean(0)
def stft(x, n=1024, h=256):
    w = np.hanning(n); fr = [x[i:i+n]*w for i in range(0, len(x)-n, h)]
    return np.abs(np.fft.rfft(np.stack(fr), axis=-1))
a, b = audio(sys.argv[1]), audio(sys.argv[2]); n = min(len(a), len(b)); a, b = a[:n], b[:n]
A, B = stft(a), stft(b)
la, lb = np.log1p(A), np.log1p(B)
env_a, env_b = np.sqrt((A**2).mean(1)), np.sqrt((B**2).mean(1))
print(f"STFT mag rel L2 {np.linalg.norm(A-B)/np.linalg.norm(B):.3f}  log-mag rel L2 {np.linalg.norm(la-lb)/np.linalg.norm(lb):.3f}  "
      f"envelope corr {np.corrcoef(env_a, env_b)[0,1]:.3f}")
