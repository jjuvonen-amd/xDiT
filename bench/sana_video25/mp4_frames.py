# usage: mp4_frames.py in.mp4 out.pt  -> uint8 frames (T, H, W, 3) and audio (2, S) float32 saved alongside
import sys, av, numpy as np, torch
c = av.open(sys.argv[1])
frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
c = av.open(sys.argv[1])
audio = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)
torch.save(torch.from_numpy(np.stack(frames)), sys.argv[2])
np.save(sys.argv[2].replace(".pt", "_audio.npy"), audio)
print(sys.argv[2], len(frames), audio.shape)
