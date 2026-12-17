"""Decode the xdit-run latents with pure diffusers (or after importing xfuser's runner) and compare to the xdit decode."""
import sys
import torch
if sys.argv[1] == "xfuser":
    import xfuser.model_executor.models.runner_models  # noqa: F401  (applies xDiT's global patches)
from diffusers import AutoencoderKLHunyuanVideo, MMAudioVAE, MMAudioVocoder
M = "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers"
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
d = torch.load("/work/e2e_dump/u1_sdpa/decode.pt")
torch.set_grad_enabled(False)
vae = AutoencoderKLHunyuanVideo.from_pretrained(M, subfolder="vae", torch_dtype=torch.bfloat16).cuda()
avae = MMAudioVAE.from_pretrained(M, subfolder="audio_vae", torch_dtype=torch.bfloat16).cuda()
voc = MMAudioVocoder.from_pretrained(M, subfolder="vocoder", torch_dtype=torch.bfloat16).cuda()
for it in range(3):
    v = vae.decode(d["video_latents"].cuda(), return_dict=False)[0].cpu()
    mel = avae.decode(d["audio_latents"].cuda(), return_dict=False)[0]
    wave = voc(mel.to(voc.dtype), return_dict=False)[0].cpu()
    wave2 = voc(d["mel"].cuda(), return_dict=False)[0].cpu()
    if it == 0:
        v0, w0 = v, wave2
    print(sys.argv[1], it, "video", rel(v, d["video_decoded"]), "mel", rel(mel.cpu(), d["mel"]), "wave", rel(wave, d["wave"]),
          "voc(recorded mel)", rel(wave2, d["wave"]), "vs iter0 video", rel(v, v0), "wave", rel(wave2, w0))
