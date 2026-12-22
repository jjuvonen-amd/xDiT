"""Is the corrupted last frame upstream behaviour or a ROCm VAE problem? Decode the reference latents in bf16 and
fp32 on GPU, report a per-frame high-frequency score (mean |Laplacian|) for each, and save tiles of the last frames."""
import json, sys, torch, torch.nn.functional as F
from diffusers import AutoencoderKLLTX2Video
from huggingface_hub import snapshot_download
from PIL import Image
root = snapshot_download("Efficient-Large-Model/LTX-2.3-Diffusers", allow_patterns=["vae/*"])
cfg = AutoencoderKLLTX2Video.load_config(root, subfolder="vae")
ov = {"upsample_type": tuple(reversed(cfg["decoder_upsample_type"]))} if "upsample_type" not in cfg and "decoder_upsample_type" in cfg else {}
lat0 = torch.load(sys.argv[1])["video"].cuda()
res, rows = {}, []
for dt in (torch.bfloat16, torch.float32):
    vae = AutoencoderKLLTX2Video.from_pretrained(root, subfolder="vae", torch_dtype=dt, **ov).eval().cuda()
    mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(lat0.device, dt); std = vae.latents_std.view(1, -1, 1, 1, 1).to(lat0.device, dt)
    lat = (lat0.to(dt) * std / vae.config.scaling_factor + mean).to(dt)
    with torch.no_grad():
        fr = vae.decode(lat, temb=None, return_dict=False)[0][0].float()  # C,T,H,W in [-1,1]
    g = fr.mean(0, keepdim=True).transpose(0, 1)  # T,1,H,W
    lap = F.conv2d(g, torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], device=g.device, dtype=g.dtype), padding=1)
    res[str(dt)] = {"num_frames": fr.shape[1], "hf_score": [round(x, 4) for x in lap.abs().mean((1, 2, 3)).tolist()]}
    u8 = fr.add(1).div(2).clamp(0, 1).mul(255).byte().permute(1, 2, 3, 0).cpu()
    rows.append(torch.cat([u8[i] for i in range(fr.shape[1] - 6, fr.shape[1])], dim=1))
    del vae
print(json.dumps(res))
img = torch.cat(rows, 0).numpy()
Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(sys.argv[2])
