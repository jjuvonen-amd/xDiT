"""Reference run of unmodified upstream SANA-Video 2.5 (NVlabs/Sana) with per-call dumps.

Mirrors inference_video_scripts/inference_sana_video25.py with --prompt_mode fast (no pyrallis config: the
config values are inlined). Every SanaVideo25Model.forward call is dumped (inputs, outputs, which text branch),
plus text features, initial noise, final latents, decoded waveform and frames.

Run (inside the container, via brr):
  PYTHONPATH=/work/stubs:/app/Sana DISABLE_XFORMERS=1 SANA_STUB_MODULES=$(cat /work/stubs/STUB_MODULES) \
  python /work/ref_run.py --fewstep --steps 4 --out /ref/fewstep_a
"""

import argparse
import gc
import json
import os
import time

import numpy as np
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from diffusion.data.datasets.video.sana_av_data import save_av_clip
from diffusion.model.audio_vae import StereoAudioVAE
from diffusion.model.nets.sana_video25 import SanaVideo25, SanaVideo25Model, enable_fewstep
from diffusion.model.qwen.qwen3_vl_text import Qwen3VLTextEncoder
from diffusion.scheduler.sana_video25_sampler import (
    AVSamplerConfig,
    FewStepSamplerConfig,
    initial_noise,
    sample_av,
    sample_av_fewstep,
)
from diffusion.utils.av_prompt import format_av_prompt

REPO = "Efficient-Large-Model/SANA-Video_2.5"
DEFAULT_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames an old fisherman "
    "with a grey beard and a yellow raincoat standing on a wooden pier at dawn, coiling a wet rope while waves "
    "break against the posts. He looks up at the sky, and the old fisherman with a low, gravelly voice (S1) says: "
    "<d>[English] The tide is turning.</d> The camera slowly pushes in.\n\n"
    "overall_soundscape: Waves break against the pier while gulls call in the distance and the rope creaks.\n\n"
    "non_diegetic_music: N/A"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fewstep", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=672)
    p.add_argument("--duration", type=int, default=2)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--out", required=True)
    p.add_argument("--no_dump", action="store_true")
    p.add_argument("--no_decode", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    root = snapshot_download(REPO, allow_patterns=["checkpoints/*", "text_encoder/*", "config.json"])

    prompt = format_av_prompt(args.prompt)
    enc = Qwen3VLTextEncoder(os.path.join(root, "text_encoder"), max_length=1024, device=device)
    null_text, null_mask = enc("")
    text, text_mask = enc(prompt)
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    torch.save(
        {"prompt": prompt, "text": text.cpu(), "text_mask": text_mask.cpu(), "null_text": null_text.cpu(),
         "null_mask": null_mask.cpu()},
        os.path.join(args.out, "text.pt"),
    )

    with init_empty_weights():
        model = SanaVideo25()
    ckpt = "SANA_Video_2.5_fewstep.safetensors" if args.fewstep else "SANA_Video_2.5.safetensors"
    state = load_file(os.path.join(root, "checkpoints", ckpt))
    if args.fewstep:
        enable_fewstep(model)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.to(device, torch.bfloat16).eval()

    calls = []
    original_forward = SanaVideo25Model.forward

    def dumping_forward(self, video, audio, video_sigma, audio_sigma, text_, text_mask_, fps, **kw):
        out = original_forward(self, video, audio, video_sigma, audio_sigma, text_, text_mask_, fps, **kw)
        if not args.no_dump:
            branch = "cond" if text_.data_ptr() == text_dev.data_ptr() else "uncond"
            calls.append({
                "branch": branch,
                "video": video.detach().cpu(), "audio": audio.detach().cpu(),
                "video_sigma": video_sigma.detach().cpu(), "audio_sigma": audio_sigma.detach().cpu(),
                "fps": fps.detach().cpu(),
                **{k: v.detach().cpu() for k, v in kw.items() if v is not None},
                "out_video": out[0].detach().cpu(), "out_audio": out[1].detach().cpu(),
            })
        return out

    SanaVideo25Model.forward = dumping_forward

    latent_shape = (1, 128, args.duration * args.fps // 8 + 1, args.height // 32, args.width // 32)
    audio_shape = (1, args.duration * 40, 64)
    video, audio = initial_noise(latent_shape, audio_shape, args.seed, device)
    torch.save({"video": video.cpu(), "audio": audio.cpu()}, os.path.join(args.out, "noise.pt"))
    text_dev, mask_dev = text.to(device), text_mask.to(device)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.fewstep:
            cfg = FewStepSamplerConfig(steps=args.steps or 8)
            video, audio = sample_av_fewstep(model, video, audio, text_dev, mask_dev, args.fps, cfg, args.seed)
        else:
            cfg = AVSamplerConfig(steps=args.steps or AVSamplerConfig.steps)
            video, audio = sample_av(
                model, video, audio, text_dev, mask_dev, null_text.to(device), null_mask.to(device), args.fps, cfg,
                args.seed,
            )
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    torch.save({"video": video.cpu(), "audio": audio.cpu()}, os.path.join(args.out, "latents.pt"))
    if calls:
        torch.save(calls, os.path.join(args.out, "calls.pt"))
    SanaVideo25Model.forward = original_forward
    del model
    gc.collect()
    torch.cuda.empty_cache()

    meta = {"args": vars(args), "sampler_cfg": repr(cfg), "denoise_seconds": elapsed, "num_calls": len(calls),
            "branches": [c["branch"] for c in calls]}
    if not args.no_decode:
        from diffusers import AutoencoderKLLTX2Video

        sr = StereoAudioVAE.sample_rate
        audio_vae = StereoAudioVAE.from_pretrained("MiniMaxAI/MiniMax-H3", device=device)
        waveform = audio_vae.decode(audio.to(device), args.duration * sr)[0].cpu()
        del audio_vae
        vae_root = snapshot_download("Efficient-Large-Model/LTX-2.3-Diffusers", allow_patterns=["vae/*"])
        vcfg = AutoencoderKLLTX2Video.load_config(vae_root, subfolder="vae")
        overrides = {}
        if "upsample_type" not in vcfg and "decoder_upsample_type" in vcfg:
            overrides = {"upsample_type": tuple(reversed(vcfg["decoder_upsample_type"]))}
        vae = AutoencoderKLLTX2Video.from_pretrained(vae_root, subfolder="vae", torch_dtype=torch.bfloat16,
                                                     **overrides).eval().to(device)
        lat = video.to(device, torch.bfloat16)
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(lat.device, lat.dtype)
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(lat.device, lat.dtype)
        lat = (lat * std / vae.config.scaling_factor + mean).to(vae.dtype)
        with torch.no_grad():
            frames = vae.decode(lat, temb=None, return_dict=False)[0][0]
        frames = frames[:, :-1].float().add(1).div(2).clamp(0, 1).mul(255).byte().permute(1, 2, 3, 0).cpu()
        np.save(os.path.join(args.out, "waveform.npy"), waveform.numpy())
        torch.save(frames, os.path.join(args.out, "frames.pt"))
        try:
            save_av_clip(os.path.join(args.out, "ref.mp4"), frames.numpy(), waveform.numpy(), args.fps, sr)
        except Exception as error:  # the image's PyAV has no libx264
            from xfuser.core.utils.video_utils import encode_video_with_audio

            print(f"save_av_clip failed ({error}); writing with xfuser encode_video_with_audio")
            encode_video_with_audio(frames, audio=waveform.clamp(-1, 1), audio_sample_rate=sr, fps=args.fps,
                                    output_path=os.path.join(args.out, "ref.mp4"))
        meta["vae_overrides"] = {k: list(v) for k, v in overrides.items()}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("REF_DONE", json.dumps({k: meta[k] for k in ("denoise_seconds", "num_calls")}))


if __name__ == "__main__":
    main()
