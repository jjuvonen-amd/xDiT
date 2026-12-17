"""Phase 3 reference: run the unmodified diffusers Kandinsky6TI2VAPipeline and dump every transformer call.

Usage: python ref_run.py --out /work/ref/run1 [--height 320 --width 576 --num_frames 25 --steps 10 --seed 42] [--decode]
"""

import argparse
import os
import time

import numpy as np
import PIL.Image
import torch

PROMPT = (
    "cinematic shot: a giant stone samurai on a stormy cliff above a neon city opens glowing golden eyes and "
    "raises a katana. Blue lightning strikes the blade, creating a massive shockwave through the clouds. The "
    "camera rapidly pulls back from a low angle. Photorealistic, epic scale, dark blue and gold lighting, rain, "
    "sparks, volumetric lightning, blockbuster quality. Audio: heavy rain, deep thunder, metallic sword hum, "
    "rising brass and choir, electrical crackle, perfectly synchronized lightning impact, sub-bass shockwave. "
    "No dialogue, text, or logos."
)
MODEL = "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--width", type=int, default=576)
    p.add_argument("--num_frames", type=int, default=25)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--decode", action="store_true")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--negative_prompt", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from diffusers import Kandinsky6TI2VAPipeline
    
    pipe = Kandinsky6TI2VAPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
    tr = pipe.transformer
    calls = []
    orig_forward = tr.forward

    def rec_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        cpu = lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x  # noqa: E731
        rec = {k: (tuple(cpu(t) for t in v) if isinstance(v, tuple) else cpu(v)) for k, v in kwargs.items()}
        rec["out"] = tuple(cpu(o) for o in (out if isinstance(out, tuple) else (out.sample, out.audio_sample)))
        calls.append(rec)
        return out

    tr.forward = rec_forward

    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    torch.cuda.synchronize()
    t0 = time.time()
    video_lat, audio_lat = pipe(
        prompt=PROMPT,
        height=a.height,
        width=a.width,
        num_frames=a.num_frames,
        num_inference_steps=a.steps,
        guidance_scale=a.guidance,
        negative_prompt=a.negative_prompt,
        generator=gen,
        output_type="latent",
        return_dict=False,
    )
    torch.cuda.synchronize()
    print(f"pipe time {time.time() - t0:.2f}s, {len(calls)} transformer calls", flush=True)
    torch.save(calls, f"{a.out}/calls.pt")
    torch.save({"video": video_lat.cpu(), "audio": audio_lat.cpu()}, f"{a.out}/final_latents.pt")
    print("video latents", tuple(video_lat.shape), "audio latents", tuple(audio_lat.shape))
    for k, v in calls[0].items():
        if isinstance(v, torch.Tensor):
            print(" ", k, tuple(v.shape), v.dtype)
        elif isinstance(v, tuple):
            print(" ", k, [tuple(t.shape) if isinstance(t, torch.Tensor) else t for t in v])
        else:
            print(" ", k, v)

    if a.decode:
        torch.set_grad_enabled(False)
        vae = pipe.vae
        video = vae.decode(video_lat.to(vae.dtype) / vae.config.scaling_factor, return_dict=False)[0]
        video = pipe.video_processor.postprocess_video(video, output_type="pil")
        al = audio_lat.to(pipe.audio_vae.dtype) / pipe.audio_vae.config.scaling_factor
        mel = pipe.audio_vae.decode(al, return_dict=False)[0]
        audio = pipe.vocoder(mel.to(pipe.vocoder.dtype), return_dict=False)[0][:, 0].float()
        from xfuser.core.utils.video_utils import encode_video as xenc

        frames = np.stack([np.asarray(f) for f in video[0]])
        idx = np.linspace(0, len(frames) - 1, 4).astype(int)
        PIL.Image.fromarray(np.concatenate([frames[i] for i in idx], axis=1)).save(f"{a.out}/tiles.png")
        torch.save(audio.cpu(), f"{a.out}/audio.pt")
        xenc(frames, fps=24, output_path=f"{a.out}/ref.mp4", audio=audio[0][None].repeat(2, 1).cpu(),
             audio_sample_rate=pipe.audio_sample_rate)
        print("saved", f"{a.out}/ref.mp4")


if __name__ == "__main__":
    main()
