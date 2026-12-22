"""Phase 5.3-5.4 through the real runner (loading, runtime state, SP groups), launched with torchrun.

mode calls : every dumped upstream call through the (sharded) transformer, scored against the fp32 reference.
mode latent: the full pipeline to latents, compared with upstream's final latents (and, if given, a second run).

usage: torchrun --nproc_per_node=N sp_check.py --mode calls --tag fewstep -- <xdit runner args>
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    own, runner_argv = argv[:cut], argv[cut + 1 :]
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["calls", "latent"], required=True)
    p.add_argument("--tag", choices=["fewstep", "base"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--prompt_file", default="/ref/fewstep_a/text.pt")
    args = p.parse_args(own)

    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
    from xfuser.runner import xFuserModelRunner

    parser = FlexibleArgumentParser()
    xargs = vars(xFuserArgs.add_runner_args(parser).parse_args(runner_argv))
    # The reference prompt (multi-line, three sections) as upstream formatted it.
    xargs["prompt"] = torch.load(args.prompt_file)["prompt"]
    runner = xFuserModelRunner(xargs)
    input_args = runner.preprocess_args(xargs)
    runner.initialize(input_args)
    pipe = runner.model.pipe
    rank = dist.get_rank()
    d = f"/ref/{args.tag}_a"
    res = {"name": args.name, "tag": args.tag, "world_size": dist.get_world_size(),
           "ulysses": xargs.get("ulysses_degree"), "ring": xargs.get("ring_degree"),
           "cfg_parallel": bool(xargs.get("use_cfg_parallel")), "backend": xargs.get("attention_backend")}

    if args.mode == "calls":
        text = torch.load(f"{d}/text.pt")
        calls = torch.load(f"{d}/calls.pt")
        fp32 = torch.load(f"{d}/fp32_calls.pt")
        yard = json.load(open(f"/work/results/{args.tag}_bf16_vs_fp32.json"))
        dev = pipe._execution_device
        ve, ae = [], []
        for c, f in zip(calls, fp32):
            t, m = (text["text"], text["text_mask"]) if c["branch"] == "cond" else (text["null_text"], text["null_mask"])
            kw = {k: c[k].to(dev) for k in ("target_video_sigma", "target_audio_sigma") if k in c}
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                v, a = pipe.transformer(c["video"].to(dev), c["audio"].to(dev), c["video_sigma"].to(dev),
                                        c["audio_sigma"].to(dev), t.to(dev), m.to(dev), c["fps"].to(dev), **kw)
            ve.append(rel(v.cpu(), f["out_video"]))
            ae.append(rel(a.cpu(), f["out_audio"]))
        worse = [i for i in range(len(calls)) if ve[i] > 1.05 * yard["per_call_video"][i] + 1e-4
                 or ae[i] > 1.05 * yard["per_call_audio"][i] + 1e-4]
        res.update({
            "video_vs_fp32": {"max": max(ve), "mean": sum(ve) / len(ve)},
            "audio_vs_fp32": {"max": max(ae), "mean": sum(ae) / len(ae)},
            "upstream_bf16_vs_fp32": {"video": yard["video_rel_l2"], "audio": yard["audio_rel_l2"]},
            "calls_worse_than_upstream": worse, "pass": not worse, "per_call_video": ve, "per_call_audio": ae,
        })
    else:
        ref = torch.load(f"{d}/latents.pt")
        video, audio = pipe(
            prompt=input_args["prompt"], negative_prompt=input_args.get("negative_prompt") or "",
            height=input_args["height"], width=input_args["width"], duration=input_args["num_frames"] // 24,
            num_inference_steps=input_args["num_inference_steps"], seed=input_args["seed"],
            cfg_split=_cfg_split(), output_type="latent", **runner.model._pipe_kwargs(input_args),
        )
        res.update({"latent_video_vs_upstream": rel(video.cpu(), ref["video"]),
                    "latent_audio_vs_upstream": rel(audio.cpu(), ref["audio"])})
        if rank == 0:
            torch.save({"video": video.cpu(), "audio": audio.cpu()}, f"/work/results/latents_{args.name}.pt")
    if rank == 0:
        os.makedirs("/work/results/sp", exist_ok=True)
        json.dump(res, open(f"/work/results/sp/{args.mode}_{args.name}.json", "w"), indent=1)
        print("SP_CHECK", json.dumps({k: v for k, v in res.items() if not k.startswith("per_call")}), flush=True)
    dist.barrier()


def _cfg_split():
    from xfuser.core.distributed import get_classifier_free_guidance_world_size
    from xfuser.model_executor.models.customized.sana_video25 import cfg_parallel_split

    return cfg_parallel_split if get_classifier_free_guidance_world_size() > 1 else None


if __name__ == "__main__":
    main()
