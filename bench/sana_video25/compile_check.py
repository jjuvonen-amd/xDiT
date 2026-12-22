"""Phase 6.2: torch.compile through the real runner (torchrun). Run with TORCH_LOGS=recompiles,graph_breaks and a
fresh TORCHINDUCTOR_CACHE_DIR.

1. After the runner's compile warmup, run the pipeline (to latents) on prompts of different lengths and count the
   dynamo graphs/recompiles each one adds. After the first prompt, new prompts must compile nothing.
2. Score the compiled transformer on every dumped upstream call against the fp32 reference.

usage: torchrun ... compile_check.py --tag fewstep|base --name X -- <xdit runner args incl. --use_torch_compile>
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

PROMPTS = {
    "short_plain": "A cat sleeps on a windowsill in the sun.",
    "fisherman": None,  # the reference prompt
    "long_dialogue": (
        "integrated_multimodal_description: [Shot 1] Live-action, photorealistic, a medium shot frames a busy "
        "restaurant kitchen with steel counters and copper pans, where a head chef in his fifties with a white chef's "
        "jacket and a neat grey beard tastes a sauce from a wooden spoon, and the head chef with a deep, gravelly "
        "voice (S1) says: <d>[English] Almost there. It needs a pinch more salt.</d> The camera holds a static shot. "
        "Flames flicker on the stove behind him and steam rises from a large pot. Do not display spoken dialogue as "
        "subtitles or captions anywhere in the video.\n\noverall_soundscape: Pans sizzling softly on a hot stove, "
        "plates and utensils clinking, a gas burner hissing and the low murmur of a busy kitchen.\n\n"
        "non_diegetic_music: N/A"
    ),
}


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@torch.inference_mode()  # as the runner's run(): compiled graphs then see the warmup's kind of tensors
def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--tag", choices=["fewstep", "base"], required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args(argv[:cut])

    import torch._dynamo.utils as dynamo_utils

    from xfuser.config.args import FlexibleArgumentParser, xFuserArgs
    from xfuser.runner import xFuserModelRunner

    xargs = vars(xFuserArgs.add_runner_args(FlexibleArgumentParser()).parse_args(argv[cut + 1 :]))
    ref_prompt = torch.load(f"/ref/{args.tag}_a/text.pt")["prompt"]
    PROMPTS["fisherman"] = ref_prompt
    xargs["prompt"] = ref_prompt
    runner = xFuserModelRunner(xargs)
    input_args = runner.preprocess_args(xargs)
    t0 = time.perf_counter()
    runner.initialize(input_args)  # compiles and warms up
    init_s = time.perf_counter() - t0
    model, pipe = runner.model, runner.model.pipe

    def graphs():
        stats = dynamo_utils.counters["stats"]
        return {"unique_graphs": stats.get("unique_graphs", 0), "calls_captured": stats.get("calls_captured", 0),
                "recompiles": sum(dynamo_utils.counters["recompiles"].values())
                if "recompiles" in dynamo_utils.counters else None}

    per_prompt = []
    for name, prompt in PROMPTS.items():
        before = graphs()
        torch.cuda.synchronize()
        t = time.perf_counter()
        pipe(prompt=prompt, negative_prompt="", height=input_args["height"], width=input_args["width"],
             duration=input_args["num_frames"] // 24, num_inference_steps=input_args["num_inference_steps"],
             seed=input_args["seed"], output_type="latent", **model._pipe_kwargs(input_args))
        torch.cuda.synchronize()
        after = graphs()
        per_prompt.append({"prompt": name, "tokens": pipe.text_encoder.num_tokens(prompt), "seconds":
                           time.perf_counter() - t, "new_graphs": after["unique_graphs"] - before["unique_graphs"],
                           "graphs_after": after})

    d = f"/ref/{args.tag}_a"
    text = torch.load(f"{d}/text.pt")
    calls = torch.load(f"{d}/calls.pt")
    fp32 = torch.load(f"{d}/fp32_calls.pt")
    yard = json.load(open(f"/work/results/{args.tag}_bf16_vs_fp32.json"))
    dev = pipe._execution_device
    ve, ae = [], []
    for c, f in zip(calls, fp32):
        tt, m = (text["text"], text["text_mask"]) if c["branch"] == "cond" else (text["null_text"], text["null_mask"])
        kw = {k: c[k].to(dev) for k in ("target_video_sigma", "target_audio_sigma") if k in c}
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            v, a = pipe.transformer(c["video"].to(dev), c["audio"].to(dev), c["video_sigma"].to(dev),
                                    c["audio_sigma"].to(dev), tt.to(dev), m.to(dev), c["fps"].to(dev), **kw)
        ve.append(rel(v.cpu(), f["out_video"]))
        ae.append(rel(a.cpu(), f["out_audio"]))
    res = {
        "name": args.name, "tag": args.tag, "world_size": dist.get_world_size(), "init_seconds": init_s,
        "per_prompt": per_prompt,
        "new_graphs_after_first_prompt": sum(p_["new_graphs"] for p_ in per_prompt[1:]),
        "after_calls": graphs(),
        "compiled_vs_fp32": {"video": {"max": max(ve), "mean": sum(ve) / len(ve)},
                             "audio": {"max": max(ae), "mean": sum(ae) / len(ae)}},
        "upstream_bf16_vs_fp32": {"video": yard["video_rel_l2"], "audio": yard["audio_rel_l2"]},
        "per_call_video": ve, "per_call_audio": ae,
    }
    if dist.get_rank() == 0:
        os.makedirs("/work/results/compile", exist_ok=True)
        json.dump(res, open(f"/work/results/compile/{args.name}.json", "w"), indent=1)
        print("COMPILE_CHECK", json.dumps({k: v for k, v in res.items() if not k.startswith("per_call")}), flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
