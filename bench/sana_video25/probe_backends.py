"""Phase 6.1: correctness and speed of every registered attention backend at SANA-Video 2.5's real shapes.

Shapes at 1344x768 (42 x 24 latent grid); 5 s = 16 latent frames (16128 tokens), 15 s = 46 (46368 tokens).
Each case is scored against fp32 SDPA (rel L2) and timed (median of 20 after 5 warmups).
usage: probe_backends.py [--out /work/results/backends.json]
"""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

CASES = {
    # name: (heads, q_len, k_len, head_dim)
    "anchor_5s": (16, 16128, 16128, 256),
    "anchor_15s": (16, 46368, 46368, 256),
    "anchor_5s_u8": (2, 16128, 16128, 256),  # per-rank heads under Ulysses 8
    "text_cross_long": (32, 16128, 400, 128),
    "text_cross_empty": (32, 16128, 5, 128),
    "audio_self_5s": (22, 200, 200, 64),
    "audio_text_long": (22, 200, 400, 64),
    "audio_text_empty": (22, 200, 5, 64),
    "av_to_audio_5s": (22, 200, 16128, 64),
    "av_to_video_5s": (22, 16128, 200, 64),
    "av_to_audio_15s": (22, 600, 46368, 64),
}


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/work/results/backends.json")
    p.add_argument("--backends", nargs="*", default=None)
    args = p.parse_args()

    from xfuser.config.args import xFuserArgs
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.core.distributed import (
        get_runtime_state,
        init_distributed_environment,
        initialize_model_parallel,
        initialize_runtime_state,
    )
    from xfuser.model_executor.layers.usp import attention

    init_distributed_environment(rank=0, world_size=1, local_rank=0, distributed_init_method="tcp://127.0.0.1:29541")
    initialize_model_parallel()
    engine_config, _ = xFuserArgs(attention_backend="SDPA").create_config()
    initialize_runtime_state(engine_config=engine_config)

    names = args.backends or [b.name for b in AttentionBackendType]
    gen = torch.Generator(device="cuda").manual_seed(0)
    results = {"arch": torch.cuda.get_device_properties(0).gcnArchName, "cases": {}}
    for case, (h, sq, sk, d) in CASES.items():
        q = torch.randn(1, h, sq, d, device="cuda", generator=gen, dtype=torch.bfloat16)
        k = torch.randn(1, h, sk, d, device="cuda", generator=gen, dtype=torch.bfloat16)
        v = torch.randn(1, h, sk, d, device="cuda", generator=gen, dtype=torch.bfloat16)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()) if sq * sk < 6e8 else None
        if ref is None:  # 46k x 46k in fp32 does not fit comfortably; chunk the queries
            ref = torch.cat([F.scaled_dot_product_attention(qc.float(), k.float(), v.float())
                             for qc in q.split(4096, dim=2)], dim=2)
        row = {}
        for name in names:
            try:
                backend = AttentionBackendType[name]
                get_runtime_state().set_attention_backend(name)
                out = attention(q, k, v, backend=backend)
                err = rel(out.float(), ref)
                for _ in range(5):
                    attention(q, k, v, backend=backend)
                times = []
                for _ in range(20):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    attention(q, k, v, backend=backend)
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e))
                row[name] = {"rel_l2": err, "ms": statistics.median(times), "ok": err < 2e-2}
            except Exception as error:  # noqa: BLE001 - record every failure mode
                row[name] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        results["cases"][case] = row
        print(case, json.dumps({n: (round(r["ms"], 3), round(r["rel_l2"], 5)) if "ms" in r else r["error"][:60]
                                for n, r in row.items()}), flush=True)
        del ref
        torch.cuda.empty_cache()
    json.dump(results, open(args.out, "w"), indent=1)
    print("PROBE_DONE")


if __name__ == "__main__":
    main()
