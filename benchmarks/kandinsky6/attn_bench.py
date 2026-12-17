"""Benchmark every registered attention backend at Kandinsky 6's real shapes (480x864x121, per rank at Ulysses N).

Correctness: rel L2 vs fp32 math SDPA on the same inputs. Speed: CUDA-event median over iterations.
  torchrun --nproc_per_node 1 attn_bench.py --ulysses 8 --json_out /work/bench/attn_u8.json
"""

import argparse
import json
import sys

import torch

sys.path.insert(0, "/work/scripts")
from k6_parity import init  # noqa: E402

VIDEO, AUDIO, TEXT, TEXT_VALID = 50220, 218, 1024, 160


def shapes(u):
    # (name, q_heads, q_len, kv_len, masked)
    return [
        ("video_self (ulysses)", 32 // u, VIDEO, VIDEO, False),
        ("video<-text (mask)", 32, -(-VIDEO // u), TEXT, True),
        ("video<-audio", 32, -(-VIDEO // u), AUDIO, False),
        ("audio<-video (gathered)", 16, AUDIO, VIDEO, False),
        ("audio_self", 16, AUDIO, AUDIO, False),
        ("audio<-text (mask)", 16, AUDIO, TEXT, True),
        ("text_self (mask)", 32, TEXT, TEXT, True),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ulysses", type=int, default=8)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--backends", default="")
    p.add_argument("--json_out")
    a = p.parse_args()
    init(1, 1, None)
    from xfuser.core.attention.spec import AttentionBackendType
    from xfuser.model_executor.layers.attention_mask import make_attn_mask_with_meta
    from xfuser.model_executor.layers.usp import attention, masked_attention_backend

    names = a.backends.split(",") if a.backends else [b.name for b in AttentionBackendType]
    results = []
    g = torch.Generator(device="cuda").manual_seed(0)
    for sname, h, lq, lk, masked in shapes(a.ulysses):
        q = torch.randn(1, h, lq, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, h, lk, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn(1, h, lk, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        kw = None
        ref_mask = None
        if masked:
            m = torch.zeros(1, lk, dtype=torch.bool, device="cuda")
            m[:, :TEXT_VALID] = True
            meta = make_attn_mask_with_meta(m)
            kw = {"attn_mask": meta.attn_mask, "indices_k": meta.indices_k, "cu_seqlens_k": meta.cu_seqlens_k,
                  "max_seqlen_k": meta.max_seqlen_k}
            ref_mask = meta.attn_mask
        # fp32 reference in query chunks (memory).
        ref = torch.cat([
            torch.nn.functional.scaled_dot_product_attention(qc.float(), k.float(), v.float(), attn_mask=ref_mask)
            for qc in q.split(4096, dim=2)
        ], dim=2)
        for name in names:
            backend = AttentionBackendType[name]
            row = {"shape": sname, "backend": name, "q": list(q.shape), "kv": list(k.shape)}
            try:
                chosen = masked_attention_backend(q, k, v, kw, backend=backend)
                row["resolved"] = getattr(chosen, "name", str(chosen))
                fn = lambda: attention(q, k, v, attention_kwargs=kw, backend=chosen)  # noqa: E731
                out = fn()
                row["rel_l2"] = ((out.float() - ref).norm() / ref.norm()).item()
                for _ in range(2):
                    fn()
                times = []
                for _ in range(a.iters):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    fn()
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e))
                row["ms"] = sorted(times)[len(times) // 2]
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            results.append(row)
            msg = f"{sname:26s} {name:18s} " + (
                f"{row['ms']:9.3f} ms rel {row['rel_l2']:.2e} ({row['resolved']})" if "ms" in row else row["error"][:110]
            )
            print(msg, flush=True)
        del q, k, v, ref
        torch.cuda.empty_cache()
    if a.json_out:
        json.dump(results, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
