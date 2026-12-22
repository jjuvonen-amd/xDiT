"""Attention Residual aggregation: upstream's einsum vs a weighted sum with cached keys/logits (bf16 autocast).

Upstream, per sublayer: stack all n sources, RMS-normalize them all, logits = einsum(q, keys) (a batch-1 bmm),
softmax over n, out = einsum(weights, values) (a bmm with batch = tokens, (1 x n) @ (n x D)).
Candidate: per-source keys and logits computed once when the source is added (n is fixed per sublayer otherwise),
softmax over n, out accumulated as sum_i w_i * v_i in fp32 and rounded to bf16 once.
Times one aggregation at n sources (the partial block included) for N tokens, eager and compiled; bitwise and
relative comparison against upstream's output.
"""

import json
import statistics

import torch
import torch.nn.functional as F


def depth_rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def upstream(q, sources):
    values = torch.stack(sources, dim=0)
    keys = depth_rms(values)
    logits = torch.einsum("d,nbtd->nbt", q, keys)
    return torch.einsum("nbt,nbtd->btd", F.softmax(logits, dim=0), values)


def candidate(q, sources, cached_logits):
    # cached_logits: logits of sources[:-1] (computed when each was added); only the newest is computed here.
    last = sources[-1]
    new = torch.einsum("d,btd->bt", q, depth_rms(last))
    weights = F.softmax(torch.stack(cached_logits + [new], dim=0), dim=0).to(last.dtype)
    acc = weights[0, ..., None].float() * sources[0].float()
    for i in range(1, len(sources)):
        acc = acc + weights[i, ..., None].float() * sources[i].float()
    return acc.to(last.dtype)


def bench(fn, iters=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    res = {}
    g = torch.Generator("cuda").manual_seed(0)
    q = torch.randn(4096, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    up_c = torch.compile(upstream)
    cand_c = torch.compile(candidate)
    for tokens in (16128, 2016):
        for n in (2, 4, 7):
            sources = [torch.randn(1, tokens, 4096, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(n)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cached = [torch.einsum("d,btd->bt", q, depth_rms(s)) for s in sources[:-1]]
                ref = upstream(q, sources)
                out = candidate(q, sources, cached)
                truth = upstream(q.double(), [s.double() for s in sources]) if tokens == 2016 else None
                row = {
                    "upstream_eager_ms": bench(lambda: upstream(q, sources)),
                    "candidate_eager_ms": bench(lambda: candidate(q, sources, cached)),
                    "upstream_compiled_ms": bench(lambda: up_c(q, sources)),
                    "candidate_compiled_ms": bench(lambda: cand_c(q, sources, cached)),
                    "bitexact_vs_upstream": bool(torch.equal(out, ref)),
                    "rel_vs_upstream": ((out.float() - ref.float()).norm() / ref.float().norm()).item(),
                }
            if truth is not None:
                row["upstream_rel_vs_fp64"] = ((ref.double() - truth).norm() / truth.norm()).item()
                row["candidate_rel_vs_fp64"] = ((out.double() - truth).norm() / truth.norm()).item()
            res[f"N{tokens}_n{n}"] = row
            print(f"N{tokens}_n{n}", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                  flush=True)
    json.dump(res, open("/work/results/profile/attnres_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
