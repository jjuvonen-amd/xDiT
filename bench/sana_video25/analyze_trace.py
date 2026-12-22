"""Phase x kernel-category breakdown of a chrome trace from profile_request.py / profile_forward.py.

For each phase window (GPU user annotations `phase::*`, else the CPU ranges): wall time on the device, busy time
(union of kernel intervals), idle time, and kernel time by category; plus the top kernels of each phase.
usage: analyze_trace.py trace.json [--top 12]
"""

import argparse
import collections
import json
import re

RULES = [
    ("comm", r"nccl|rccl|AllGather|AllReduce|AllToAll|ReduceScatter|SendRecv|cross_device|all_gather|all_reduce"),
    ("attention", r"attn|fmha|flash|mha|flyc|_fwd_kernel|sdpa"),
    ("gemm", r"Cijk|gemm|hipblaslt|wvSplit|Gemm|_mm_|bmm|mfma"),
    ("conv", r"conv|miopen|igemm|Conv|naive_conv|ck::|winograd"),
    ("triton fused", r"^triton_"),
    ("norm", r"norm|Norm|RowwiseMoments"),
    ("copy/cast/cat", r"copy|Copy|cat|Cat|fill|Fill|tofloat|tobfloat|transpose|permute"),
    ("elementwise", r"elementwise|vectorized|unrolled|reduce_kernel|index"),
]


def category(name):
    return next((c for c, r in RULES if re.search(r, name)), "other")


def union(intervals):
    total, end = 0.0, -1.0
    for s, e in sorted(intervals):
        if s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()
    events = json.load(open(args.trace))["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and "dur" in e]
    phases = [e for e in events if e.get("cat") == "gpu_user_annotation" and e.get("name", "").startswith("phase::")]
    source = "gpu"
    if not phases:
        phases = [e for e in events if e.get("cat") == "user_annotation" and e.get("name", "").startswith("phase::")]
        source = "cpu"
    out = {"phase_source": source, "phases": {}}
    windows = [(e["name"][7:], e["ts"], e["ts"] + e["dur"]) for e in phases]
    if not windows:
        windows = [("all", min(k["ts"] for k in kernels), max(k["ts"] + k["dur"] for k in kernels))]
    total_wall = 0.0
    for name, s, e in windows:
        ks = [k for k in kernels if k["ts"] >= s and k["ts"] < e]
        busy = union([(k["ts"], min(k["ts"] + k["dur"], e)) for k in ks])
        cats, names = collections.Counter(), collections.Counter()
        for k in ks:
            c = category(k["name"])
            cats[c] += k["dur"]
            names[(c, k["name"][:100])] += k["dur"]
        wall = e - s
        total_wall += wall
        out["phases"].setdefault(name, []).append({
            "wall_ms": wall / 1e3, "busy_ms": busy / 1e3, "idle_ms": (wall - busy) / 1e3, "kernels": len(ks),
            "by_category_ms": {c: v / 1e3 for c, v in cats.most_common()},
            "top": [{"cat": c, "kernel": n, "ms": v / 1e3} for (c, n), v in names.most_common(args.top)],
        })
    for name, rows in out["phases"].items():
        for r in rows:
            print(f"== {name}: wall {r['wall_ms']:.1f} ms, busy {r['busy_ms']:.1f}, idle {r['idle_ms']:.1f}, "
                  f"{r['kernels']} kernels")
            tot = sum(r["by_category_ms"].values()) or 1
            print("   " + ", ".join(f"{c} {v:.1f} ({100 * v / tot:.0f}%)" for c, v in r["by_category_ms"].items()))
            for t in r["top"]:
                print(f"     {t['ms']:8.2f} ms  {t['cat']:13s} {t['kernel']}")
    json.dump(out, open(args.trace.replace(".json", "_breakdown.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
