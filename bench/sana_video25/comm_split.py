# Split NCCL generic kernels in the denoise window by the CPU op that launched them (via correlation ids).
import json, re, sys, collections
ev = json.load(open(sys.argv[1]))["traceEvents"]
ph = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == "phase::denoise"]
s, e = min(p["ts"] for p in ph), max(p["ts"] + p["dur"] for p in ph)
runtime = {x["args"]["correlation"]: x for x in ev if x.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in x.get("args", {})}
cpu_ops = sorted([x for x in ev if x.get("cat") == "cpu_op" and "dur" in x], key=lambda x: x["ts"])
def launcher(k):
    r = runtime.get(k["args"].get("correlation"))
    if r is None: return "?"
    # innermost cpu op enclosing the launch
    best = None
    for op in cpu_ops:
        if op["ts"] <= r["ts"] <= op["ts"] + op["dur"] and op.get("tid") == r.get("tid"):
            if best is None or op["dur"] < best["dur"]: best = op
        if op["ts"] > r["ts"]: break
    if best is None: return "?"
    a = best.get("args", {})
    return f'{a.get("Collective name", best["name"])} in={a.get("In msg nelems")} out={a.get("Out msg nelems")} {a.get("dtype")}'

agg = collections.defaultdict(lambda: [0, 0.0])
for k in ev:
    if k.get("cat") == "kernel" and s <= k["ts"] < e and re.search(r"nccl|dda", k["name"]):
        a = agg[(re.sub(r"\(.*", "", k["name"])[:40], launcher(k))]; a[0] += 1; a[1] += k["dur"]
for (kn, op), (n, d) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{d/1e3:8.1f} ms {n:5d}x {d/n:7.1f} us  {kn:40s} <- {op}")
