# Kernel-only breakdown of a chrome trace: usage trace_kernels.py trace.json
import json, re, sys, collections
t = json.load(open(sys.argv[1]))
ev = [e for e in t["traceEvents"] if e.get("cat") == "kernel"]
tot = sum(e["dur"] for e in ev)
rules = [("gemm", r"Cijk|gemm|wvSplit|hipblaslt"), ("attention", r"attn|fmha|flash|mha"),
         ("complex/fp64 (RoPE)", r"complex|double"), ("cat/stack", r"CatArray|cat_"),
         ("dtype cast", r"copy_kernel|tofloat|tobfloat|bfloat16_copy|float32_copy"),
         ("layer/rms norm", r"layer_norm|rms_norm|RowwiseMoments"), ("reduce", r"reduce_kernel"),
         ("pow", r"pow_"), ("elementwise", r"elementwise|vectorized|unrolled")]
cats, names = collections.Counter(), collections.Counter()
for e in ev:
    c = next((c for c, r in rules if re.search(r, e["name"], re.I)), "other")
    cats[c] += e["dur"]; names[(c, e["name"][:110])] += e["dur"]
print(f"kernel total {tot/1e3:.1f} ms over {len(ev)} kernels")
for c, d in cats.most_common(): print(f"  {c:22s} {d/1e3:8.1f} ms {100*d/tot:5.1f}%")
for (c, n), d in names.most_common(18): print(f"{d/1e3:8.1f} ms  {c:14s} {n}")
