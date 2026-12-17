"""Per config: max/mean rel L2 vs the fp32 reference over all calls, next to eager bf16 (diffusers dump)."""
import glob, json, sys
for model in sys.argv[1:] or ("dis", "pro"):
    rows = []
    for f in sorted(glob.glob(f"/work/parity/tf_{model}_*.json")):
        r = json.load(open(f))["results"]
        if not r or "rel_l2_vs_fp32" not in next(iter(r.values())):
            continue
        name = f.split(f"tf_{model}_")[1][:-5]
        cfg = [v["rel_l2_vs_fp32"] for v in r.values()]
        ref = [v["dump_rel_l2_vs_fp32"] for v in r.values()]
        if not rows:
            rows.append(("eager bf16 1-GPU SDPA (diffusers)", ref))
        rows.append((name, cfg))
    print(f"== {model}: rel L2 vs fp32 over {len(cfg)} calls   video max/mean   audio max/mean")
    for name, vals in rows:
        v = [x[0] for x in vals]; a = [x[1] for x in vals]
        print(f"  {name:<36} {max(v):.4f} / {sum(v)/len(v):.4f}   {max(a):.4f} / {sum(a)/len(a):.4f}")
