"""Recompiles after the compile warm-up of an xdit run log (TORCH_LOGS=recompiles), and per-batch times."""
import re, sys
for path in sys.argv[1:]:
    lines = open(path, errors="replace").read().splitlines()
    start = next((i for i, l in enumerate(lines) if "Processing batch 0" in l), None)
    times = [m.group(1) for l in lines for m in [re.search(r"Batch \d+ completed in ([\d.]+)s", l)] if m]
    if start is None:
        print(f"{path}: no batches ran"); continue
    after = lines[start:]
    rec = [l for l in after if "Recompiling function" in l]
    reasons = {}
    for l in after:
        m = re.search(r"__recompiles\]\s+- \d+/\d+: (.*)", l)
        if m:
            r = re.sub(r"expected \d+, actual \d+", "expected N, actual M", m.group(1))
            r = re.sub(r"== \d+", "== N", r)[:110]
            reasons[r] = reasons.get(r, 0) + 1
    print(f"{path.split('/')[-2]}: {len(rec)} recompiles after warm-up; batch times {times}")
    for r, n in sorted(reasons.items(), key=lambda x: -x[1])[:4]:
        print(f"    {n:3d}x {r}")
