"""Summarize the timing sweep (sweep.sh): mean of the timed requests per config, best per (model, duration, GPUs).

usage: sweep_summary.py   -> prints a table and writes /work/results/timing/sweep_summary.json
"""

import glob
import json
import os
import re

rows = []
for path in sorted(p for p in glob.glob("/work/results/timing/sweep_*.json") if not p.endswith("sweep_summary.json")):
    r = json.load(open(path))
    name = r["name"]
    m = re.match(r"sweep_(fewstep4|fewstep|base)_(\d+)s_(g1|u8|cfg2u4)_(sdpa|aiter)", name)
    if not m:
        continue
    model, dur, layout, backend = m.groups()
    timed = r["timed"]
    mean = lambda k: sum(t[k] for t in timed) / len(timed)  # noqa: E731
    log = f"/work/logs/phases_{name}.log"
    recompiles = open(log, errors="ignore").read().count("Recompiling function") if os.path.exists(log) else None
    rows.append({
        "name": name, "model": model, "duration_s": int(dur), "gpus": 1 if layout == "g1" else 8, "layout": layout,
        "backend": backend, "total_s": mean("total"), "denoise_s": mean("denoise"),
        "video_decode_s": mean("video_decode"), "text_s": mean("text_encode"), "audio_decode_s": mean("audio_decode"),
        "runs": [round(t["total"], 3) for t in timed], "recompiles": recompiles, "loadavg": r.get("loadavg"),
    })
best = {}
for r in rows:
    key = (r["model"], r["duration_s"], r["gpus"])
    if key not in best or r["total_s"] < best[key]["total_s"]:
        best[key] = r
print(f"{'config':40s} {'total':>7s} {'denoise':>8s} {'vae':>6s} runs recompiles")
for r in sorted(rows, key=lambda r: (r["model"], r["duration_s"], r["gpus"], r["total_s"])):
    star = "*" if best[(r["model"], r["duration_s"], r["gpus"])] is r else " "
    print(f"{star}{r['name']:39s} {r['total_s']:7.2f} {r['denoise_s']:8.2f} {r['video_decode_s']:6.2f} {r['runs']} "
          f"{r['recompiles']}")
os.makedirs("/work/results/timing", exist_ok=True)
json.dump({"rows": rows, "best": {f"{k[0]}_{k[1]}s_{k[2]}gpu": v for k, v in best.items()}},
          open("/work/results/timing/sweep_summary.json", "w"), indent=1)
