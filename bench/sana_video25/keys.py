import json, struct, re, glob, collections
base = None
for name in ["SANA_Video_2.5.safetensors", "SANA_Video_2.5_fewstep.safetensors"]:
    f = glob.glob(f"/app/huggingface_models/hub/models--Efficient-Large-Model--SANA-Video_2.5/snapshots/*/checkpoints/{name}")[0]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    meta = h.pop("__metadata__", None)
    dtypes = collections.Counter(v["dtype"] for v in h.values())
    pat = collections.OrderedDict()
    for k, v in h.items():
        g = re.sub(r"\.\d+\.", ".N.", k)
        pat.setdefault(g, (v["shape"], v["dtype"]))
    print(name, len(h), dict(dtypes), meta)
    if base is None:
        base = set(pat)
        for g, (s, d) in pat.items(): print("  ", g, s, d)
    else:
        for g in pat:
            if g not in base: print("  + ", g, pat[g])
        print("  - missing vs base:", [g for g in base if g not in pat])
