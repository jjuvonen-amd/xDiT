# Exposed communication in the denoise windows: busy(all kernels) - busy(non-comm kernels). usage: exposed_comm.py trace.json
import json, re, sys
from analyze_trace import union
ev = json.load(open(sys.argv[1]))["traceEvents"]
ks = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
ph = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == "phase::denoise"]
s, e = min(p["ts"] for p in ph), max(p["ts"] + p["dur"] for p in ph)
w = [k for k in ks if s <= k["ts"] < e]
comm = lambda k: re.search(r"nccl|rccl|AllReduce|AllGather|AllToAll|dda", k["name"])
allb = union([(k["ts"], k["ts"] + k["dur"]) for k in w]); nonc = union([(k["ts"], k["ts"] + k["dur"]) for k in w if not comm(k)])
c = sum(k["dur"] for k in w if comm(k)); streams = {k.get("args", {}).get("stream") for k in w if comm(k)}
print(f"denoise wall {(e-s)/1e3:.1f} ms busy {allb/1e3:.1f} compute-only busy {nonc/1e3:.1f} -> exposed comm {(allb-nonc)/1e3:.1f} ms of {c/1e3:.1f} ms comm kernel time; comm streams {streams}")
for name in sorted({re.sub(r'\(.*', '', k['name'])[:60] for k in w if comm(k)}):
    sel = [k for k in w if comm(k) and k["name"].startswith(name[:40])]
    print(f"  {name:60s} {len(sel):5d} calls {sum(k['dur'] for k in sel)/1e3:8.1f} ms  mean {sum(k['dur'] for k in sel)/len(sel):7.1f} us")
