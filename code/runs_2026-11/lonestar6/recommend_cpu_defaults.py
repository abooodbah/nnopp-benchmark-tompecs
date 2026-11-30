"""Which candidate calibration picks for each library.

argv: results_dir done_dir out_json. Built from recommend_cpu.py. For every backend, the candidate (settings
"benchmark" or "default", both at 112 slots) with the lowest mean harness end_to_end_seconds over its completed
calibration sessions (N=112, K=3) is the pick. Written once, at the end of calibration, before any reuse run is
analyzed. The launch-to-exit stamps are listed beside it but do not choose.
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

res, done, out = sys.argv[1:4]
lx = {}
p = os.path.join(res, "launch_exit.csv")
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        lx[r["output"]] = (int(r["t_exit_ns"]) - int(r["t_launch_ns"])) / 1e9
e2e, le, status = defaultdict(list), defaultdict(list), {}
for name in sorted(os.listdir(done)):
    if not name.startswith("cal_"):
        continue
    f = open(os.path.join(done, name)).read().strip()
    try:
        j = json.load(open(f))
    except (OSError, ValueError):
        status[name] = "missing"
        continue
    status[name] = j.get("status")
    if j.get("status") != "ok":
        continue
    cfg = j["config"]
    key = (cfg["backend"], cfg.get("settings", "benchmark"))
    e2e[key].append(j["timings"]["end_to_end_seconds"])
    if f in lx:
        le[key].append(lx[f])
rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "rule": "lowest mean end_to_end_seconds at N=112, K=3, 112 slots", "status": status, "methods": {}}
for b in sorted({k[0] for k in e2e}):
    cands = {s: sum(v) / len(v) for (bb, s), v in e2e.items() if bb == b}
    pick = min(cands, key=cands.get)
    rec["methods"][b] = {"pick": pick,
                         "mean_end_to_end_s": {s: cands[s] for s in sorted(cands)},
                         "sessions": {s: len(e2e[(b, s)]) for s in sorted(cands)},
                         "mean_launch_to_exit_s": {s: sum(le[(b, s)]) / len(le[(b, s)])
                                                   for s in sorted(cands) if le[(b, s)]}}
json.dump(rec, open(out, "w"), indent=1)
print(json.dumps(rec["methods"], indent=1))
