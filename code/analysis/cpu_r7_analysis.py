"""The dense CPU worker ladder and the longer session, from one Lonestar6 allocation.

Input: runs_2026-10/results/lonestar6_cpu_r7/n168_k{4,16}_<backend>_<P>.json (job 3533210, one EPYC 7763 node).
Output: analysis/cpu_r7.json.

Definitions follow code/analysis/cpu_metrics.py and code/paper/v2_metrics.py:
  T_ss   mean of the resident batches (batches 2..K) of the session
  T_sess end_to_end_seconds of the session (process start to final persistence)
  E(P)   T(1) / (P T(P)), with T(1) the serial run of the same K on the same node
  S_log  trapezoid integral of E over log2 P divided by log2(Pmax / P0); a point whose time does not improve on every
         smaller scale counts as 0
  rho    E_sess / E_ss
Each point is one session, so the ladders are compared within this allocation, not against the archived cohorts.
"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data" / "runs_2026-10" / "lonestar6_cpu_r7"
OUT = ROOT / "data" / "derived" / "cpu_r7.json"
BACKENDS = {"joblib": "loky", "joblib_threading": "threading", "dask": "dask", "ray": "ray"}
DENSE = (1, 2, 4, 7, 14, 28, 56, 112)
SPARSE = (1, 14, 56, 112)


def load(k, b, P):
    p = RES / f"n168_k{k}_{b}_{P}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("status") != "ok":
        return None
    t = d["timings"]
    return dict(T_ss=st.mean(t["resident_batch_seconds"]), T_sess=float(t["end_to_end_seconds"]),
                batches=len(d["batches"]))


def s_log(points):
    pts = sorted(points)
    gated, best = [], None
    for P, E, T in pts:
        ok = best is None or T < best
        # no-credit rule, as in code/paper/v2_metrics.py (SLOG_RULE); the running-maximum variant would use E * T / best
        gated.append((P, E if ok else 0.0))
        best = T if best is None or T < best else best
    area = sum(0.5 * (ea + eb) * math.log2(pb / pa) for (pa, ea), (pb, eb) in zip(gated, gated[1:]))
    return area / math.log2(gated[-1][0] / gated[0][0]), [P for (P, e), (_, e0, _) in zip(gated, pts) if e != e0]


out = {"source": "runs_2026-10/results/lonestar6_cpu_r7 (Lonestar6 job 3533210, one node)", "ladder": {}, "k16": {}}
ser = {k: load(k, "serial", 1) for k in (4, 16)}
for b, name in BACKENDS.items():
    lad = {}
    for P in DENSE:
        r = ser[4] if P == 1 else load(4, b, P)
        if r is None:
            continue
        lad[P] = dict(T_ss=r["T_ss"], T_sess=r["T_sess"], E_ss=ser[4]["T_ss"] / (P * r["T_ss"]),
                      E_sess=ser[4]["T_sess"] / (P * r["T_sess"]))
    row = {"points": {str(P): v for P, v in lad.items()}}
    for nm, ps in (("dense", DENSE), ("sparse", SPARSE)):
        if all(P in lad for P in ps):
            for iv in ("ss", "sess"):
                S, g = s_log([(P, lad[P][f"E_{iv}"], lad[P][f"T_{iv}"]) for P in ps])
                row[f"S_log_{nm}_{iv}"], row[f"gated_{nm}_{iv}"] = S, g
    out["ladder"][name] = row
    r4, r16 = load(4, b, 112), load(16, b, 112)
    if r4 and r16 and ser[16]:
        e = {}
        for k, r in ((4, r4), (16, r16)):
            ess, ese = ser[k]["T_ss"] / (112 * r["T_ss"]), ser[k]["T_sess"] / (112 * r["T_sess"])
            e[k] = dict(T_ss=r["T_ss"], T_sess=r["T_sess"], E_ss=ess, E_sess=ese, rho=ese / ess)
        out["k16"][name] = dict(k4=e[4], k16=e[16])
out["serial"] = ser
OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
for name, r in out["ladder"].items():
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "points"})
    print("   E_ss", {P: round(v["E_ss"], 2) for P, v in r["points"].items()})
for name, r in out["k16"].items():
    print(name, "rho k4", round(r["k4"]["rho"], 3), "rho k16", round(r["k16"]["rho"], 3),
          "E_ss", round(r["k4"]["E_ss"], 3), round(r["k16"]["E_ss"], 3), "E_sess", round(r["k4"]["E_sess"], 3),
          round(r["k16"]["E_sess"], 3))
