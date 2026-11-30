"""Reanalysis of the existing GPU records (no new runs), read-only.

1. Small-sample intervals: for every GPU efficiency point, a t-based 95% interval for the ratio of mean throughputs
   (log scale, delta method, Welch degrees of freedom) beside the 10,000-resample bootstrap interval the paper uses.
   Checks whether any no-credit decision or any scorecard tie changes under the t-based interval.
2. Run-to-run spread: coefficient of variation of throughput per scale, per platform.
3. Start-up and per-step time of the new runs: T(n) = T0 + n t per lane and scale, and retention at other job
   lengths, rho(n) = E_sess(n) / E_ss.

Writes analysis/stats_r8.json.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_ext2610 as X  # noqa: E402
import gpu_performance as G  # noqa: E402
from _common import ANALYSIS, boot_ratio_of_means  # noqa: E402


def t_ratio(num, den, k):
    """t-based 95% interval for mean(num) / (k mean(den)) on the log scale, Welch degrees of freedom."""
    mn, md = statistics.fmean(num), statistics.fmean(den)
    e = mn / (k * md)
    va = statistics.variance(num) / (len(num) * mn ** 2) if len(num) > 1 else 0.0
    vb = statistics.variance(den) / (len(den) * md ** 2) if len(den) > 1 else 0.0
    v = va + vb
    if v == 0:
        return e, e, e, None
    terms = [x for x, n in ((va, len(num)), (vb, len(den))) if n > 1]
    dfs = [n - 1 for n in (len(num), len(den)) if n > 1]
    df = v ** 2 / sum(x ** 2 / d for x, d in zip(terms, dfs))
    t = sps.t.ppf(0.975, df)
    se = math.sqrt(v)
    return e, e * math.exp(-t * se), e * math.exp(t * se), df


def cv(vals):
    return statistics.stdev(vals) / statistics.fmean(vals) if len(vals) > 1 else 0.0


# ------------------------------------------------------------------ per-run throughputs, archived ladders
s3, rent, pv = G.stampede3_h100(), G.rented(), G.pvc()
rtp, rpp = G.rented("tp_"), G.rented("pp_")
s3tp, _s3pp = G.stampede3_tp_pp()
ls6, _ = G.lonestar6()
EST = "tps_uniform"  # the estimator the paper's tables use
at = lambda rows, P: [r[EST] for r in rows if r["ranks"] == P]  # noqa: E731
s3l = [r for r in s3 if r["lane"].startswith("ladder6r8")]
r1 = [r for r in rent if r["nodes"] == 1]
r2 = [r for r in rent if r["nodes"] == 2]
pvn = [r for r in pv if r["lane"].startswith("ladder_native")]
pvg = [r for r in pv if r["lane"].startswith("ladder1_gloo")]
t1 = [r for r in rtp if r["nodes"] == 1]
t2 = [r for r in rtp if r["nodes"] == 2]
q1 = [r for r in s3tp if r["lane"] == "ladder1 TP"]
p1 = [r for r in rpp if r["nodes"] == 1]
p2 = [r for r in rpp if r["nodes"] == 2]

ARCH = {  # lane: (base runs, [(k, top runs), ...]) as in gpu_performance.main
    "Stampede3 H100": (at(s3l, 1), [(P, at(s3l, P)) for P in (2, 4, 8)]),
    "Rented H100 SXM (1 node)": (at(r1, 1), [(P, at(r1, P)) for P in (2, 4, 8)]),
    "Rented H100 SXM (2 nodes)": (at(r1, 1), [(P, at(r2, P)) for P in (4, 8, 16)]),
    "Stampede3 PVC (native XCCL)": (at(pvn, 1), [(P, at(pvn, P)) for P in (2, 4, 8)]),
    "Stampede3 PVC (socket fallback)": (at(pvn, 1), [(P, at(pvg, P)) for P in (2, 4, 8)]),
    "Lonestar6 A100": (at(ls6, 3), [(n, at(ls6, 3 * n)) for n in (2, 4, 8)]),
    "Rented H100 SXM TP (1 node)": (at(t1, 1), [(P, at(t1, P)) for P in (2, 4, 8)]),
    "Rented H100 SXM TP (2 nodes)": (at(t1, 1), [(P, at(t2, P)) for P in (4, 8, 16)]),
    "Stampede3 H100 TP": (at(q1, 1), [(P, at(q1, P)) for P in (2, 4)]),
    "Rented H100 SXM PP (1 node)": (at(p1, 2), [(P // 2, at(p1, P)) for P in (4, 8)]),
    "Rented H100 SXM PP (2 nodes)": (at(p1, 2), [(P // 2, at(p2, P)) for P in (4, 8)]),  # 16 GPUs ran 8 stages x 2 data-parallel copies
}

# ------------------------------------------------------------------ per-run throughputs, new runs
EXT = {}
EXT_RUNS = {}
# runs that completed without training are not valid runs of the solution (the paper leaves them out)
NOTRAIN = {"Stampede3 H100 Megatron Core", "Lonestar6 A100 Megatron Core", "Lonestar6 A100 Megatron Core (as recorded)"}
for lane, (cluster, method, scaling, rungs) in X.LANES.items():
    if lane in NOTRAIN:
        continue
    data = {P: X.runs(cluster, cfg) for P, cfg in rungs}
    data = {P: r for P, r in data.items() if r}
    if len(data) < 2:
        continue
    base = min(data)
    thr = {P: [r["throughput_tokens_per_s_mean"] for r in rs] for P, rs in data.items()}
    EXT[lane] = (thr[base], [(P / base, thr[P]) for P in sorted(data) if P != base])
    EXT_RUNS[lane] = (cluster, scaling, rungs, data, base)

out = {"intervals": {}, "no_credit": {}, "cv": {}, "ties_x4": {}, "startup": {}}


def ladder(lane, base, tops):
    pts, best_b, best_t, flips = [], 1.0, 1.0, []
    for k, top in sorted(tops, key=lambda x: x[0]):
        if not top or not base:
            continue
        e, lo, hi, df = t_ratio(top, base, k)
        blo, bhi = boot_ratio_of_means(top, base, k)
        keep_b = k * bhi > best_b
        keep_t = k * hi > best_t
        pts.append(dict(k=k, E=e, boot=[blo, bhi], t=[lo, hi], df=df, n=[len(base), len(top)],
                        credit_boot=keep_b, credit_t=keep_t))
        if keep_b != keep_t:
            flips.append(k)
        best_b = max(best_b, k * e)
        best_t = max(best_t, k * e)
    return pts, flips


for src_, lanes in (("archived", ARCH), ("new", EXT)):
    for lane, (base, tops) in lanes.items():
        pts, flips = ladder(lane, base, tops)
        out["intervals"][lane] = dict(source=src_, points=pts)
        out["no_credit"][lane] = dict(zeroed_boot=[p["k"] for p in pts if not p["credit_boot"]],
                                      zeroed_t=[p["k"] for p in pts if not p["credit_t"]], flips=flips)
        cvs = [cv(base)] + [cv(t) for _, t in tops if t]
        out["cv"][lane] = dict(source=src_, max_cv=max(cvs), n_min=min([len(base)] + [len(t) for _, t in tops if t]))

nz_b = sum(len(v["zeroed_boot"]) for v in out["no_credit"].values())
nz_t = sum(len(v["zeroed_t"]) for v in out["no_credit"].values())
npts = sum(len(v["points"]) for v in out["intervals"].values())
wider = sum(1 for v in out["intervals"].values() for p in v["points"]
            if p["t"][1] - p["t"][0] >= p["boot"][1] - p["boot"][0] - 1e-12)
out["no_credit_summary"] = dict(points=npts, zeroed_boot=nz_b, zeroed_t=nz_t, t_wider_points=wider,
                                lanes_with_flips={k: v["flips"] for k, v in out["no_credit"].items() if v["flips"]})
# how far each zeroed point sits from keeping its credit: (upper end of t interval) * k / best smaller throughput
margins = []
for lane, v in out["intervals"].items():
    best = 1.0
    for p in v["points"]:
        if not p["credit_t"]:
            margins.append(dict(lane=lane, k=p["k"], ratio=p["k"] * p["t"][1] / best))
        best = max(best, p["k"] * p["E"])
out["no_credit_summary"]["zeroed_margins_t"] = margins
out["no_credit_summary"]["max_zeroed_ratio_t"] = max((m["ratio"] for m in margins), default=None)

# ------------------------------------------------------------------ scorecard ranking at four Stampede3 H100 GPUs
RANK = {"DDP": ("Stampede3 H100 DDP (whole-run timing)", 4), "TP": ("Stampede3 H100 TP (steps-window power)", 4),
        "FSDP2": ("Stampede3 H100 FSDP2", 4), "Megatron Core": ("Stampede3 H100 Megatron Core (fixed)", 4),
        "JAX": ("Stampede3 H100 JAX", 4), "PP": ("Stampede3 H100 PP (microbatched, metered)", 2)}
pool = {}
for m, (lane, k) in RANK.items():
    p = next(p for p in out["intervals"][lane]["points"] if p["k"] == k)
    pool[m] = p


def ranks(key):
    order = sorted(pool, key=lambda m: -pool[m]["E"])
    rk = {}
    for i, m in enumerate(order):
        prev = order[i - 1] if i else None
        tie = prev is not None and pool[m][key][1] >= pool[prev][key][0]
        rk[m] = rk[prev] if tie else i + 1
    return rk


out["ties_x4"] = dict(boot=ranks("boot"), t=ranks("t"),
                      E={m: p["E"] for m, p in pool.items()},
                      t_int={m: p["t"] for m, p in pool.items()}, boot_int={m: p["boot"] for m, p in pool.items()})
out["ties_x4"]["same"] = out["ties_x4"]["boot"] == out["ties_x4"]["t"]
# CV across runs, per platform, over every scale of the ladders behind the scorecard and Table VI
plat = {}
for lane, v in out["cv"].items():
    key = ("Stampede3 H100" if "Stampede3 H100" in lane else "Lonestar6 A100" if "Lonestar6" in lane
           else "DeepSpeed H100" if "Rented" in lane else "Stampede3 PVC" if "PVC" in lane else lane)
    plat[key] = max(plat.get(key, 0.0), v["max_cv"])
out["cv_by_platform"] = plat
# the same, without the slow socket-fallback lane and the default-setting Lonestar6 multi-GPU lanes
plat_main = {}
for lane, v in out["cv"].items():
    if "fallback" in lane or "as recorded" in lane:
        continue
    key = ("Stampede3 H100" if "Stampede3 H100" in lane else "Lonestar6 A100" if "Lonestar6" in lane
           else "DeepSpeed H100" if "Rented" in lane else "Stampede3 PVC" if "PVC" in lane else lane)
    plat_main[key] = max(plat_main.get(key, 0.0), v["max_cv"])
out["cv_by_platform_native"] = plat_main

# ------------------------------------------------------------------ start-up and per-step time, new runs
from datetime import datetime  # noqa: E402

for lane, (cluster, scaling, rungs, data, base) in EXT_RUNS.items():
    per = {}
    for P, cfg in rungs:
        d = os.path.join(X.ROOT, cluster, cfg)
        if not os.path.isdir(d):
            continue
        T, t, n = [], [], []
        for rep in sorted(os.listdir(d)):
            mp, sp = os.path.join(d, rep, "run_manifest.json"), os.path.join(d, rep, "summary_metrics.json")
            if not os.path.exists(sp):
                continue
            s = json.load(open(sp, encoding="utf-8"))
            if os.path.exists(mp):
                m = json.load(open(mp, encoding="utf-8"))
                a = datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
                b = datetime.fromisoformat(m["finished_at"].replace("Z", "+00:00"))
                T.append((b - a).total_seconds())
            elif s.get("run_window"):
                T.append(s["run_window"]["finished_at"] - s["run_window"]["started_at"])
            else:
                continue
            t.append(statistics.fmean(s["step_time_ms"]) / 1000)
            n.append(len(s["step_time_ms"]))
        if T:
            Tm, tm = statistics.fmean(T), statistics.fmean(t)
            per[P] = dict(T_sess=Tm, t_step=tm, steps=n[0], T0=Tm - n[0] * tm)
    if base not in per or len(per) < 2:
        continue
    b = per[base]
    res = {}
    for P, v in per.items():
        if P == base:
            continue
        k = P / base

        def rho(nn):
            Tb, Tp = b["T0"] + nn * b["t_step"], v["T0"] + nn * v["t_step"]
            e_ss = b["t_step"] / v["t_step"] if scaling == "weak" else b["t_step"] / (k * v["t_step"])
            e_se = Tb / Tp if scaling == "weak" else Tb / (k * Tp)
            return e_se / e_ss

        res[str(P)] = dict(T0_base=b["T0"], T0=v["T0"], t_base=b["t_step"], t=v["t_step"],
                           rho_measured_length=rho(v["steps"]), rho_1000=rho(1000), rho_10000=rho(10000),
                           steps=v["steps"])
    out["startup"][lane] = res

json.dump(out, open(os.path.join(ANALYSIS, "stats_r8.json"), "w", encoding="utf-8"), indent=1, default=float)
s = out["no_credit_summary"]
print("t wider", s["t_wider_points"], "points", s["points"], "zeroed boot", s["zeroed_boot"], "zeroed t", s["zeroed_t"], "flips", s["lanes_with_flips"])
print("max zeroed ratio (t upper end / best smaller)", s["max_zeroed_ratio_t"])
print("ties boot", out["ties_x4"]["boot"])
print("ties t   ", out["ties_x4"]["t"], "same:", out["ties_x4"]["same"])
for m in pool:
    print(m, round(pool[m]["E"], 3), [round(x, 3) for x in pool[m]["boot"]], [round(x, 3) for x in pool[m]["t"]])
print("cv by platform", {k: round(v, 4) for k, v in plat.items()})
print("cv native", {k: round(v, 4) for k, v in plat_main.items()})
for lane in ("Stampede3 H100 DDP (whole-run timing)", "Stampede3 H100 TP (steps-window power)", "Stampede3 H100 FSDP2",
             "Stampede3 H100 Megatron Core (fixed)", "Stampede3 H100 JAX", "Stampede3 H100 PP (microbatched, metered)"):
    for P, v in out["startup"].get(lane, {}).items():
        print(lane, P, {k2: round(x, 3) for k2, x in v.items()})
