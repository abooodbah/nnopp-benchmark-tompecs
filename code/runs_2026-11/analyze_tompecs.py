"""Analysis of the TOMPECS runs.

Reads only runs_2026-11/results/lonestar6/tompecs/ (retrieved from /scratch/08447/<user>/nnopp-tompecs/) and
runs_2026-11/lonestar6/prediction_inputs_2026-11-19.json. Writes only runs_2026-11/analysis_tompecs/.

Definitions follow the paper: E = X_P / (P X_1) with X in tokens/s (weak scaling, fixed per-GPU batch); retention
rho = E_sess / E_ss; usefulness U(H) = H R* / (C + H R) and reuse horizon H* = C / (R_default - R) in node-seconds.
Intervals: Student-t 95%, mean +- t(n-1) s / sqrt(n).
"""
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "data" / "runs_2026-11" / "lonestar6" / "tompecs"
G, C = D / "gpu", D / "cpu"
OUT = HERE.parents[1] / "data" / "runs_2026-11" / "analysis"
OUT.mkdir(exist_ok=True)
PRED = json.loads((HERE / "lonestar6" / "prediction_inputs_2026-11-19.json").read_text(encoding="utf-8"))
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}
A100_PEAK = 312e12
RAPL_WRAP = 65_532_610_987
V, T = 8192, 1024


def ci(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(xs)
    if n == 0:
        return dict(n=0)
    m = st.mean(xs)
    if n == 1:
        return dict(n=1, mean=m, values=xs)
    s = st.stdev(xs)
    t = T95.get(n - 1, 1.96)
    h = t * s / math.sqrt(n)
    return dict(n=n, mean=m, sd=s, t=t, lo=m - h, hi=m + h, half=h, cv=s / m if m else None, values=xs)


def fmt(c, p=3):
    if not c or c.get("n", 0) == 0:
        return "n/a"
    if c["n"] == 1:
        return f"{c['mean']:.{p}g} (n=1)"
    return f"{c['mean']:.{p}g} [{c['lo']:.{p}g}, {c['hi']:.{p}g}] (n={c['n']})"


def flop_per_token(d, L):
    return 6 * (L * 12 * d * d + d * V) + 12 * L * T * d


F = {"W-large": flop_per_token(1536, 24), "W-xl": flop_per_token(2560, 32)}

# ------------------------------------------------------------------ GPU records
rows = list(csv.DictReader(open(G / "run_summary.csv", newline="")))
lx = {r["run_id"]: r for r in csv.DictReader(open(G / "launch_exit.csv", newline=""))}
runs = {}
for r in rows:
    rid = r["run_id"]
    if rid in runs and runs[rid]["status"] in "NC" and r["status"] not in "NC":
        continue  # keep a completed attempt over a later failed one
    runs[rid] = r


def steps(rid):
    p = G / "steps" / f"steps_{rid}.csv"
    if not p.exists():
        return []
    return [dict(idx=int(s["step_idx"]), warm=s["is_warmup"] == "1", t0=int(s["t_start_ns"]), t1=int(s["t_end_ns"]),
                 ms=float(s["step_ms"]), loss=float(s["loss"])) for s in csv.DictReader(open(p, newline=""))]


def power(rid):
    p = G / "power" / f"power_{rid}.csv"
    if not p.exists():
        return {}
    by = defaultdict(list)
    for s in csv.DictReader(open(p, newline="")):
        if s["nvsmi_timestamp"] == "#":
            continue
        try:
            by[int(s["gpu_index"])].append((int(s["host_ns"]), float(s["power_w"])))
        except ValueError:
            pass
    return by


def energy_j(pw, gpus, t0, t1):
    """Trapezoid integral of board power over [t0, t1] (ns), summed over GPUs 0..gpus-1; None if a GPU lacks samples."""
    tot = 0.0
    for g in range(gpus):
        s = [x for x in pw.get(g, []) if t0 - 2e8 <= x[0] <= t1 + 2e8]
        if len(s) < 2:
            return None
        e = 0.0
        for (ta, wa), (tb, wb) in zip(s, s[1:]):
            a, b = max(ta, t0), min(tb, t1)
            if b > a:
                e += (wa + wb) / 2 * (b - a) / 1e9
        tot += e
    return tot


def metrics(rid, lo=None, hi=None):
    """Steady throughput over timed steps with lo <= step_idx <= hi (0-based; step 6 is idx 5)."""
    r = runs[rid]
    ss = steps(rid)
    if not ss or r["status"] not in "NC":
        return None
    tok = int(r["tokens_per_step"])
    meas = [s for s in ss if not s["warm"] and (lo is None or s["idx"] >= lo) and (hi is None or s["idx"] <= hi)]
    beyond = [s for s in ss if hi is not None and s["idx"] > hi]
    t_meas = sum(s["ms"] for s in meas) / 1e3
    out = dict(tok_s=tok * len(meas) / t_meas, step_s=t_meas / len(meas), n_steps=len(meas),
               loss_first=ss[0]["loss"], loss_last=ss[-1]["loss"], loss_fell=ss[-1]["loss"] < ss[0]["loss"],
               mem_alloc=float(r["peak_mem_alloc_gib"]), mem_res=float(r["peak_mem_res_gib"]), gpus=int(r["gpus"]))
    L = lx.get(rid)
    if L:
        sess = (int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9 - sum(s["ms"] for s in beyond) / 1e3
        n_all = len([s for s in ss if hi is None or s["idx"] <= hi])
        out.update(session_s=sess, sess_tok_s=tok * n_all / sess,
                   overhead_s=sess - sum(s["ms"] for s in ss if hi is None or s["idx"] <= hi) / 1e3)
    if L and L.get("rapl_uj_start") and L.get("rapl_uj_end"):
        # RAPL zones in glob order: package-0, core (0:0), package-1, core (1:0); each wraps at 65,532,610,987 uJ
        # (max_energy_range_uj read on Lonestar6). Runs are far shorter than one wrap at node power, so one wrap at most.
        a_, b_ = [int(x) for x in L["rapl_uj_start"].split(";")], [int(x) for x in L["rapl_uj_end"].split(";")]
        if len(a_) == len(b_) == 4:
            dj = [((y - x) % RAPL_WRAP) / 1e6 for x, y in zip(a_, b_)]
            out.update(cpu_pkg_j_run=dj[0] + dj[2], cpu_pkg_w_run=(dj[0] + dj[2]) / ((int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9))
    pw = power(rid)
    if pw and meas:
        e = energy_j(pw, out["gpus"], meas[0]["t0"], meas[-1]["t1"])
        if e is not None:
            out.update(energy_j=e, j_per_tok=e / (tok * len(meas)), mean_w=e / ((meas[-1]["t1"] - meas[0]["t0"]) / 1e9))
    return out


R = {"meta": {}, "gpu": {}, "cpu": {}}
METHODS = ["ddp", "fsdp2", "megatron", "tp"]
ML = {"ddp": "DDP", "fsdp2": "FSDP2", "megatron": "Megatron Core", "tp": "TP"}
R["meta"]["status_counts"] = dict(sorted(((k, sum(1 for r in runs.values() if r["status"] == k))
                                          for k in {r["status"] for r in runs.values()})))
R["meta"]["not_completed"] = {k: (r["status"], r["failure_class"]) for k, r in runs.items() if r["status"] not in "NC"}
# loss profile per configuration (round-1 run; same seed, so later rounds repeat the curve). With random targets the
# loss first rises for a few steps under AdamW at lr 1e-3 and then falls, so first-vs-last alone misreads short runs.
prof = {}
for k in sorted(runs):
    ss = steps(k)
    if not ss:
        continue
    cfg = k.rsplit("_r", 1)[0]
    if cfg in prof:
        prof[cfg]["n_runs"] += 1
        prof[cfg]["same_curve_as_first_run"] &= [round(s["loss"], 4) for s in ss] == prof[cfg]["_curve"]
        continue
    lo = [s["loss"] for s in ss]
    pk = max(range(len(lo)), key=lambda i: lo[i])
    prof[cfg] = dict(n_steps=len(lo), first=lo[0], peak=lo[pk], peak_step=pk + 1, last=lo[-1], last_below_first=lo[-1] < lo[0],
                     last_below_peak=lo[-1] < lo[pk], n_runs=1, same_curve_as_first_run=True,
                     _curve=[round(x, 4) for x in lo])
for v in prof.values():
    v.pop("_curve")
R["meta"]["loss_profile"] = prof

# 1. headline W-large values with intervals; paired-round efficiency
rounds6 = [f"r0{i}" for i in range(1, 7)]
big = {}
for m in METHODS:
    one = {r: metrics(f"p2_large_{m}_1g_default_{r}") if f"p2_large_{m}_1g_default_{r}" in runs else None for r in rounds6}
    sysr = {r: metrics(f"p3_large_{m}_3g_SYS_{r}") if f"p3_large_{m}_3g_SYS_{r}" in runs else None for r in rounds6}
    dflt = {r: metrics(f"p4_large_{m}_3g_default_{r}") if f"p4_large_{m}_3g_default_{r}" in runs else None for r in rounds6}
    d = {}
    for lab, src in (("1gpu", one), ("3gpu_SYS", sysr), ("3gpu_default", dflt)):
        v = [x for x in src.values() if x]
        d[lab] = dict(tok_s=ci([x["tok_s"] for x in v]), step_s=ci([x["step_s"] for x in v]),
                      j_per_tok=ci([x.get("j_per_tok") for x in v]), mem_alloc_gib=ci([x["mem_alloc"] for x in v]),
                      mem_res_gib=ci([x["mem_res"] for x in v]), overhead_s=ci([x.get("overhead_s") for x in v]),
                      cpu_pkg_w_run=ci([x.get("cpu_pkg_w_run") for x in v]))
    for lab, src in (("SYS", sysr), ("default", dflt)):
        pr = [(one[r], src[r]) for r in rounds6 if one[r] and src[r]]
        d[f"E3_{lab}"] = ci([b["tok_s"] / (3 * a["tok_s"]) for a, b in pr])
        d[f"E3_{lab}_session"] = ci([b["sess_tok_s"] / (3 * a["sess_tok_s"]) for a, b in pr if "sess_tok_s" in b])
        d[f"rho3_{lab}"] = ci([(b["sess_tok_s"] / a["sess_tok_s"]) / (b["tok_s"] / a["tok_s"]) for a, b in pr
                               if "sess_tok_s" in b])
        d[f"energy_ratio3_{lab}"] = ci([b["j_per_tok"] / a["j_per_tok"] for a, b in pr
                                        if "j_per_tok" in a and "j_per_tok" in b])
        d[f"pairs_{lab}"] = len(pr)
    pr = [(dflt[r], sysr[r]) for r in rounds6 if dflt[r] and sysr[r]]
    d["site_gain_tok_s"] = ci([b["tok_s"] / a["tok_s"] for a, b in pr])
    d["share_of_peak_1gpu"] = ci([x["tok_s"] * F["W-large"] / A100_PEAK for x in one.values() if x])
    big[m] = d
R["gpu"]["W-large"] = big
# rank by E3 SYS with interval overlap
order = sorted(METHODS, key=lambda m: -(big[m]["E3_SYS"].get("mean") or 0))
R["gpu"]["W-large_rank_E3_SYS"] = [(ML[m], big[m]["E3_SYS"].get("lo"), big[m]["E3_SYS"].get("hi")) for m in order]
R["gpu"]["W-large_rank_intervals_overlap"] = [
    (ML[a], ML[b], big[a]["E3_SYS"].get("lo", 0) <= big[b]["E3_SYS"].get("hi", 0)) for a, b in zip(order, order[1:])]

# 3. window sensitivity: steps 6-35 vs 6-155 (idx 5..34 vs 5..154), phases 2 and 3
win = {}
for m in METHODS:
    w = {}
    for lab, hi in (("6-35", 34), ("6-155", 154)):
        E, rho = [], []
        for r in rounds6:
            a, b = f"p2_large_{m}_1g_default_{r}", f"p3_large_{m}_3g_SYS_{r}"
            if a in runs and b in runs:
                ma, mb = metrics(a, 5, hi), metrics(b, 5, hi)
                if ma and mb:
                    E.append(mb["tok_s"] / (3 * ma["tok_s"]))
                    if "sess_tok_s" in ma and "sess_tok_s" in mb:
                        rho.append((mb["sess_tok_s"] / ma["sess_tok_s"]) / (mb["tok_s"] / ma["tok_s"]))
        w[lab] = dict(E3_SYS=ci(E), rho3_SYS=ci(rho))
    w["E_change_6-35_minus_6-155"] = (w["6-35"]["E3_SYS"].get("mean") or 0) - (w["6-155"]["E3_SYS"].get("mean") or 0)
    w["rho_change_6-35_minus_6-155"] = (w["6-35"]["rho3_SYS"].get("mean") or 0) - (w["6-155"]["rho3_SYS"].get("mean") or 0)
    win[m] = w
R["gpu"]["window_sensitivity"] = win

# 4. GPU testing cost: phase-1 calibration (8 runs), and the reuse horizon for 1,000- and 10,000-step jobs
cal = {}
for m in METHODS:
    for nc in ("SYS", "default"):
        rid = f"p1_large_{m}_3g_{nc}_r01"
        if rid in lx:
            L = lx[rid]
            mm = metrics(rid) if rid in runs else None
            cal[f"{m}_{nc}"] = dict(node_s=(int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9,
                                    tok_s=mm["tok_s"] if mm else None, status=runs.get(rid, {}).get("status"))
C_test = sum(v["node_s"] for v in cal.values())
pick = max((k for k in cal if cal[k]["tok_s"]), key=lambda k: cal[k]["tok_s"]) if cal else None


JOB_TOK_STEP = 3 * 4 * T  # a "step" of the reused job = the DDP/FSDP2 global batch on 3 GPUs (12,288 tokens); the
# methods' own steps hold 12,288 (DDP, FSDP2), 6,144 (Megatron Core, 2 per GPU) and 3,072 tokens (TP), so jobs are
# compared at equal tokens, not equal steps


def job_node_s(m, nc, n_steps):
    """Machine time (node-seconds; the job holds the whole node) of one job of n_steps x 12,288 tokens with method m
    at 3 GPUs: mean start-up and shutdown overhead + tokens / mean steady-state tokens/s, both from the phase-3 (SYS)
    or phase-4 (default) runs."""
    d = big[m]["3gpu_SYS" if nc == "SYS" else "3gpu_default"]
    if not d["tok_s"].get("n"):
        return None
    return d["overhead_s"]["mean"] + n_steps * JOB_TOK_STEP / d["tok_s"]["mean"]


use = dict(C_node_s=C_test, calibration=cal, recommendation=pick)
for n in (1000, 10000):
    if not pick:
        break
    pm, pn = pick.rsplit("_", 1)
    Rr = job_node_s(pm, pn, n)
    cands = {f"{m}_{nc}": job_node_s(m, nc, n) for m in METHODS for nc in ("SYS", "default")}
    cands = {k: v for k, v in cands.items() if v}
    if not cands or not Rr:
        continue
    Rstar = min(cands.values())
    hz = {}
    for m in METHODS:  # every untested default a user might take: one method at 3 GPUs with default NCCL settings
        Rd = cands.get(f"{m}_default")
        hz[f"default_{m}"] = dict(R_default=Rd, H_star=(C_test / (Rd - Rr) if Rd and Rd > Rr else None))
    use[f"{n}_steps"] = dict(R=Rr, R_star=Rstar, tau=C_test / Rr, U10=10 * Rstar / (C_test + 10 * Rr),
                             U100=100 * Rstar / (C_test + 100 * Rr), horizons=hz, candidates=cands)
R["gpu"]["testing_cost"] = use

# 5. W-xl
xl = {}
for lab, pref, n in (("SYS", "p5a_xl_fsdp2_3g_SYS", 5), ("default", "p5b_xl_fsdp2_3g_default", 3)):
    v = [metrics(f"{pref}_r0{i}") for i in range(1, n + 1) if f"{pref}_r0{i}" in runs]
    st_ = [runs[f"{pref}_r0{i}"]["status"] for i in range(1, n + 1) if f"{pref}_r0{i}" in runs]
    v = [x for x in v if x]
    tc = PRED["inputs"]["t_compute_s"]
    xl[lab] = dict(statuses=st_, tok_s=ci([x["tok_s"] for x in v]), step_s=ci([x["step_s"] for x in v]),
                   share_of_peak=ci([x["tok_s"] / 3 * F["W-xl"] / A100_PEAK for x in v]),
                   mem_alloc_gib=ci([x["mem_alloc"] for x in v]), mem_res_gib=ci([x["mem_res"] for x in v]),
                   j_per_tok=ci([x.get("j_per_tok") for x in v]), E_vs_t_compute=ci([tc / x["step_s"] for x in v]),
                   overhead_s=ci([x.get("overhead_s") for x in v]), cpu_pkg_w_run=ci([x.get("cpu_pkg_w_run") for x in v]))
    p = PRED["predictions"][lab]
    E = xl[lab]["E_vs_t_compute"].get("mean")

    def err(x, lo, hi):
        return None if x is None else (0.0 if lo <= x <= hi else (x - hi if x > hi else x - lo))
    xl[lab]["prediction"] = dict(E_no_overlap=p["E_no_overlap"], E_full_overlap=p["E_full_overlap"],
                                 step_s_no_overlap=p["step_s_no_overlap"], step_s_full_overlap=p["step_s_full_overlap"],
                                 error_E_vs_no_overlap=err(E, *p["E_no_overlap"]),
                                 error_E_vs_full_overlap=err(E, *p["E_full_overlap"]),
                                 inside_either=(E is not None and (p["E_no_overlap"][0] <= E <= p["E_full_overlap"][1])))
if xl["SYS"]["step_s"].get("n") and xl["default"]["step_s"].get("n"):
    xl["default_over_SYS_step_time"] = xl["default"]["step_s"]["mean"] / xl["SYS"]["step_s"]["mean"]
    xl["predicted_default_over_SYS"] = PRED["predictions"]["default_over_SYS_step_time_no_overlap"]
    xl["SYS_over_default_tok_s"] = xl["SYS"]["tok_s"]["mean"] / xl["default"]["tok_s"]["mean"]
dd = runs.get("p5c_xl_ddp_3g_SYS_r01")
xl["ddp_SYS"] = dict(status=dd["status"], failure=dd["failure_class"], peak_alloc_gib=dd["peak_mem_alloc_gib"]) if dd else None
pf = runs.get("pf_xl_fsdp2_3g_sys_dry")
xl["dry_run"] = dict(status=pf["status"], peak_alloc_gib=pf["peak_mem_alloc_gib"]) if pf else None
R["gpu"]["W-xl"] = xl

# ------------------------------------------------------------------ CPU
cl = {r["run_id"]: r for r in csv.DictReader(open(C / "results" / "launch_exit.csv", newline=""))}
cpu = defaultdict(lambda: defaultdict(list))
SLIM = json.loads((C / "results" / "cpu_results_slim.json").read_text(encoding="utf-8"))  # extract of the full JSONs
for rid, j in sorted(SLIM.items()):
    lib = j["config"]["backend"]
    if j.get("status") != "ok":
        cpu[lib]["failed"].append(rid)
        continue
    tm = j["timings"]
    cpu[lib]["steady_per_batch_s"].append(st.mean(tm["resident_batch_seconds"]))
    cpu[lib]["first_batch_s"].append(tm["first_batch_seconds"])
    cpu[lib]["session_s"].append(tm["end_to_end_seconds"])
    cpu[lib]["startup_s"].append(tm["entry_to_data_ready_seconds"])
    cpu[lib]["teardown_s"].append(tm["teardown_seconds"])
    if rid in cl:
        cpu[lib]["launch_to_exit_s"].append((int(cl[rid]["t_exit_ns"]) - int(cl[rid]["t_launch_ns"])) / 1e9)
for lib, d in cpu.items():
    R["cpu"][lib] = {k: (ci(v) if k != "failed" else v) for k, v in d.items()}
libs = [l for l in ("joblib", "joblib_threading", "dask", "ray") if l in R["cpu"]]
for key in ("steady_per_batch_s", "session_s", "launch_to_exit_s"):
    R["cpu"][f"rank_{key}"] = sorted(libs, key=lambda l: R["cpu"][l][key]["mean"])
if "ray" in R["cpu"] and "joblib" in R["cpu"]:
    ray, lok = R["cpu"]["ray"], R["cpu"]["joblib"]

    def sep(a, b):  # True when the two intervals do not overlap
        return a["hi"] < b["lo"] or b["hi"] < a["lo"]
    R["cpu"]["reversal"] = dict(
        steady_ray_minus_loky_s=ray["steady_per_batch_s"]["mean"] - lok["steady_per_batch_s"]["mean"],
        steady_intervals_separate=sep(ray["steady_per_batch_s"], lok["steady_per_batch_s"]),
        session_ray_minus_loky_s=ray["session_s"]["mean"] - lok["session_s"]["mean"],
        session_intervals_separate=sep(ray["session_s"], lok["session_s"]),
        ray_steady_rank=R["cpu"]["rank_steady_per_batch_s"].index("ray") + 1,
        ray_session_rank=R["cpu"]["rank_session_s"].index("ray") + 1,
        steady_rank_intervals=[(l, R["cpu"][l]["steady_per_batch_s"]["lo"], R["cpu"][l]["steady_per_batch_s"]["hi"])
                               for l in R["cpu"]["rank_steady_per_batch_s"]],
        session_rank_intervals=[(l, R["cpu"][l]["session_s"]["lo"], R["cpu"][l]["session_s"]["hi"])
                                for l in R["cpu"]["rank_session_s"]])

(OUT / "results_tompecs_2026-11-19.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")

# ------------------------------------------------------------------ short text report
L = ["# TOMPECS runs: analysis (Step 6)", "", "All intervals are Student-t 95%: mean [low, high] (n runs).", ""]
L += ["## Run outcomes", "", f"Status counts: {R['meta']['status_counts']}",
      f"Not completed: {R['meta']['not_completed'] or 'none'}", "",
      "Loss profile per configuration (first step, highest with its step number counted from 1, last; runs of one configuration share the seed):", "",
      "| Configuration | steps | first | peak (step) | last | last < first | last < peak | runs, same curve |",
      "|---|---|---|---|---|---|---|---|"]
for k, v in prof.items():
    L.append(f"| {k} | {v['n_steps']} | {v['first']:.3f} | {v['peak']:.3f} ({v['peak_step']}) | {v['last']:.3f} | "
             f"{v['last_below_first']} | {v['last_below_peak']} | {v['n_runs']}, {v['same_curve_as_first_run']} |")
L.append("")
L += ["## 1. W-large, 3 GPUs (paired rounds)", "",
      "| Method | tok/s 1 GPU | tok/s 3 GPUs SYS | E3 SYS | E3 default | Site gain | rho3 SYS | Energy/token 3 vs 1 (SYS) |",
      "|---|---|---|---|---|---|---|---|"]
for m in METHODS:
    b = big[m]
    L.append(f"| {ML[m]} | {fmt(b['1gpu']['tok_s'])} | {fmt(b['3gpu_SYS']['tok_s'])} | {fmt(b['E3_SYS'])} | "
             f"{fmt(b['E3_default'])} | {fmt(b['site_gain_tok_s'])} | {fmt(b['rho3_SYS'])} | {fmt(b['energy_ratio3_SYS'])} |")
L += ["", f"Rank by E3 SYS: {R['gpu']['W-large_rank_E3_SYS']}",
      f"Adjacent intervals overlap: {R['gpu']['W-large_rank_intervals_overlap']}", ""]
L += ["Peak memory per GPU (GiB, allocated): " + "; ".join(
    f"{ML[m]} 1 GPU {fmt(big[m]['1gpu']['mem_alloc_gib'])}, 3 GPUs {fmt(big[m]['3gpu_SYS']['mem_alloc_gib'])}"
    for m in METHODS), ""]
L += ["## 2. CPU, 112 workers, 168 tasks in 4 batches", "", "| Library | steady s/batch | complete session s | launch to exit s | start-up s |",
      "|---|---|---|---|---|"]
for l in libs:
    c = R["cpu"][l]
    L.append(f"| {l} | {fmt(c['steady_per_batch_s'], 4)} | {fmt(c['session_s'], 4)} | {fmt(c.get('launch_to_exit_s'), 4)} | {fmt(c['startup_s'], 4)} |")
L += ["", f"Reversal check: {json.dumps(R['cpu'].get('reversal'), default=str)}", ""]
L += ["## 3. Window sensitivity (3 GPUs SYS)", "", "| Method | E3 steps 6-35 | E3 steps 6-155 | rho3 6-35 | rho3 6-155 |", "|---|---|---|---|---|"]
for m in METHODS:
    w = win[m]
    L.append(f"| {ML[m]} | {fmt(w['6-35']['E3_SYS'])} | {fmt(w['6-155']['E3_SYS'])} | {fmt(w['6-35']['rho3_SYS'])} | {fmt(w['6-155']['rho3_SYS'])} |")
L += ["", "## 4. GPU testing cost", "", f"C = {C_test:.0f} node-seconds over {len(cal)} calibration runs; "
      f"recommendation: {pick}. Jobs of 1,000 and 10,000 steps of 12,288 tokens; R, R* in node-seconds.", "",
      "Calibration runs: " + "; ".join(f"{k} {v['node_s']:.0f} s, {v['tok_s']:.0f} tok/s" for k, v in cal.items()), ""]
for n in (1000, 10000):
    u = use.get(f"{n}_steps")
    if u:
        L.append(f"- {n:,} steps: R = {u['R']:.0f} node-s, R* = {u['R_star']:.0f}, tau = {u['tau']:.2f} reuses, "
                 f"U(10) = {u['U10']:.2f}, U(100) = {u['U100']:.2f}; H* against each untested default: "
                 + ", ".join(f"{k[8:]} {v['H_star']:.2f}" if v["H_star"] else f"{k[8:]} none" for k, v in u["horizons"].items())
                 + "; candidates " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(u["candidates"].items(), key=lambda kv: kv[1])))
L += ["", "## 5. W-xl FSDP2, 3 GPUs", ""]
for lab in ("SYS", "default"):
    x = xl[lab]
    L += [f"- {lab}: statuses {x['statuses']}; tok/s {fmt(x['tok_s'])}; step s {fmt(x['step_s'])}; share of peak "
          f"{fmt(x['share_of_peak'])}; peak alloc GiB {fmt(x['mem_alloc_gib'])}; J/token {fmt(x['j_per_tok'])}",
          f"  - measured E (0.197 s / step time) {fmt(x['E_vs_t_compute'])}; predicted no overlap "
          f"{[round(v, 3) for v in x['prediction']['E_no_overlap']]}, full overlap "
          f"{[round(v, 3) for v in x['prediction']['E_full_overlap']]}; error vs no-overlap range "
          f"{x['prediction']['error_E_vs_no_overlap']}"]
L += [f"- default / SYS step time: {xl.get('default_over_SYS_step_time')} (predicted {xl.get('predicted_default_over_SYS')})",
      f"- DDP SYS: {xl['ddp_SYS']}", f"- dry run: {xl['dry_run']}"]
(OUT / "results_tompecs_2026-11-19.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
