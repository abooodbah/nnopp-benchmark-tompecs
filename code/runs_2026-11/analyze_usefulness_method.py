"""Usefulness U per method from the usefulness runs.

Reads only runs_2026-11/results/lonestar6/usefulness/ and the prediction
(runs_2026-11/lonestar6/prediction_inputs_usefulness_2026-11-21.json). Writes only
runs_2026-11/analysis_tompecs/usefulness_method_<date>.{json,md}.

Definitions (fixed in the prediction file before the runs):
  U(H) = H R* / (C + H R), tau = C / R, H* = C / (R_default - R) ("never" when R_default <= R).
  Machine time in node-seconds; every run holds one node.
  C: the method's calibration runs, every attempt counted (machine time spent testing), default included.
  R*: per case the method's fastest candidate by the mean over rounds (hindsight); R, R*, R_default per round with the
  same choices in every round; U and H* per round, Student-t 95% over rounds with C fixed.
  CPU time of a run: harness end_to_end_seconds (primary); the srun launch-to-exit stamps give a second boundary.
  GPU reuse = one training task of 1,000 x 12,288 tokens: run overhead (launch to exit minus all timed steps) plus
  12,288,000 / measured tokens/s. GPU C: launch to exit of the calibration runs.
  GPU validity: a run whose every logged loss is within 0.001 of the first is invalid (loss does not move).
"""
import csv
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "data" / "runs_2026-11" / "lonestar6" / "usefulness"
CD, GD, AD = D / "cpu", D / "gpu", D / "accounting"
OUT = HERE.parents[1] / "data" / "runs_2026-11" / "analysis"
PRED = json.loads((HERE / "lonestar6" / "prediction_inputs_usefulness_2026-11-21.json").read_text(encoding="utf-8"))
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-22"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
HS = [10, 100, 1000]
CASES = [(168, 4), (56, 4), (168, 1), (56, 1)]
CPU_M = {"joblib": "Loky", "joblib_threading": "Threading", "dask": "Dask", "ray": "Ray"}
PRED_CPU = {"joblib": "loky", "joblib_threading": "threading", "dask": "dask", "ray": "ray"}
GPU_M = {"ddp": "DDP", "fsdp2": "FSDP2", "megatron": "Megatron Core", "tp": "TP"}
GPU_C = ["1g_default", "2g_default", "2g_SYS", "3g_default", "3g_SYS"]
JOB_TOK = 1000 * 3 * 4 * 1024
LOSS_TOL = 1e-3


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = st.mean(xs)
    if n == 1:
        return {"n": 1, "mean": m, "values": xs}
    h = T95.get(n - 1, 1.96) * st.stdev(xs) / math.sqrt(n)
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "values": xs}


def f(c, p=3):
    if not c or not c.get("n"):
        return "n/a"
    if c["n"] == 1:
        return f"{c['mean']:.{p}f} (n=1)"
    return f"{c['mean']:.{p}f} [{c['lo']:.{p}f}, {c['hi']:.{p}f}]"


def usefulness(C, Rr, Rsr, Rdr):
    """Per-round lists of R, R*, R_default (same rounds) -> dict of measures."""
    rounds = [(a, b, c) for a, b, c in zip(Rr, Rsr, Rdr) if None not in (a, b, c)]
    out = {"n_rounds": len(rounds), "C": C,
           "R": ci([a for a, _, _ in rounds]), "R_star": ci([b for _, b, _ in rounds]),
           "R_default": ci([c for _, _, c in rounds]),
           "R_star_over_R": ci([b / a for a, b, _ in rounds]), "tau": ci([C / a for a, _, _ in rounds])}
    for h in HS:
        out[f"U{h}"] = ci([h * b / (C + h * a) for a, b, _ in rounds])
    hs = [C / (c - a) if c > a else None for a, _, c in rounds]
    out["H_star_rounds"] = hs
    out["H_star"] = ci(hs) if all(x is not None for x in hs) else {"n": 0, "never_in_rounds": sum(x is None for x in hs)}
    # H* is reported from the round means; the per-round values explode when R_default and R are close
    gap = ci([c - a for a, _, c in rounds])
    out["R_default_minus_R"] = gap
    if rounds:
        Rm, Rdm = st.mean(a for a, _, _ in rounds), st.mean(c for _, _, c in rounds)
        out["H_star_of_means"] = C / (Rdm - Rm) if Rdm > Rm else None
        signs = {(c - a) > 0 for a, _, c in rounds}
        spans0 = gap.get("n", 0) >= 2 and gap["lo"] <= 0 <= gap["hi"]
        out["H_star_distinguishable"] = len(signs) == 1 and not spans0
    return out


R = {"meta": {"inputs": str(D.relative_to(HERE.parents[1])), "definitions": __doc__.split("Definitions")[1].strip()},
     "cpu": {}, "gpu": {}, "runs": {"cpu": [], "gpu": []}, "excluded": []}

# ================================================================== CPU
slim = json.loads((CD / "cpu_results_slim.json").read_text(encoding="utf-8")) if (CD / "cpu_results_slim.json").exists() else {}
defaults = json.loads((CD / "defaults.json").read_text(encoding="utf-8")) if (CD / "defaults.json").exists() else {}
rec_cpu = json.loads((CD / "recommendation_cpu.json").read_text(encoding="utf-8")) if (CD / "recommendation_cpu.json").exists() else {}
R["meta"]["cpu_defaults_probe"] = defaults
R["meta"]["cpu_recommendation_file"] = rec_cpu
lx_rows = list(csv.DictReader(open(CD / "results" / "launch_exit.csv", newline=""))) if (CD / "results" / "launch_exit.csv").exists() else []
final = {}
for p in (CD / "done").glob("*") if (CD / "done").exists() else []:
    final[p.name] = Path(p.read_text().strip()).name[:-5]
cpu_runs = []
for r in lx_rows:
    key = Path(r["output"]).name[:-5]
    s = slim.get(key, {})
    le = (int(r["t_exit_ns"]) - int(r["t_launch_ns"])) / 1e9
    e2e = (s.get("timings") or {}).get("end_to_end_seconds")
    st_ = s.get("status") or r["status"]
    row = dict(run_id=r["run_id"], attempt=int(r["attempt"]), phase=r["phase"], round=r["round"], backend=r["backend"],
               workers=int(r["workers"]), tasks=int(r["tasks"]), batches=int(r["batches"]), status=st_,
               end_to_end_s=e2e, launch_to_exit_s=le, job_id=r["job_id"], host=r["host"],
               final=final.get(r["run_id"]) == key,
               startup_s=(s.get("timings") or {}).get("entry_to_data_ready_seconds"),
               error=(s.get("error") or "")[-300:] or None)
    cpu_runs.append(row)
    if st_ != "ok":
        R["excluded"].append(dict(platform="cpu", run_id=r["run_id"], attempt=row["attempt"], status=st_,
                                  reason=row["error"] or f"status {st_}, exit {r['exit_code']}"))
R["runs"]["cpu"] = cpu_runs

for b, name in CPU_M.items():
    cal = [x for x in cpu_runs if x["backend"] == b and x["phase"] == "cal"]
    if not cal:
        R["cpu"][b] = {"name": name, "measured": False, "reason": "no calibration runs"}
        continue
    dflt = (defaults.get("harness_default_workers") or {}).get(b)
    cands = sorted({x["workers"] for x in cpu_runs if x["backend"] == b})
    for bound, key in (("end_to_end", "end_to_end_s"), ("launch_to_exit", "launch_to_exit_s")):
        C = sum(x[key] for x in cal if x[key] is not None)
        C_wo = sum(x[key] for x in cal if x[key] is not None and x["workers"] != dflt) if dflt not in (14, 56, 112) else None
        T = defaultdict(lambda: defaultdict(dict))  # T[workers][case][round]
        for x in cpu_runs:
            if x["backend"] == b and x["phase"] == "reuse" and x["status"] == "ok" and x["final"]:
                T[x["workers"]][(x["tasks"], x["batches"])][x["round"]] = x[key]
        rounds = sorted({rr for w in T for c in T[w] for rr in T[w][c]})
        calm = defaultdict(list)
        for x in cal:
            if x["status"] == "ok" and x[key] is not None:
                calm[x["workers"]].append(x[key])
        rec_re = min(calm, key=lambda w: st.mean(calm[w])) if calm else None
        # the recommendation is the one frozen in recommendation_cpu.json before any reuse run (both boundaries)
        rec = (rec_cpu.get("methods", {}).get(b) or {}).get("recommendation_workers", rec_re)
        if rec_re != rec:
            R.setdefault("notes", []).append(f"cpu {b} {bound}: recomputed recommendation {rec_re} differs from the "
                                             f"frozen file ({rec}); the file is used")
        mean ={w: {c: st.mean(T[w][c].values()) for c in CASES if T[w].get(c)} for w in T}
        best = {c: min((w for w in mean if c in mean[w]), key=lambda w: mean[w][c]) for c in CASES
                if any(c in mean[w] for w in mean)}

        def tot(w_of_case, r):
            try:
                return sum(T[w_of_case(c)][c][r] for c in CASES)
            except KeyError:
                return None
        Rr = [tot(lambda c: rec, r) for r in rounds]
        Rsr = [tot(lambda c: best[c], r) for r in rounds]
        Rdr = [tot(lambda c: dflt, r) for r in rounds]
        u = usefulness(C, Rr, Rsr, Rdr)
        u.update(C_without_default=C_wo, recommendation=rec, recommendation_recomputed=rec_re, default_workers=dflt,
                 candidates=cands, recommendation_is_default=rec == dflt,
                 R_per_count={str(w): ci([tot(lambda c, w=w: w, r) for r in rounds]) for w in cands},
                 calibration_mean_s={str(w): st.mean(v) for w, v in sorted(calm.items())},
                 calibration_sessions={str(w): len(v) for w, v in sorted(calm.items())},
                 hindsight_best_per_case={f"N={c[0]},K={c[1]}": best.get(c) for c in CASES},
                 mean_per_candidate_case={str(w): {f"N={c[0]},K={c[1]}": v for c, v in mean[w].items()} for w in sorted(mean)},
                 rounds=rounds)
        R["cpu"].setdefault(b, {"name": name, "measured": True})[bound] = u
    if rec_cpu.get("methods", {}).get(b):
        R["cpu"][b]["recommendation_file_workers"] = rec_cpu["methods"][b]["recommendation_workers"]

# ================================================================== GPU
srows = list(csv.DictReader(open(GD / "run_summary.csv", newline=""))) if (GD / "run_summary.csv").exists() else []
lrows = list(csv.DictReader(open(GD / "launch_exit.csv", newline=""))) if (GD / "launch_exit.csv").exists() else []
rec_gpu = json.loads((GD / "recommendation_gpu.json").read_text(encoding="utf-8")) if (GD / "recommendation_gpu.json").exists() else {}
R["meta"]["gpu_recommendation_file"] = rec_gpu
summ = defaultdict(list)
for r in srows:
    summ[r["run_id"]].append(r)


def steps(rid):
    p = GD / "steps" / f"steps_{rid}.csv"
    if not p.exists():
        return []
    return [dict(idx=int(s["step_idx"]), warm=s["is_warmup"] == "1", ms=float(s["step_ms"]), loss=float(s["loss"]))
            for s in csv.DictReader(open(p, newline=""))]


gpu_runs = []
seen = defaultdict(int)
for L in lrows:
    rid = L["run_id"]
    seen[rid] += 1
    att = seen[rid]
    sr = summ[rid][att - 1] if len(summ[rid]) >= att else (summ[rid][-1] if summ[rid] else {})
    ss = steps(rid) if att == len([x for x in lrows if x["run_id"] == rid]) else []
    le = (int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9
    status = sr.get("status", "X")
    row = dict(run_id=rid, attempt=att, phase=L["phase"], round=L["round"], method=L["method"], gpus=int(L["gpus"]),
               nccl=L["nccl_p2p_level"], status=status, launch_to_exit_s=le, job_id=L["job_id"], host=L["host"],
               failure=sr.get("failure_class") or None, final=att == len([x for x in lrows if x["run_id"] == rid]))
    if ss and status in ("N", "C"):
        meas = [s for s in ss if not s["warm"]]
        tok = int(sr["tokens_per_step"])
        t_meas = sum(s["ms"] for s in meas) / 1e3
        tok_s = tok * len(meas) / t_meas
        overhead = le - sum(s["ms"] for s in ss) / 1e3
        losses = [s["loss"] for s in ss]
        flat = max(abs(x - losses[0]) for x in losses) < LOSS_TOL
        row.update(tok_s=tok_s, step_s=t_meas / len(meas), n_measured=len(meas), overhead_s=overhead,
                   job_node_s=overhead + JOB_TOK / tok_s, loss_first=losses[0], loss_max=max(losses),
                   loss_last=losses[-1], loss_flat=flat, valid=not flat)
        if flat:
            R["excluded"].append(dict(platform="gpu", run_id=rid, attempt=att, status=status,
                                      reason=f"loss does not move (every loss within {LOSS_TOL} of {losses[0]:.4f})"))
    else:
        row.update(valid=False)
        if row["final"] or status not in ("N", "C"):
            R["excluded"].append(dict(platform="gpu", run_id=rid, attempt=att, status=status,
                                      reason=row["failure"] or "no steps recorded"))
    gpu_runs.append(row)
R["runs"]["gpu"] = gpu_runs


def cand_of(x):
    return f"{x['gpus']}g_{x['nccl']}"


for m, name in GPU_M.items():
    cal = [x for x in gpu_runs if x["method"] == m and x["phase"] == "1"]
    if not cal:
        R["gpu"][m] = {"name": name, "measured": False, "reason": "no calibration runs"}
        continue
    C = sum(x["launch_to_exit_s"] for x in cal)
    caltok = {cand_of(x): x["tok_s"] for x in cal if x.get("valid") and x["final"]}
    rec_re = max(caltok, key=caltok.get) if caltok else None
    # the recommendation is the one frozen in recommendation_gpu.json (harness steady tokens/s) before any reuse run
    file_tok = (rec_gpu.get("methods", {}).get(m) or {}).get("calibration_tok_s", {})
    rec = (rec_gpu.get("methods", {}).get(m) or {}).get("recommendation", rec_re)
    if rec_re != rec:
        R.setdefault("notes", []).append(f"gpu {m}: recomputed recommendation {rec_re} differs from the frozen file "
                                         f"({rec}); the file is used")
    J = defaultdict(dict)
    for x in gpu_runs:
        if x["method"] == m and x["phase"] == "2" and x.get("valid") and x["final"]:
            J[cand_of(x)][x["round"]] = x["job_node_s"]
    rounds = sorted({r for c in J for r in J[c]})
    mean = {c: st.mean(v.values()) for c, v in J.items()}
    best = min(mean, key=mean.get) if mean else None
    if rec not in J:
        R["gpu"][m] = {"name": name, "measured": False, "C": C, "recommendation": rec,
                       "reason": "not measured: the recommended candidate has no valid reuse run"}
        continue
    u = usefulness(C, [J.get(rec, {}).get(r) for r in rounds], [J.get(best, {}).get(r) for r in rounds],
                   [J.get("3g_default", {}).get(r) for r in rounds])
    # post hoc reading, not in the hashed prediction: GPU count held fixed, candidates default and direct copies
    fixed = {}
    for n in (2, 3):
        cc = [f"{n}g_default", f"{n}g_SYS"]
        cal_n = [x for x in cal if cand_of(x) in cc]
        tok_n = {c: file_tok[c] for c in cc if c in file_tok}
        if len(cal_n) < 2 or len(tok_n) < 2:
            fixed[f"{n}g"] = {"measured": False, "reason": "a calibration run is missing"}
            continue
        Cn = sum(x["launch_to_exit_s"] for x in cal_n)
        rn = max(tok_n, key=tok_n.get)
        if rn not in J or not all(c in J for c in cc):
            fixed[f"{n}g"] = {"measured": False, "reason": "a candidate has no valid reuse run"}
            continue
        bn = min(cc, key=lambda c: mean[c])
        un = usefulness(Cn, [J[rn].get(r) for r in rounds], [J[bn].get(r) for r in rounds],
                        [J[f"{n}g_default"].get(r) for r in rounds])
        un.update(measured=True, recommendation=rn, hindsight_best=bn, default=f"{n}g_default",
                  recommendation_is_default=rn == f"{n}g_default")
        fixed[f"{n}g"] = un
    fixed["1g"] = {"measured": True, "single_configuration": True, "R": ci(list(J.get("1g_default", {}).values())),
                   "note": "one configuration at 1 GPU: nothing is tested, so U is 1 by definition (not a measurement)"}
    u.update(recommendation=rec, recommendation_recomputed=rec_re, recommendation_is_default=rec == "3g_default",
             fixed_gpu_count=fixed, hindsight_best=best, default="3g_default", calibration_tok_s=caltok,
             calibration_tok_s_file=file_tok,
             calibration_node_s={cand_of(x): x["launch_to_exit_s"] for x in cal},
             job_node_s_per_candidate={c: ci(list(J[c].values())) for c in GPU_C if c in J},
             tok_s_per_candidate={c: ci([x["tok_s"] for x in gpu_runs if x["method"] == m and x["phase"] == "2"
                                         and x.get("valid") and x["final"] and cand_of(x) == c]) for c in GPU_C},
             rounds=rounds, missing_candidates=[c for c in GPU_C if c not in J])
    R["gpu"][m] = {"name": name, "measured": True, **u}
    if rec_gpu.get("methods", {}).get(m):
        R["gpu"][m]["recommendation_file"] = rec_gpu["methods"][m]["recommendation"]
for m in ("jax", "pp"):
    R["gpu"][m] = {"name": {"jax": "JAX", "pp": "Pipeline parallelism"}[m], "measured": False,
                   "reason": "not measured: the Lonestar6 W-large harness (nnopp_tompecs_bench.py) has no such mode, "
                             "and the Lonestar6 JAX and pipeline harnesses have no W-large model"}

# ================================================================== accounting
acc = {"jobs": [], "balance_readings": []}
sp = AD / "sacct.txt"
if sp.exists():
    lines = [l for l in sp.read_text(encoding="utf-8").splitlines() if "|" in l]
    hdr = lines[0].split("|")
    for l in lines[1:]:
        d = dict(zip(hdr, l.split("|")))
        rate = 3 if d.get("Partition") == "gpu-a100-dev" else 1
        nodes = int(d.get("NNodes") or 1)
        d["SU"] = int(d.get("ElapsedRaw") or 0) / 3600 * nodes * rate
        d["SU_rate"] = rate
        acc["jobs"].append(d)
    acc["SU_total"] = sum(j["SU"] for j in acc["jobs"])
for p in sorted(AD.glob("taccinfo_*.txt")) if AD.exists() else []:
    m_ = re.search(r"<account>\s+(\d+)", p.read_text(encoding="utf-8"))
    if m_:
        acc["balance_readings"].append({"file": p.name, "SU": int(m_.group(1))})
R["accounting"] = acc

# ================================================================== prediction beside measurement
cmp_rows = []
for b in CPU_M:
    me, pr = R["cpu"].get(b, {}).get("end_to_end"), PRED["cpu"][PRED_CPU[b]]
    cmp_rows.append(("cpu", b, me, pr))
for m in GPU_M:
    me, pr = R["gpu"].get(m) if R["gpu"].get(m, {}).get("measured") else None, PRED["gpu"][m]
    cmp_rows.append(("gpu", m, me, pr))
R["prediction_comparison"] = []
for plat, k, me, pr in cmp_rows:
    row = {"platform": plat, "method": k}
    for q in ("R", "R_star", "R_default", "tau", "U10", "U100", "U1000"):
        pv = pr["U"][q[1:]] if q.startswith("U") else pr[q]
        mv = (me or {}).get(q, {}).get("mean") if me else None
        row[q] = {"predicted": pv, "measured": mv, "error": (mv - pv) if mv is not None else None}
    row["C"] = {"predicted": pr["C"], "measured": (me or {}).get("C"), "error": ((me or {}).get("C") or 0) - pr["C"] if me else None}
    row["H_star"] = {"predicted": pr["H_star"], "measured": (me or {}).get("H_star_of_means") if me else None}
    row["recommendation"] = {"predicted": pr["recommendation"], "measured": (me or {}).get("recommendation") if me else None}
    R["prediction_comparison"].append(row)

OUT.mkdir(exist_ok=True)
(OUT / f"usefulness_method_{DATE}.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")

# ================================================================== markdown
L = [f"# Usefulness per method, measured (step 2, generated by analyze_usefulness_method.py)", "",
     "Plan: `paper_v2/PLAN_usefulness_per_method_2026-11-21.md`, step 2. Records: "
     "`runs_2026-11/results/lonestar6/usefulness/`. Prediction: `runs_2026-11/lonestar6/prediction_usefulness_2026-11-21.md`. "
     "Intervals are Student-t 95% over the reuse rounds, with C fixed. The paper was not edited.", ""]


def hs_txt(u):
    """H* from the round means. Per-round values are in the json only."""
    if u.get("recommendation_is_default"):
        return "never (the recommendation is the default)"
    hm = u.get("H_star_of_means")
    if hm is None:
        if not u.get("H_star_distinguishable", True):
            return "never (R_default <= R in the mean), not distinguishable from the default"
        return "never (R_default <= R)"
    if not u.get("H_star_distinguishable", True):
        return f"{hm:.2f}, not distinguishable from the default"
    return f"{hm:.2f}"


L += ["## Reading 1 (the plan): per-method usefulness, worker or GPU count is a candidate", "",
      "H* is computed from the round means. \"Not distinguishable from the default\" means R_default - R changes sign "
      "across rounds or its 95% interval contains zero. The recommendation is the one written to the recommendation "
      "file at the end of calibration, before any reuse run.", "",
      "CPU times are the harness complete session (launch to exit as the harness measures it), summed over the four "
      "cases (N=168 and 56 tasks, K=4 and 1 batches). GPU times are node-seconds of one training task of 1,000 steps of "
      "12,288 tokens. C is node-seconds.", "",
      "| Method | Recommendation | Default | C | R | R* | R_default | R*/R | tau | H* | U(10) | U(100) | U(1000) |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for b, name in CPU_M.items():
    u = R["cpu"].get(b, {}).get("end_to_end")
    if not u:
        L.append(f"| {name} (CPU) | not measured | | | | | | | | | | | |")
        continue
    L.append(f"| {name} (CPU) | {u['recommendation']} workers | {u['default_workers']} workers | {u['C']:.1f} | {f(u['R'], 1)} | "
             f"{f(u['R_star'], 1)} | {f(u['R_default'], 1)} | {f(u['R_star_over_R'])} | {f(u['tau'], 2)} | {hs_txt(u)} | "
             f"{f(u['U10'])} | {f(u['U100'])} | {f(u['U1000'])} |")
for m, name in list(GPU_M.items()) + [("jax", "JAX"), ("pp", "Pipeline parallelism")]:
    u = R["gpu"].get(m, {})
    if not u.get("measured"):
        L.append(f"| {name} (GPU) | not measured | | | | | | | | | | | |")
        continue
    L.append(f"| {name} (GPU) | {u['recommendation']} | 3g_default | {u['C']:.1f} | {f(u['R'], 1)} | {f(u['R_star'], 1)} | "
             f"{f(u['R_default'], 1)} | {f(u['R_star_over_R'])} | {f(u['tau'], 2)} | {hs_txt(u)} | {f(u['U10'])} | "
             f"{f(u['U100'])} | {f(u['U1000'])} |")
L += ["", "JAX and pipeline parallelism: " + R["gpu"]["jax"]["reason"] + ".", ""]

L += ["## CPU with the second time boundary (srun launch to exit)", "",
      "| Method | C | R | R* | R_default | U(10) | U(100) | U(1000) | H* |", "|---|---|---|---|---|---|---|---|---|"]
for b, name in CPU_M.items():
    u = R["cpu"].get(b, {}).get("launch_to_exit")
    if u:
        L.append(f"| {name} | {u['C']:.1f} | {f(u['R'], 1)} | {f(u['R_star'], 1)} | {f(u['R_default'], 1)} | {f(u['U10'])} | "
                 f"{f(u['U100'])} | {f(u['U1000'])} | {hs_txt(u)} |")
L.append("")

L += ["## Reading 2: worker or GPU count held fixed (post hoc, not in the hashed prediction)", "",
      "The tables above use reading 1: a candidate is any worker or GPU count of the method, as the plan says. On 11-21 "
      "the author said \"scale is not a configuration\". Under that reading the count is fixed and only the other "
      "settings are candidates. This reading was not in the prediction file; it is computed from the same runs.", "",
      "GPU at a fixed GPU count: the candidates are default settings and direct copies (NCCL_P2P_LEVEL=SYS). C is the "
      "two calibration runs at that count. The recommendation is the higher calibration tokens/s of the two (the "
      "recommendation file's numbers). The default is that count at default settings.", "",
      "| Method | GPUs | Recommendation | Hindsight best | C | R | R* | R_default | R*/R | tau | H* | U(10) | U(100) | U(1000) |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for m, name in GPU_M.items():
    u = R["gpu"].get(m, {})
    if not u.get("measured"):
        L.append(f"| {name} | 2 and 3 | not measured | | | | | | | | | | | |")
        continue
    for n in ("2g", "3g"):
        x = u["fixed_gpu_count"].get(n, {})
        if not x.get("measured"):
            L.append(f"| {name} | {n[0]} | not measured ({x.get('reason')}) | | | | | | | | | | | |")
            continue
        L.append(f"| {name} | {n[0]} | {x['recommendation']} | {x['hindsight_best']} | {x['C']:.1f} | {f(x['R'], 1)} | "
                 f"{f(x['R_star'], 1)} | {f(x['R_default'], 1)} | {f(x['R_star_over_R'])} | {f(x['tau'], 2)} | {hs_txt(x)} | "
                 f"{f(x['U10'])} | {f(x['U100'])} | {f(x['U1000'])} |")
L += ["", "At 1 GPU each method has one configuration, so nothing is tested and U is 1 by definition. That is not a "
      "measured result. Its task time is below.", "",
      "| Method | 1 GPU task node-s |", "|---|---|"]
for m, name in GPU_M.items():
    u = R["gpu"].get(m, {})
    if u.get("measured"):
        L.append(f"| {name} | {f(u['fixed_gpu_count']['1g']['R'], 1)} |")
L += ["", "CPU at a fixed worker count: each library has one configuration at each count in these runs, so nothing is "
      "tested and U is 1 by definition (not a measured result). The table gives R at each count: the complete-session "
      "time summed over the four cases, mean and 95% interval over the 3 rounds.", "",
      "| Method | 14 workers | 56 workers | 112 workers | 128 workers (default) |", "|---|---|---|---|---|"]
for b, name in CPU_M.items():
    u = R["cpu"].get(b, {}).get("end_to_end")
    if u:
        L.append(f"| {name} | " + " | ".join(f(u["R_per_count"].get(str(w)), 1) for w in (14, 56, 112, 128)) + " |")
L.append("")
if R.get("notes"):
    L += ["Notes: " + "; ".join(R["notes"]) + ".", ""]

L += ["## Prediction beside measurement", "",
      "| Method | Recommendation (pred / meas) | C (pred / meas) | R (pred / meas) | R* (pred / meas) | R_default (pred / meas) | tau (pred / meas) | H* (pred / meas) | U(10) (pred / meas) | U(100) (pred / meas) | U(1000) (pred / meas) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]


def pm(d, p=1):
    a, b = d["predicted"], d["measured"]
    fa = "never" if a is None else (f"{a:.{p}f}" if isinstance(a, float) else str(a))
    fb = "n/a" if b is None else (f"{b:.{p}f}" if isinstance(b, float) else str(b))
    return f"{fa} / {fb}"


for row in R["prediction_comparison"]:
    nm = CPU_M.get(row["method"]) or GPU_M.get(row["method"])
    hsd = row["H_star"]
    hsm = "never" if hsd["measured"] is None else f"{hsd['measured']:.2f}"
    hsp = "never" if hsd["predicted"] is None else f"{hsd['predicted']:.2f}"
    L.append(f"| {nm} | {pm(row['recommendation'])} | {pm(row['C'])} | {pm(row['R'])} | {pm(row['R_star'])} | "
             f"{pm(row['R_default'])} | {pm(row['tau'], 2)} | {hsp} / {hsm} | {pm(row['U10'], 3)} | {pm(row['U100'], 3)} | "
             f"{pm(row['U1000'], 3)} |")
L += ["", "The CPU prediction used the older campaign's session times and the 112-worker values for the default; "
      "the GPU prediction had no 2-GPU data (see the prediction file).", ""]

L += ["## CPU candidates: mean complete-session time per case (s)", ""]
for b, name in CPU_M.items():
    u = R["cpu"].get(b, {}).get("end_to_end")
    if not u:
        continue
    L += [f"{name}: calibration (N=112, K=3) means {', '.join(f'{w}: {v:.2f} s' for w, v in u['calibration_mean_s'].items())}; "
          f"sessions {u['calibration_sessions']}; recommendation {u['recommendation']} workers "
          f"(file: {R['cpu'][b].get('recommendation_file_workers')}). Hindsight best per case: {u['hindsight_best_per_case']}.", "",
          "| Workers | " + " | ".join(f"N={c[0]},K={c[1]}" for c in CASES) + " |", "|---|" + "---|" * len(CASES)]
    for w, row in u["mean_per_candidate_case"].items():
        L.append(f"| {w} | " + " | ".join(f"{row.get(f'N={c[0]},K={c[1]}', float('nan')):.2f}" for c in CASES) + " |")
    L.append("")
L += ["CPU R, R* and R_default per round (s), with the node each method's reuse runs of that round ran on:", "",
      "| Method | Round | Node(s) | R | R* | R_default |", "|---|---|---|---|---|---|"]
for b, name in CPU_M.items():
    u = R["cpu"].get(b, {}).get("end_to_end")
    if not u:
        continue
    for i, rr in enumerate(u["rounds"]):
        hosts = sorted({x["host"].split(".")[0] for x in cpu_runs if x["backend"] == b and x["phase"] == "reuse"
                        and x["round"] == rr})
        vals = [u[q].get("values", [None] * 3)[i] if i < len(u[q].get("values", [])) else None
                for q in ("R", "R_star", "R_default")]
        L.append(f"| {name} | {rr} | {', '.join(hosts)} | " + " | ".join("n/a" if v is None else f"{v:.1f}" for v in vals) + " |")
L.append("")
if defaults:
    L += ["CPU defaults probed on the compute node: " + json.dumps({k: defaults.get(k) for k in (
        "host", "os_cpu_count", "affinity", "joblib_loky_effective_n_jobs", "joblib_threading_effective_n_jobs",
        "dask_localcluster_n_workers", "dask_localcluster_threads_per_worker", "dask_localcluster_total_threads",
        "ray_init_cluster_cpus", "harness_default_workers")}) + ". " + (defaults.get("dask_note") or ""), ""]

L += ["## GPU candidates: one training task (node-s) and tokens/s", "",
      "| Method | Candidate | Calibration tok/s | Calibration node-s | Task node-s (reuse) | Tokens/s (reuse) |", "|---|---|---|---|---|---|"]
for m, name in GPU_M.items():
    u = R["gpu"].get(m, {})
    if not u.get("measured"):
        continue
    for c in GPU_C:
        L.append(f"| {name} | {c} | {u['calibration_tok_s'].get(c, float('nan')):.0f} | {u['calibration_node_s'].get(c, float('nan')):.1f} | "
                 f"{f(u['job_node_s_per_candidate'].get(c), 1)} | {f(u['tok_s_per_candidate'].get(c), 0)} |")
L.append("")

L += ["## Excluded runs", ""]
if R["excluded"]:
    L += ["| Platform | Run | Attempt | Status | Reason |", "|---|---|---|---|---|"]
    for e in R["excluded"]:
        L.append(f"| {e['platform']} | {e['run_id']} | {e['attempt']} | {e['status']} | {str(e['reason']).replace('|', '/')[:200]} |")
else:
    L.append("None.")
L.append("")

L += ["## Jobs and charge", ""]
if acc["jobs"]:
    L += ["Start and End are sacct times in US Central (UTC-6).", "",
          "| Job | Queue | Node | Start | End | Elapsed | SU per node-hour | SU | State |", "|---|---|---|---|---|---|---|---|---|"]
    for j in acc["jobs"]:
        L.append(f"| {j.get('JobID')} | {j.get('Partition')} | {j.get('NodeList')} | {j.get('Start')} | {j.get('End')} | "
                 f"{j.get('Elapsed')} | {j['SU_rate']} | {j['SU']:.2f} | {j.get('State')} |")
    L.append(f"\nTotal charge, computed (elapsed x nodes x the plan's rates of 1 and 3 SU per node-hour, not read from "
             f"TACC): {acc['SU_total']:.2f} SU.")
L += ["Balance readings (taccinfo, project <account>): before step 2, 2,982 SU at 2026-11-22 00:53 UTC "
      "(usefulness_progress.md); " + "; ".join(f"{b['file']}: {b['SU']:,} SU" for b in acc["balance_readings"]) + ". "
      "taccinfo covers the whole project, so the drop can include jobs outside this campaign.", ""]

L += ["## Per-run record", "", "### CPU", "",
      "| Run | Attempt | Phase | Round | Library | Workers | Tasks | Batches | Status | Complete session s | Launch to exit s | Start-up s | Job | Host | Final |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for x in cpu_runs:
    L.append(f"| {x['run_id']} | {x['attempt']} | {x['phase']} | {x['round']} | {x['backend']} | {x['workers']} | {x['tasks']} | "
             f"{x['batches']} | {x['status']} | {x['end_to_end_s'] if x['end_to_end_s'] is None else round(x['end_to_end_s'], 2)} | "
             f"{x['launch_to_exit_s']:.2f} | {'' if x['startup_s'] is None else round(x['startup_s'], 2)} | {x['job_id']} | {x['host']} | {x['final']} |")
L += ["", "### GPU", "",
      "| Run | Attempt | Phase | Round | Method | GPUs | NCCL_P2P_LEVEL | Status | Launch to exit s | Overhead s | Tokens/s | Step s | Task node-s | Loss first / max / last | Valid | Job | Host |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for x in gpu_runs:
    loss = f"{x['loss_first']:.3f} / {x['loss_max']:.3f} / {x['loss_last']:.3f}" if "loss_first" in x else (x.get("failure") or "")
    L.append(f"| {x['run_id']} | {x['attempt']} | {x['phase']} | {x['round']} | {x['method']} | {x['gpus']} | {x['nccl']} | {x['status']} | "
             f"{x['launch_to_exit_s']:.1f} | {x.get('overhead_s', float('nan')):.1f} | {x.get('tok_s', float('nan')):.0f} | "
             f"{x.get('step_s', float('nan')):.4f} | {x.get('job_node_s', float('nan')):.1f} | {loss} | {x.get('valid')} | {x['job_id']} | {x['host']} |")
L.append("")
(OUT / f"usefulness_method_{DATE}.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:40]))
