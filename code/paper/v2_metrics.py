"""Compute the bounded measures and write the tables and figures.

Every value is computed here from ../analysis/*.csv (built from the archives by analysis/scripts/run_all.py) and,
for the CPU trace totals, from the CPU study's evidence table policy_case_summary.csv. Nothing is typed by hand.

Measures (all in [0, 1], 1 = ideal):
  E_I(P)     strong-scaling efficiency on interval I (steady-state or session)
  rho(P)     lifecycle retention = E_session(P) / E_steady(P)
  S_log      mean efficiency per doubling: trapezoid integral of E over u = log2(P/P0), divided by log2(Pmax/P0);
             a point whose time does not improve on every smaller scale is set to 0 (no reward for over-provisioning)
  beta       OLS slope of E against log2(P) (diagnostic, efficiency change per doubling)
  Cov        coverage interval [native share, completed share] per solution, averaged over platforms tried (no midpoint:
             the range is reported as is, so no outcome is given a score)
  Cons       clock-free consistency = mean efficiency / best efficiency across platforms at a declared scale factor
  U(pi;H)    usefulness = H R* / (C + H R_pi) = (R*/R_pi) * H/(H + tau), tau = C/R_pi
  PPSE       = S_P / PIR_P, which equals e_1/e_P (energy per unit of work) in weak scaling
  eta_work   processor-time efficiency = CPU-s(serial) / CPU-s(P)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ANALYSIS = HERE.parent / "data" / "derived"
CPU_EVID = (HERE.parent / "data" / "earlier_campaigns" / "raw" / "cpu_study" / "revision_r1" / "revision"
            / "evidence_tables" / "original_primary" / "policy_case_summary.csv")
GEN = HERE.parent / "paper_values" / "generated"
FIG = HERE.parent / "paper_values" / "figures"
GEN.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

LS6 = "Lonestar6 (AMD EPYC 7763)"
SPR = "Stampede3 SPR (Xeon Max 9480)"
PL = {LS6: "Lonestar6", SPR: "Stampede3"}
BK = ["loky", "threading", "dask", "ray"]
BL = {"loky": "Loky", "threading": "Threading", "dask": "Dask", "ray": "Ray"}
COLOR = {"loky": "#0072B2", "threading": "#E69F00", "dask": "#009E73", "ray": "#CC79A7"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman"], "mathtext.fontset": "stix"})


def load(p):
    with Path(p).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


cpu = load(ANALYSIS / "cpu_metrics.csv")
perf = load(ANALYSIS / "gpu_performance.csv")
supp = load(ANALYSIS / "gpu_support_states.csv")
energy = load(ANALYSIS / "gpu_energy.csv")
pcs = load(CPU_EVID)
N = {"sources": {p.name: sha(p) for p in [ANALYSIS / "cpu_metrics.csv", ANALYSIS / "gpu_performance.csv",
                                          ANALYSIS / "gpu_support_states.csv", ANALYSIS / "gpu_energy.csv", CPU_EVID]}}


def f2(x):
    return f"{x:.2f}"


def ss(plat, b, P, bd, case="N=168,K=4"):
    for r in cpu:
        if (r["row_type"] == "strong_scaling" and r["platform"] == plat and r["backend"] == b and int(r["P"]) == P
                and r["boundary"] == bd and r["case"] == case):
            return r
    raise KeyError((plat, b, P, bd, case))


def ols_slope(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


# credit rule for S_log: "running_max" credits each scale with the best performance reached at it
# or at any smaller scale (monotone and continuous in every measured value; a scale slower than a smaller one adds
# nothing); "no_credit" is the earlier rule that set such a scale to 0
SLOG_RULE = "no_credit"


def s_log(points, better):
    """points: list of (P, E, perf) sorted by P, where perf is a quantity to improve ('better' = 'lower' time or
    'higher' throughput). Under the running-maximum rule a point that does not improve on every smaller scale is
    credited with the best smaller scale's performance; under the no-credit rule it gets E = 0."""
    pts = sorted(points)
    gated = []
    best = None
    for P, E, q in pts:
        ok = best is None or (q < best if better == "lower" else q > best)
        if ok:
            gated.append((P, E))
        elif SLOG_RULE == "running_max":
            gated.append((P, E * (q / best if better == "lower" else best / q)))
        else:
            gated.append((P, 0.0))
        if best is None or (q < best if better == "lower" else q > best):
            best = q
    P0, PM = gated[0][0], gated[-1][0]
    area = 0.0
    for (pa, ea), (pb, eb) in zip(gated, gated[1:]):
        area += 0.5 * (ea + eb) * math.log2(pb / pa)
    return area / math.log2(PM / P0), gated


# ======================================================= 1. performance: efficiency on two intervals and retention
N["cpu"] = {}
rows_perf = []
for plat in (LS6, SPR):
    for b in BK:
        rs, rc = ss(plat, b, 112, "resident"), ss(plat, b, 112, "complete")
        d = dict(T_ss=float(rs["TP_s"]), T_sess=float(rc["TP_s"]), E_ss=float(rs["efficiency"]),
                 E_sess=float(rc["efficiency"]))
        d["rho"] = d["E_sess"] / d["E_ss"]
        N["cpu"][f"{PL[plat]}_{b}_112"] = d
        for P in (14, 56):
            a, c = ss(plat, b, P, "resident"), ss(plat, b, P, "complete")
            N["cpu"][f"{PL[plat]}_{b}_{P}"] = dict(T_ss=float(a["TP_s"]), T_sess=float(c["TP_s"]),
                                                    E_ss=float(a["efficiency"]), E_sess=float(c["efficiency"]),
                                                    rho=float(c["efficiency"]) / float(a["efficiency"]))
    N["cpu"][f"{PL[plat]}_serial"] = dict(T_ss=float(ss(plat, "loky", 112, "resident")["T1_s"]),
                                           T_sess=float(ss(plat, "loky", 112, "complete")["T1_s"]))


def rank(vals, k):
    return sorted(vals, key=lambda x: vals[x]).index(k) + 1


L = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table}[t]", "\\centering",
     "\\caption{CPU libraries at 112 workers: steady-state time per batch and complete-session time.}",
     "\\label{tab:cpu-perf}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.2pt}", "\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
     " & & \\multicolumn{2}{c}{$\\Tss$} & \\multicolumn{2}{c}{$\\Tses$} & & & \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "Platform & Library & s & Rank & s & Rank & $E_{\\mathrm{ss}}$ & $E_{\\mathrm{sess}}$ & $\\rho$ \\\\", "\\midrule"]
for plat in (LS6, SPR):
    tss = {b: N["cpu"][f"{PL[plat]}_{b}_112"]["T_ss"] for b in BK}
    tse = {b: N["cpu"][f"{PL[plat]}_{b}_112"]["T_sess"] for b in BK}
    for i, b in enumerate(BK):
        d = N["cpu"][f"{PL[plat]}_{b}_112"]
        L.append(f"{PL[plat] if i == 0 else ''} & {BL[b]} & {f2(d['T_ss'])} & {rank(tss, b)} & {f2(d['T_sess'])} & "
                 f"{rank(tse, b)} & {f2(d['E_ss'])} & {f2(d['E_sess'])} & {f2(d['rho'])} \\\\")
    sr = N["cpu"][f"{PL[plat]}_serial"]
    L.append(f" & Serial & {f2(sr['T_ss'])} & -- & {f2(sr['T_sess'])} & -- & 1.00 & 1.00 & 1.00 \\\\")
    if plat == LS6:
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(GEN / "tab_cpu_perf.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# time outside the batches
for plat in (LS6, SPR):
    for b in BK:
        c = float(ss(plat, b, 112, "complete")["TP_s"])
        bt = float(ss(plat, b, 112, "batches")["TP_s"])
        N["cpu"][f"{PL[plat]}_{b}_112"]["outside_batches"] = c - bt

# ======================================================= 2. scalability: S_log and beta
N["scal_cpu"] = {}
for case in ("N=168,K=4", "N=56,K=4"):
    for plat in (LS6, SPR):
        for b in BK:
            for bd in ("resident", "complete"):
                T1 = float(ss(plat, b, 14, bd, case)["T1_s"])
                pts = [(1, 1.0, T1)] + [(P, float(ss(plat, b, P, bd, case)["efficiency"]),
                                         float(ss(plat, b, P, bd, case)["TP_s"])) for P in (14, 56, 112)]
                S, gated = s_log(pts, "lower")
                beta = ols_slope([math.log2(p) for p, _, _ in pts[1:]], [e for _, e, _ in pts[1:]])
                N["scal_cpu"][f"{case}|{PL[plat]}|{b}|{bd}"] = dict(S_log=S, beta=beta,
                                                                    gated=[p for (p, e), (_, e0, _) in zip(gated, pts) if e != e0])

lanes = ["Stampede3 H100", "Rented H100 SXM (1 node)", "Rented H100 SXM (2 nodes)", "Stampede3 PVC (native XCCL)",
         "Stampede3 PVC (socket fallback)", "Lonestar6 A100",
         "Rented H100 SXM TP (1 node)", "Rented H100 SXM TP (2 nodes)", "Stampede3 H100 TP",
         "Rented H100 SXM PP (1 node)", "Rented H100 SXM PP (2 nodes)", "Stampede3 H100 PP (microbatched)",
         "Lonestar6 A100 PP (microbatched)"]
# method of each lane; TP is weak scaling from 1 GPU, PP strong scaling from its smallest scale, 2 stages
METHOD = {l: ("TP" if "TP" in l.split() else "PP" if "PP" in l.split() else "DDP") for l in lanes}
SHORT = {"Stampede3 H100": "Stampede3 H100", "Rented H100 SXM (1 node)": "DeepSpeed H100, 1 node",
         "Rented H100 SXM (2 nodes)": "DeepSpeed H100, 2 nodes", "Stampede3 PVC (native XCCL)": "Stampede3 PVC",
         "Stampede3 PVC (socket fallback)": "Stampede3 PVC, socket fallback", "Lonestar6 A100": "Lonestar6 A100",
         "Rented H100 SXM TP (1 node)": "DeepSpeed H100, 1 node", "Rented H100 SXM TP (2 nodes)": "DeepSpeed H100, 2 nodes",
         "Rented H100 SXM PP (1 node)": "DeepSpeed H100, 1 node",
         "Rented H100 SXM PP (2 nodes)": "DeepSpeed H100, 2 nodes",
         "Stampede3 H100 TP": "Stampede3 H100", "Stampede3 H100 PP (microbatched)": "Stampede3 H100, microbatched",
         "Lonestar6 A100 PP (microbatched)": "Lonestar6 A100, microbatched"}
weak, weak_hi = {}, {}
for r in perf:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency") and r["estimator"] == "uniform" and r["platform"] in lanes:
        weak.setdefault(r["platform"], {})[int(float(r["scale_factor"]))] = float(r["value"])
        weak_hi.setdefault(r["platform"], {})[int(float(r["scale_factor"]))] = float(r["ci_high"])
# the 16-GPU point of the two-node DeepSpeed pipeline ladder ran 8 stages x 2 data-parallel copies with a global batch of
# 16 (pp_schedule.json effective_data_parallel_degree 2; the model has 8 layer specs), not 16 stages of the fixed batch
# of 8, so it is not a point of this strong-scaling ladder; its runs still count in coverage
for _d in (weak, weak_hi):
    _d.get("Rented H100 SXM PP (2 nodes)", {}).pop(8, None)
# Stampede3 microbatched pipeline: the metered October 2026 ladder (2, 4, 8 stages) replaces the earlier unmetered
# 2/4-stage ladder, so its efficiency, S_log, session and energy values all come from one run set
_extp = ANALYSIS / "gpu_ext2610.csv"
if _extp.exists():
    _pm = {int(float(r["scale_factor"])): r for r in load(_extp) if r["row_type"] == "strong_efficiency"
           and r["lane"] == "Stampede3 H100 PP (microbatched, metered)"}
    if _pm:
        weak["Stampede3 H100 PP (microbatched)"] = {k: float(r["value"]) for k, r in _pm.items()}
        weak_hi["Stampede3 H100 PP (microbatched)"] = {k: float(r["ci_high"]) for k, r in _pm.items()}
    # Lonestar6 A100 microbatched pipeline (two stages on one node, four over two nodes, every node metered)
    _pl = {int(float(r["scale_factor"])): r for r in load(_extp) if r["row_type"] == "strong_efficiency"
           and r["lane"] == "Lonestar6 A100 PP (microbatched, metered)"}
    weak["Lonestar6 A100 PP (microbatched)"] = {k: float(r["value"]) for k, r in _pl.items()}
    weak_hi["Lonestar6 A100 PP (microbatched)"] = {k: float(r["ci_high"]) for k, r in _pl.items()}
thr = {}
for r in perf:
    if r["row_type"] == "throughput" and r["estimator"] == "uniform" and r["metric"] == "total_throughput":
        thr.setdefault(r["platform"], {})[int(r["ranks"])] = float(r["value"])
N["scal_gpu"] = {}
for lane in lanes:
    ks = sorted(weak[lane])
    pts = [(1, 1.0, None)] + [(k, weak[lane][k], None) for k in ks]
    # weak scaling: total throughput must rise with scale; the efficiency curve itself is used for the integral.
    pts = [(k, e, k * e) for k, e, _ in pts]  # k*E is throughput relative to the smallest unit
    S, _ = s_log(pts, "higher")
    beta = ols_slope([math.log2(k) for k, _, _ in pts], [e for _, e, _ in pts])
    N["scal_gpu"][lane] = dict(S_log=S, beta=beta, kmax=max(ks), E=weak[lane])
    # noise check: a scale keeps its credit if the upper end of its 95% interval adds throughput; and no rule at all
    best, ci_pts, raw_pts = 0.0, [], []
    for k, e, q in pts:
        hi = weak_hi[lane].get(k, e) if k > 1 else e
        if SLOG_RULE == "running_max":
            ci_pts.append((k, max(best, q) / k))
        else:
            ci_pts.append((k, e if k * hi > best else 0.0))
        raw_pts.append((k, e))
        best = max(best, q)
    integ = lambda g: sum(0.5 * (a + b) * math.log2(pb / pa) for (pa, a), (pb, b) in zip(g, g[1:])) / math.log2(g[-1][0] / g[0][0])
    # GPU ladders have 95% intervals, so the no-credit rule uses the upper end: noise alone never removes credit
    N["scal_gpu"][lane].update(S_log_mean_rule=S, S_log=integ(ci_pts), S_log_no_rule=integ(raw_pts))

# scaling exponent alpha = log2(X_M / X_0) / u_M: doublings of throughput (or of speed, in strong scaling) per doubling
# of processors from the smallest to the largest scale; 1 for linear scaling, 0 when the added processors add nothing,
# and the same on every ladder length when throughput grows as a power of the processor count
def alpha(kmax, e_max):
    return math.log2(kmax * e_max) / math.log2(kmax)


N["alpha"] = {}
for b in BK:
    for bd in ("resident", "complete"):
        N["alpha"][f"Lonestar6|{b}|{bd}"] = alpha(112, float(ss(LS6, b, 112, bd)["efficiency"]))
for lane in lanes:
    km = max(N["scal_gpu"][lane]["E"])
    N["alpha"][lane] = alpha(km, N["scal_gpu"][lane]["E"][km])
# Karp-Flatt serial fraction e(P) = (1/S - 1/P) / (1 - 1/P), S = P E, on the CPU ladders; and steady-state efficiency
# at 112 workers against the ceiling of 168 / (2 * 112) = 0.75 that the task count sets
N["karp_flatt"] = {}
for b in BK:
    for bd in ("resident", "complete"):
        kf = {}
        for P in (14, 56, 112):
            S = P * float(ss(LS6, b, P, bd)["efficiency"])
            kf[P] = (1 / S - 1 / P) / (1 - 1 / P)
        N["karp_flatt"][f"Lonestar6|{b}|{bd}"] = kf
N["granularity"] = {b: float(ss(LS6, b, 112, "resident")["efficiency"]) / 0.75 for b in BK}

GRP = {"Stampede3 H100": "Data parallelism, weak scaling", "Rented H100 SXM TP (1 node)": "Tensor parallelism, weak scaling",
       "Rented H100 SXM PP (1 node)": "Pipeline parallelism, strong scaling"}
L = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table}[t]", "\\centering",
     "\\caption{Scalability of the CPU libraries and of the GPU training methods.}",
     "\\label{tab:scal}", "\\footnotesize", "\\setlength{\\tabcolsep}{1.5pt}", "\\begin{tabular}{@{}lllrrr@{}}", "\\toprule",
     "\\multicolumn{2}{@{}l}{Solution and platform} & $E$ at three scales & $S_{\\log}$ & $\\alpha$ & $\\beta$ \\\\", "\\midrule",
     "\\multicolumn{6}{@{}l}{\\emph{CPU libraries on Lonestar6, strong scaling}} \\\\"]
for b in BK:
    for bd, lab in (("resident", "steady state"), ("complete", "complete session")):
        d = N["scal_cpu"][f"N=168,K=4|Lonestar6|{b}|{bd}"]
        es = ", ".join(f2(float(ss(LS6, b, P, bd)["efficiency"])) for P in (14, 56, 112))
        L.append(f"{BL[b] if bd == 'resident' else ''} & {lab} & {es} & {f2(d['S_log'])} & "
                 f"{f2(N['alpha'][f'Lonestar6|{b}|{bd}'])} & ${d['beta']:.2f}$ \\\\")
for lane in lanes:
    d = N["scal_gpu"][lane]
    best, cells = 1.0, []
    for k in (2, 4, 8):
        if k in d["E"]:
            e = d["E"][k]
            below = (k * e < best) if SLOG_RULE == "running_max" else (k * weak_hi[lane][k] <= best)
            cells.append(f2(e) + ("*" if below else ""))
            best = max(best, k * e)
        else:
            cells.append("--")
    if lane in GRP:
        L += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{GRP[lane]}}}}} \\\\"]
    L.append(f"\\multicolumn{{2}}{{@{{}}l}}{{{SHORT[lane]}}} & {', '.join(cells)} & {f2(d['S_log'])} & {f2(N['alpha'][lane])} & "
             f"${d['beta']:.2f}$ \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      r"\par\vspace{3pt}\footnotesize\raggedright CPU efficiencies are at 14, 56 and 112 workers, GPU efficiencies at 2, 4 and 8 times the smallest unit (two stages for pipeline parallelism). An asterisk marks a scale that gave no gain in throughput over a smaller scale; $S_{\log}$ efficiency recorded as 0.",
      "\\end{table}"]
(GEN / "tab_scal.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# ======================================================= 3. portability: coverage interval, clock-free consistency
summ = {(r["framework"], r["platform"]): r for r in supp if r["row_type"] == "summary"}
FR = ["DDP", "TP", "PP", "FSDP2", "Megatron Core", "JAX"]
FRL = {"DDP": "DDP", "TP": "Tensor parallel (MLP split)", "PP": "Pipeline parallel", "FSDP2": "FSDP2",
       "Megatron Core": "Megatron Core", "JAX": "JAX"}
import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from oct2026_outcomes import merge, oct2026_outcomes  # noqa: E402

# coverage per platform from every multi-GPU run: the archived outcome counts plus the October 2026 runs
# (scripts/oct2026_outcomes.py), merged on the platform name
_oct = oct2026_outcomes(ANALYSIS)
N["port"] = {}
for fr in FR:
    states = {}
    for (f, p), r in summ.items():
        if f == fr and int(r["total"]) > 0:
            states[p] = json.loads(r["multi_rank_states"] or r["states"])
    for (m, p), st in _oct.items():
        if m == fr:
            states[p] = merge(states.get(p), st)
    nat, fun, plats = [], [], []
    for p, st in states.items():
        # runs our harness ran without training are a harness error, counted under the result check, not coverage
        tot = sum(v for k, v in st.items() if k != "completed, did not train")
        if tot == 0:
            continue
        n_nat = st.get("native", 0)
        n_fun = n_nat + st.get("native after site configuration change", 0) + st.get("fallback path", 0)
        nat.append(n_nat / tot)
        fun.append(n_fun / tot)
        plats.append(p)
    N["port"][fr] = dict(cov_native=sum(nat) / len(nat), cov_completed=sum(fun) / len(fun), platforms=plats,
                         per_platform={p: [a_, b_] for p, a_, b_ in zip(plats, nat, fun)},
                         oct2026_runs={p: st for (m, p), st in _oct.items() if m == fr})
_ext_runs = {}
for (m, p), st in _oct.items():
    _ext_runs[m] = _ext_runs.get(m, 0) + sum(st.values())

# clock-free consistency at x4 (one node on every per-GPU platform) and at x8 under two rented placements
# Lonestar6 counts too: every platform is compared at four times its own smallest unit, as for FSDP2 and JAX
g4 = [weak["Stampede3 H100"][4], weak["Rented H100 SXM (1 node)"][4], weak["Stampede3 PVC (native XCCL)"][4],
      weak["Lonestar6 A100"][4]]
g8a = [weak["Stampede3 H100"][8], weak["Rented H100 SXM (1 node)"][8], weak["Stampede3 PVC (native XCCL)"][8]]
g8b = [weak["Stampede3 H100"][8], weak["Rented H100 SXM (2 nodes)"][8], weak["Stampede3 PVC (native XCCL)"][8]]
cons = lambda v: (sum(v) / len(v)) / max(v)
N["cons_gpu"] = dict(x4=cons(g4), x8_rented_one_node=cons(g8a), x8_rented_two_nodes=cons(g8b))
raw4 = [thr["Stampede3 H100"][4] / 4, thr["Rented H100 SXM (1 node)"][4] / 4, thr["Stampede3 PVC (native XCCL)"][4] / 4,
        thr["Lonestar6 A100"][12] / 12]
N["cons_gpu"]["x4_raw_throughput_v1"] = cons(raw4)
N["cons_cpu"] = {}
for r in cpu:
    if r["row_type"] == "consistency" and r["case"] == "N=168,K=4":
        N["cons_cpu"][f"{r['backend']}|{r['boundary']}"] = dict(raw=float(r["consistency"]),
                                                               clockfree=float(r["consistency_speedup_normalized"]))

# coverage per configuration (solution, platform, GPUs, nodes), best state reached, from round7_reanalysis.py
_r7p = ANALYSIS / "round7.json"
CFG_SHARES = (json.loads(_r7p.read_text(encoding="utf-8"))["items"]["2_coverage_per_configuration"]["shares_multi_gpu"]
              if _r7p.exists() else {})
N["port_configs"] = CFG_SHARES
L = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table}[t]", "\\centering",
     "\\caption{How often each GPU training method ran as intended, per run and per configuration.}",
     "\\label{tab:coverage}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcrrrr@{}}", "\\toprule",
     " & & \\multicolumn{2}{c}{Per run} & \\multicolumn{2}{c}{Per configuration} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "Solution & Platforms & Native & Completed & Native & Completed \\\\", "\\midrule"]
for fr in FR:
    d = N["port"][fr]
    c_ = CFG_SHARES.get(fr, {})
    L.append(f"{ {'TP': 'TP (MLP split)', 'PP': 'Pipeline par.'}.get(fr, FRL[fr])} & {len(d['platforms'])} & {f2(d['cov_native'])} & {f2(d['cov_completed'])} & "
             f"{f2(c_['native_share']) if c_ else '--'} & {f2(c_['completed_share']) if c_ else '--'} \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      "\\end{table}"]
(GEN / "tab_coverage.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# ======================================================= 5. usefulness: tau, H*, U(pi; H)
R = {}
for r in pcs:
    R[(r["system"], r["policy"])] = R.get((r["system"], r["policy"]), 0.0) + float(r["mean_seconds_equal_cohorts"])
cost = {}
for r in cpu:
    if r["row_type"] == "calibration_cost" and r.get("policy_file_name"):
        cost[(r["platform"], r["policy_file_name"])] = float(r["profile_node_s"])
SYS = {LS6: "ls6", SPR: "stampede3"}
POL = [("fixed", "Default: fixed Loky, 14 workers"), ("fresh", "One-case rule"), ("steady", "Steady-state rule"),
       ("phase", "Full-model rule")]
N["use"] = {}
for plat in (LS6, SPR):
    Rs = {p: R[(SYS[plat], p)] for p, _ in POL}
    # reference: best fixed candidate configuration per test case in hindsight (serial or any library at 14/56/112
    # workers, complete-session time). It depends only on the measured candidates, never on which rules are compared.
    oracle = 0.0
    for case in ("N=56,K=1", "N=56,K=4", "N=168,K=1", "N=168,K=4"):
        cand = [float(r["TP_s"]) for r in cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
                and r["boundary"] == "complete" and r["case"] == case]
        cand += [float(r["T1_s"]) for r in cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
                 and r["boundary"] == "complete" and r["case"] == case][:1]
        oracle += min(cand)
    N.setdefault("use_reference", {})[PL[plat]] = dict(hindsight_best=oracle, best_rule=min(Rs.values()))
    Rstar = min(oracle, min(Rs.values()))  # equal on both platforms; min() guards estimator rounding
    for p, lab in POL:
        C = 0.0 if p == "fixed" else cost[(plat, p)]
        tau = C / Rs[p]
        U = {H: H * Rstar / (C + H * Rs[p]) for H in (10, 100, 1000)}
        Hstar = None if p == "fixed" else C / (Rs["fixed"] - Rs[p])
        N["use"][f"{PL[plat]}|{p}"] = dict(label=lab, R=Rs[p], C=C, tau=tau, U=U, Hstar=Hstar, Rstar=Rstar)

L = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table}[t]", "\\centering",
     "\\caption{Usefulness of four ways to choose a CPU configuration.}",
     "\\label{tab:use}", "\\small", "\\setlength{\\tabcolsep}{2.4pt}", "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
     "Rule & $C$ & $R$ & $\\tau$ & $H^{*}$ & $U_{10}$ & $U_{100}$ & $U_{1000}$ \\\\", "\\midrule"]
for p, lab in POL:
    d = N["use"][f"Lonestar6|{p}"]
    hs = "--" if d["Hstar"] is None else f"{d['Hstar']:.0f}"
    L.append(f"{lab.replace('Default: fixed Loky, 14 workers', 'Default (Loky, 14)')} & {d['C']:,.0f} & {d['R']:.1f} & {d['tau']:.1f} & {hs} & {f2(d['U'][10])} & {f2(d['U'][100])} & {f2(d['U'][1000])} \\\\".replace(",", "{,}"))
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(GEN / "tab_use.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# drawn at the printed column width (3.49 in) and saved uncropped, so font sizes are printed sizes
fig, ax = plt.subplots(figsize=(3.49, 2.42), layout="constrained")
UC = {"fixed": ("#666666", "--"), "fresh": ("#0072B2", "-"), "steady": ("#E69F00", "-."), "phase": ("#009E73", "-")}
Hs = [10 ** (i / 100) for i in range(0, 331)]
for p, lab in POL:
    d = N["use"][f"Lonestar6|{p}"]
    ax.plot(Hs, [H * d["Rstar"] / (d["C"] + H * d["R"]) for H in Hs], color=UC[p][0], ls=UC[p][1], lw=1.4, label=lab)
ax.set_xscale("log")
ax.set_ylim(0, 1.02)
ax.set_xlabel("Reuses of the workload, $H$", fontsize=10)
ax.set_ylabel("Usefulness $U(H)$", fontsize=10)
ax.tick_params(labelsize=9)
ax.grid(alpha=0.3, lw=0.5, which="both")
ax.legend(loc="upper left", frameon=False, fontsize=9, labelspacing=0.25, handlelength=1.8, borderaxespad=0.2)
fig.savefig(FIG / "fig_usefulness_v2.pdf")
plt.close(fig)

foc = [r for r in cpu if r["row_type"] == "focused"]
N["focused"] = {r["item"]: {k: v for k, v in r.items() if v} for r in foc}

# ======================================================= 6. sustainability: PPSE = e1/eP, eta_work, occupancy
lad = {}
for r in energy:
    if r["row_type"] == "ladder_scale":
        lad.setdefault(r["ladder"], []).append(r)
N["energy"] = {}
for k, rows in lad.items():
    rows = sorted(rows, key=lambda r: int(r["ranks"]))
    e1 = float(rows[0]["mj_per_token"])
    N["energy"][k] = [dict(ranks=int(r["ranks"]), nodes=int(r["nodes"]), PPSE=float(r["PPSE_P"]),
                           e_ratio=e1 / float(r["mj_per_token"]), mj=float(r["mj_per_token"]),
                           w_gpu=float(r["mean_w_per_sampled_gpu"]), S=float(r["S_P"]), PIR=float(r["PIR_P"]))
                      for r in rows]
N["identity_max_abs_diff"] = max(abs(x["PPSE"] - x["e_ratio"]) for v in N["energy"].values() for x in v)
mem = {(r["platform"], r["backend"], r["P"]): r for r in cpu if r["row_type"] == "cpu_memory" and r["case"] == "N=168,K=4"}
N["eta_work"] = {}
for plat in (LS6, SPR):
    s = float(mem[(plat, "serial", "1")]["task_cpu_s_per_session"])
    for b in ("loky", "dask", "ray"):
        v = float(mem[(plat, b, "112")]["task_cpu_s_per_session"])
        N["eta_work"][f"{PL[plat]}|{b}"] = dict(serial=s, p112=v, eta=s / v)
tot = next(r for r in cpu if r["row_type"] == "utilization" and r["campaign"] == "ALL original-study jobs")
N["occupancy"] = float(tot["fraction"])

# ======================================================= scorecard (bounded profile)
def covcell(a, b):
    # a range takes the shade of its midpoint
    return f"\\cellcolor{{nnopp!{int(round(10 + 45 * min((a + b) / 2, 1)))}}}{a:.2f}--{b:.2f}"


def cell(v):
    if v is None:
        return "--"
    # a value above 1 (retention, whole-run PPSE) comes from a fixed start-up cost spread over more work; it is neither
    # closer to nor further from the ideal, so it is not shaded
    # a value above 1 takes the shade of 1
    shade = int(round(10 + 45 * min(v, 1)))
    return f"\\cellcolor{{nnopp!{shade}}}{v:.2f}"


# ======================================================= scorecard: CPU libraries and GPU methods in one table
# GPU rows: only data parallelism recorded throughput and power; the other methods recorded the outcome of every run,
# so their measured cells are coverage and complexity. Unmeasured cells read N/M; cells that do not apply read a dash.
cx = {r["solution"]: r for r in load(ANALYSIS / "complexity_evidence.csv")}
# changes found after the archived evidence: Megatron Core needs its gradient buffer handed to the optimizer
# (p.grad = p.main_grad in runs_2026-10/stampede3/nnopp_ext_bench.py), or no weight changes (round7.json, loss audit)
CX_EXTRA = {"Megatron Core": 1}


def n_packages(dep):
    d = dep.lower()
    if "pinned overlay" in d:
        return int(d.split()[0])
    return 1 if d.startswith("deepspeed") else 0


native_lanes = ["Stampede3 H100", "Rented H100 SXM (1 node)", "Rented H100 SXM (2 nodes)", "Stampede3 PVC (native XCCL)",
                "Lonestar6 A100"]
sl_ddp = [N["scal_gpu"][l]["S_log"] for l in native_lanes]
sl_m = {"DDP": sl_ddp,
        "TP": [N["scal_gpu"][l]["S_log"] for l in ("Rented H100 SXM TP (1 node)", "Rented H100 SXM TP (2 nodes)",
                                                   "Stampede3 H100 TP")],
        # pipeline: the microbatched ladders only; the one-microbatch DeepSpeed ladders ran the stages one after another
        # (Section V-B), so they stay in Table IV as the schedule example and out of the scorecard range
        "PP": [N["scal_gpu"][l]["S_log"] for l in ("Stampede3 H100 PP (microbatched)",)]}
# TP consistency at x4 across its two platforms (Stampede3 H100 and DeepSpeed H100, one node each)
N["cons_gpu"]["tp_x4"] = cons([weak["Stampede3 H100 TP"][4], weak["Rented H100 SXM TP (1 node)"][4]])
ds_lad = {"DDP": "Rented H100 SXM DeepSpeed DDP", "TP": "Rented H100 SXM DeepSpeed TP", "PP": "Rented H100 SXM DeepSpeed PP"}
ppse_sess = {}
for m_, pre in ds_lad.items():
    lad = next(v for k, v in N["energy"].items() if k.startswith(pre))
    ppse_sess[m_] = next(x["PPSE"] for x in lad if x["ranks"] == 8)


def rng(v):
    return covcell(min(v), max(v)) if len(v) > 1 and f"{min(v):.2f}" != f"{max(v):.2f}" else cell(v[0])
ppse_ss = min(x["PPSE"] for k, v in N["energy"].items() if k.startswith("Lonestar6") for x in v)

# ---- October 2026 extension runs (analysis/gpu_ext2610.csv): FSDP2, Megatron Core, JAX on Stampede3 H100 (1/2/4/8
# GPUs) and Lonestar6 A100 (1 and 4 nodes); TP and microbatched PP on Stampede3 with steps-window power; Threading CPU.
ext = load(ANALYSIS / "gpu_ext2610.csv") if (ANALYSIS / "gpu_ext2610.csv").exists() else []
N["ext2610"] = {}
EXT_M = {"FSDP2": "FSDP2", "Megatron Core": "Megatron Core", "JAX": "JAX"}


def ext_rows(rt, lane):
    return [r for r in ext if r["row_type"] == rt and r["lane"] == lane]


def ext_slog(lane):
    eff = {int(float(r["scale_factor"])): (float(r["value"]), float(r["ci_high"]))
           for r in ext_rows("weak_efficiency", lane) + ext_rows("strong_efficiency", lane)}
    if not eff:
        return None
    best, pts = 1.0, [(1, 1.0)]
    for k in sorted(eff):
        e, hi = eff[k]
        if SLOG_RULE == "running_max":
            pts.append((k, max(best, k * e) / k))
        else:
            pts.append((k, e if k * hi > best else 0.0))
        best = max(best, k * e)
    return sum(0.5 * (a + b) * math.log2(pb / pa) for (pa, a), (pb, b) in zip(pts, pts[1:])) / math.log2(pts[-1][0])


def ext_ppse(lane, key):
    rows = ext_rows("energy", lane)
    if len(rows) < 2:
        return None, None
    top = max(rows, key=lambda r: float(r["scale"]))
    return float(top[key]), int(float(top["scale"]))


for m_ in EXT_M:
    s3, l6 = f"Stampede3 H100 {m_}", f"Lonestar6 A100 {m_}"
    e4_s3 = next((float(r["value"]) for r in ext_rows("weak_efficiency", s3) if float(r["scale_factor"]) == 4), None)
    e4_l6 = next((float(r["value"]) for r in ext_rows("weak_efficiency", l6) if float(r["scale_factor"]) == 4), None)
    N["ext2610"][m_] = dict(
        S_log=ext_slog(s3), E4_stampede3=e4_s3, E4_lonestar6=e4_l6,
        cons_x4=cons([e4_s3, e4_l6]) if e4_s3 and e4_l6 else None,
        PPSE_ss=ext_ppse(s3, "PPSE_ss")[0], PPSE_sess=ext_ppse(s3, "PPSE_sess")[0], scale=ext_ppse(s3, "PPSE_ss")[1],
        PPSE_ss_lonestar6=ext_ppse(l6, "PPSE_ss")[0], PPSE_sess_lonestar6=ext_ppse(l6, "PPSE_sess")[0])
    if N["ext2610"][m_]["S_log"] is not None:
        sl_m[m_] = [N["ext2610"][m_]["S_log"]]
for m_, lane in (("TP", "Stampede3 H100 TP (steps-window power)"), ("PP", "Stampede3 H100 PP (microbatched, metered)")):
    v, k = ext_ppse(lane, "PPSE_ss")
    N["ext2610"][m_] = dict(PPSE_ss=v, PPSE_sess=ext_ppse(lane, "PPSE_sess")[0], scale=k, S_log=ext_slog(lane))
# GPU performance cells at 4 GPUs on one Stampede3 H100 node (the largest scale all five weak-scaling methods share):
# steady-state efficiency from step times, session efficiency from whole-run times, retention = E_sess / E_ss, and a
# rank by steady-state efficiency among the GPU methods. Data parallelism comes from the archived ladder6r8 (no
# whole-run timing), so its session cells are not measured.
_ddp_sess = next((float(r["E_sess"]) for r in ext_rows("session", "Stampede3 H100 DDP (whole-run timing)")
                  if float(r["scale"]) == 4), None)
N["ddp_sess_source"] = "new metered runs" if _ddp_sess is not None else None
# whole-run durations behind the two data-parallel whole-run PPSE values at four GPUs (archived ladder, new runs)
N["ddp_run_s"] = dict(
    archived={int(r["ranks"]): float(r["window_s_mean"]) for r in energy if r["row_type"] == "ladder_scale"
              and r["ladder"].startswith("Stampede3 H100 legacy ladder6r8") and r.get("window_s_mean")},
    new={int(float(r["scale"])): float(r["T_sess_s"]) for r in ext_rows("session", "Stampede3 H100 DDP (whole-run timing)")})
if _ddp_sess is None:  # archived ladder6r8 whole-run times (run_manifest, 1 s resolution, 10 runs per scale)
    _l6 = {int(r["ranks"]): float(r["window_s_mean"]) for r in energy if r["row_type"] == "ladder_scale"
           and r["ladder"].startswith("Stampede3 H100 legacy ladder6r8") and r.get("window_s_mean")}
    if 1 in _l6 and 4 in _l6:
        _ddp_sess = _l6[1] / _l6[4]
        N["ddp_sess_source"] = "archived ladder6r8 whole-run times"
        N["ddp_archived_run_s"] = [min(_l6.values()), max(_l6.values())]
_ddp_lane = "Stampede3 H100 DDP (whole-run timing)"
_ddp_ss_new = next((float(r["value"]) for r in ext_rows("weak_efficiency", _ddp_lane)
                    if float(r["scale_factor"]) == 4), None)
# E_ss and E_sess from the same runs when the metered October 2026 data-parallel runs exist; else the archived ladder
gpu_perf = {"DDP": dict(E_ss=_ddp_ss_new if (_ddp_ss_new is not None and N["ddp_sess_source"] == "new metered runs")
                        else weak["Stampede3 H100"][4], E_sess=_ddp_sess)}
for m_, lane in (("TP", "Stampede3 H100 TP (steps-window power)"), ("FSDP2", "Stampede3 H100 FSDP2"),
                 ("JAX", "Stampede3 H100 JAX")):
    e = next((float(r["value"]) for r in ext_rows("weak_efficiency", lane) if float(r["scale_factor"]) == 4), None)
    s_ = next((float(r["E_sess"]) for r in ext_rows("session", lane) if float(r["scale"]) == 4), None)
    if e is not None:
        gpu_perf[m_] = dict(E_ss=e, E_sess=s_)
# Megatron Core: the first Stampede3 runs and the first Lonestar6 ladder did not train (the optimizer skipped every
# parameter, analysis/round7.json loss audit). Its cells come from the fixed Stampede3 H100 runs at four GPUs (job
# 3638946), the scale of the other rows; before those exist, from the fixed Lonestar6 A100 runs at three GPUs with
# direct peer copies (NCCL_P2P_LEVEL=SYS, probe job 3533459)
MEG_FIX_S3 = "Stampede3 H100 Megatron Core (fixed)"
MEG_FIX_LS6 = "Lonestar6 A100 Megatron Core (fixed, P2P)"
_e4 = next((float(r["value"]) for r in ext_rows("weak_efficiency", MEG_FIX_S3) if float(r["scale_factor"]) == 4), None)
MEG_FIX, MEG_SC = (MEG_FIX_S3, 4) if _e4 is not None else (MEG_FIX_LS6, 3)
_e3 = next((float(r["value"]) for r in ext_rows("weak_efficiency", MEG_FIX) if float(r["scale_factor"]) == MEG_SC), None)
_s3 = next((float(r["E_sess"]) for r in ext_rows("session", MEG_FIX) if float(r["scale"]) == MEG_SC), None)
if _e3 is not None:
    gpu_perf["Megatron Core"] = dict(E_ss=_e3, E_sess=_s3, platform="Stampede3 H100, 4 GPUs" if MEG_SC == 4
                                     else "Lonestar6 A100, 3 GPUs, direct copies")
# the fixed Lonestar6 runs with direct copies stay in the text (Sections V-B and V-F) beside the Stampede3 row
N["megatron_ls6_p2p"] = {k: next((float(r[k]) for r in ext_rows("energy", MEG_FIX_LS6) if float(r["scale"]) == 3), None)
                         for k in ("PPSE_ss", "PPSE_sess")}
N["megatron_ls6_p2p"]["E3"] = next((float(r["value"]) for r in ext_rows("weak_efficiency", MEG_FIX_LS6)
                                    if float(r["scale_factor"]) == 3), None)
N["megatron_ls6_p2p"]["S_log"] = ext_slog(MEG_FIX_LS6)
for m_, v in gpu_perf.items():
    v["rho"] = v["E_sess"] / v["E_ss"] if v.get("E_sess") is not None else None
# pipeline parallelism: E_ss, E_sess and rho at 4 stages against 2 on one node (it scales a fixed batch), from the
# metered microbatched runs
_pp = "Stampede3 H100 PP (microbatched, metered)"
_pp_row = next((r for r in ext_rows("strong_efficiency", _pp) if float(r["scale_factor"]) == 2), None)
_pp_ss = float(_pp_row["value"]) if _pp_row else None
_pp_se = next((float(r["E_sess"]) for r in ext_rows("session", _pp) if float(r["scale"]) == 4), None)
N["gpu_perf_pp"] = dict(E_ss=_pp_ss, E_sess=_pp_se, rho=(_pp_se / _pp_ss) if _pp_ss and _pp_se else None,
                        ci=[float(_pp_row["ci_low"]), float(_pp_row["ci_high"])] if _pp_row else None)
# the speedup-ranking column: every GPU method by its efficiency at four GPUs on one Stampede3 H100 node, read at face
# value as a speedup ranking reads it; methods whose 95% intervals overlap share a rank (shown as, e.g., "2=")
_rank_lane = {"DDP": _ddp_lane, "TP": "Stampede3 H100 TP (steps-window power)", "FSDP2": "Stampede3 H100 FSDP2",
              "Megatron Core": MEG_FIX, "JAX": "Stampede3 H100 JAX"}
for m_, lane in _rank_lane.items():
    r_ = next((r for r in ext_rows("weak_efficiency", lane) if float(r["scale_factor"]) == 4), None)
    if m_ in gpu_perf and r_ is not None and abs(float(r_["value"]) - gpu_perf[m_]["E_ss"]) < 1e-12:
        gpu_perf[m_]["ci"] = [float(r_["ci_low"]), float(r_["ci_high"])]
_pool = {k: v for k, v in gpu_perf.items() if not v.get("platform", "").startswith("Lonestar6")}
if _pp_ss is not None:
    _pool["PP"] = N["gpu_perf_pp"]
_order = sorted(_pool, key=lambda k: -_pool[k]["E_ss"])
for i, m_ in enumerate(_order):
    prev = _pool[_order[i - 1]] if i else None
    cur = _pool[m_]
    tie = (prev is not None and cur.get("ci") and prev.get("ci") and cur["ci"][1] >= prev["ci"][0])
    cur["rank"] = prev["rank"] if tie else i + 1
for m_ in _order:
    _pool[m_]["tied"] = sum(1 for k in _order if _pool[k]["rank"] == _pool[m_]["rank"]) > 1
N["gpu_perf_x4"] = gpu_perf
N["gpu_rank_order"] = _order
N["node_power_check"] = next(({k: v for k, v in r.items() if v} for r in ext if r["row_type"] == "node_power_check"), None)
# PP consistency at x2 (two to four stages, eight microbatches) across the two microbatched ladders: Stampede3 H100
# (one node) and Lonestar6 A100 (four stages over two nodes, two GPUs each); the DeepSpeed H100 ladder ran one
# microbatch, a different schedule, so it is not compared
_pp_l6 = next((float(r["value"]) for r in ext_rows("strong_efficiency", "Lonestar6 A100 PP (microbatched, metered)")
               if float(r["scale_factor"]) == 2), None)
_pp_e = N["scal_gpu"]["Stampede3 H100 PP (microbatched)"]["E"]
_pp_s3 = _pp_ss if _pp_ss is not None else _pp_e.get(2, _pp_e.get("2"))  # metered ladder first (same harness as LS6)
N["cons_gpu"]["pp_x2"] = cons([_pp_s3, _pp_l6]) if _pp_l6 and _pp_s3 else None
N["pp_ls6"] = dict(E2=_pp_l6, PPSE_ss=ext_ppse("Lonestar6 A100 PP (microbatched, metered)", "PPSE_ss")[0],
                   PPSE_sess=ext_ppse("Lonestar6 A100 PP (microbatched, metered)", "PPSE_sess")[0], E2_stampede3=_pp_s3)
_sl_pp_s3 = ext_slog(_pp)
if _sl_pp_s3 is not None:
    sl_m["PP"].append(_sl_pp_s3)
_sl_pp_l6 = ext_slog("Lonestar6 A100 PP (microbatched, metered)")
if _sl_pp_l6 is not None:
    sl_m["PP"].append(_sl_pp_l6)
    N["pp_ls6"]["S_log"] = _sl_pp_l6
_pair_lane = {"DDP": _ddp_lane, "TP": "Stampede3 H100 TP (steps-window power)", "PP": _pp,
              "FSDP2": "Stampede3 H100 FSDP2", "Megatron Core": MEG_FIX, "JAX": "Stampede3 H100 JAX"}
N["gpu_ppse"] = {}
def _ppse4(lane, key):
    sc = MEG_SC if lane == MEG_FIX else 4
    r_ = next((r for r in ext_rows("energy", lane) if float(r["scale"]) == sc and r.get(key)), None)
    return (float(r_[key]), sc) if r_ else (None, None)


for m_, lane in _pair_lane.items():
    (pss_, k_), (pse_, _) = _ppse4(lane, "PPSE_ss"), _ppse4(lane, "PPSE_sess")
    if pss_ is not None and pse_ is not None:
        N["gpu_ppse"][m_] = dict(PPSE_ss=pss_, PPSE_sess=pse_, scale=k_, source=lane)
    else:
        N["gpu_ppse"][m_] = dict(PPSE_ss=ppse_ss if m_ == "DDP" else None, PPSE_sess=ppse_sess.get(m_), scale=None,
                                 source="archived Lonestar6 / DeepSpeed H100 ladders")
cpu = [r for r in ext if r["row_type"] == "cpu_threading" and r.get("status") == "ok"]
ser = [float(r["whole_process_cpu_s"]) for r in cpu if r["backend"] == "serial"]
thr_cpu = [float(r["whole_process_cpu_s"]) for r in cpu if r["backend"] == "joblib_threading"]
if ser and thr_cpu:
    N["eta_work"]["Lonestar6|threading"] = dict(serial=ser[0], p112=sum(thr_cpu) / len(thr_cpu),
                                                eta=ser[0] / (sum(thr_cpu) / len(thr_cpu)), runs=len(thr_cpu),
                                                scope="whole-process CPU over the four batches (one process, all threads)")

# ======================================================= 7. usefulness: reference efficiency U
# U_m(P, W) = X_m(P, W) / (P X_ref(W)) in weak scaling (the batch grows with P: data parallelism, FSDP2, Megatron Core,
# JAX, tensor parallelism) and U_m(P, W) = T_ref(W) / (P T_m(P, W)) in strong scaling (a fixed batch: the CPU libraries
# and pipeline parallelism), steady state only. X_ref and T_ref come from one run of the same workload W on one
# processing unit of the same platform with no parallel library, from the same campaign as the method's run (the serial
# run on CPU, plain one-GPU PyTorch DDP on GPU). P counts task slots on CPU and GPUs (tiles on PVC). U is not capped.
# Matched-reference check, per cell, from the run records: the model shape and sequence length must agree, and the
# tokens per step per processing unit (weak scaling) or the global batch (strong scaling) must equal the reference's.
# A cell that fails is marked "no matched reference" and gets no value. Intervals: October and archived runs give the
# range over the runs at the mean reference rate (ratio of means, as gpu_ext2610.csv); the 11-22 runs give a Student-t
# 95% interval over the three rounds, each round against that round's reference run.
import ast as _ru_ast  # noqa: E402

RU_BASE = ANALYSIS.parents[1]  # repository root
RU_RUNS10 = RU_BASE / "data" / "runs_2026-10"
RU_USE_JSON = RU_BASE / "data" / "runs_2026-11" / "analysis" / "usefulness_method_2026-11-22.json"
RU_RUNS1122 = RU_BASE / "data" / "runs_2026-11" / "lonestar6" / "usefulness" / "gpu" / "runs"
RU_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
RU_SHAPE = ("vocab_size", "hidden_size", "num_layers", "num_heads", "mlp_ratio")
RU_LABEL = {"DDP": "DDP", "FSDP2": "FSDP2", "Megatron Core": "Megatron Core", "JAX": "JAX",
            "TP": "Tensor parallel (MLP split)", "PP": "Pipeline parallel"}
# W-large has two campaigns with a matched one-GPU DDP reference: the October ladder (the paper's W-large section and
# tab:large) and the 11-22 job. Both are computed; this picks the one tab:refeff prints: the October campaign
# (the same runs as tab:large).
RU_WLARGE_TABLE = "October"


def _ru_rel(p):
    return str(Path(p).relative_to(RU_BASE)).replace("\\", "/")


def _ru_csv(path):
    """Rows of a CSV with their line numbers (header = line 1); asserts one line per row."""
    rows = load(path)
    with Path(path).open(encoding="utf-8", newline="") as f:
        n_lines = sum(1 for _ in f)
    assert n_lines == len(rows) + 1, (str(path), n_lines, len(rows))
    return [(i + 2, r) for i, r in enumerate(rows)]


_ru_cpu = _ru_csv(ANALYSIS / "cpu_metrics.csv")
_ru_ext = _ru_csv(ANALYSIS / "gpu_ext2610.csv")
_ru_perf = _ru_csv(ANALYSIS / "gpu_performance.csv")
_ru_use = json.loads(RU_USE_JSON.read_text(encoding="utf-8"))
# lane -> (cluster, method, scaling, [(scale, run folder), ...]) exactly as gpu_ext2610.csv was built (read, not run)
_ru_tree = _ru_ast.parse((RU_BASE / "code" / "analysis" / "gpu_ext2610.py").read_text(encoding="utf-8"))
RU_LANES = next(_ru_ast.literal_eval(n_.value) for n_ in _ru_tree.body if isinstance(n_, _ru_ast.Assign)
                and any(getattr(t_, "id", None) == "LANES" for t_ in n_.targets))


def _ru_oct_identity(folder):
    """Workload identity of one October run folder (all repeats must agree) and the per-run rates."""
    ids, reps, rates = [], [], []
    for rp in sorted(x for x in folder.iterdir() if (x / "summary_metrics.json").exists()):
        s = json.loads((rp / "summary_metrics.json").read_text(encoding="utf-8"))
        mf = rp / "run_manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text(encoding="utf-8"))
            w = m["workload"]
            idt = dict(shape=[w[k] for k in RU_SHAPE], seq_len=w["seq_len"], global_batch=w["global_batch_size"],
                       per_rank_batch=w.get("per_rank_batch"), paradigm=m.get("paradigm"),
                       backend=m.get("stack", {}).get("runtime_backend_detail"), identity_source="run_manifest.json")
        else:  # the DeepSpeed pipeline harness writes summary_metrics.json only
            gb = int(s["resolved_deepspeed"]["train_batch_size"])
            idt = dict(shape=None, seq_len=int(s["tokens_per_step"]) // gb, global_batch=gb, per_rank_batch=None,
                       paradigm=s.get("paradigm"), backend=None,
                       identity_source="summary_metrics.json (model shape not recorded per run)")
        idt.update(tokens_per_step=int(s["tokens_per_step"]), world_size=int(s["world_size"]))
        ids.append(idt)
        reps.append(_ru_rel(rp))
        rates.append(float(s["throughput_tokens_per_s_mean"]))
    assert ids and all(i_ == ids[0] for i_ in ids), str(folder)
    return ids[0], reps, rates


def _ru_oct_run(lane, P):
    """A run of the October campaign: its gpu_ext2610.csv throughput row and the identity of its run folder."""
    hits = [(ln, r) for ln, r in _ru_ext if r["row_type"] == "throughput" and r["lane"] == lane and float(r["scale"]) == P]
    assert len(hits) == 1, (lane, P, len(hits))
    ln, r = hits[0]
    cluster, _m, scaling, rungs = RU_LANES[lane]
    idt, reps, rates = _ru_oct_identity(RU_RUNS10 / cluster / dict(rungs)[P])
    # the row is the mean of the runs' rates, and its ci_low_thr / ci_high_thr are their minimum and maximum
    assert len(rates) == int(r["n_runs"]) and abs(sum(rates) / len(rates) - float(r["value"])) < 1e-6 * float(r["value"])
    assert abs(min(rates) - float(r["ci_low_thr"])) < 1e-6 and abs(max(rates) - float(r["ci_high_thr"])) < 1e-6
    assert idt["tokens_per_step"] == int(float(r["tokens_per_step"])) and idt["world_size"] == P, (lane, P)
    return dict(campaign="October 2026", file="analysis/gpu_ext2610.csv", line=ln, row=f"throughput | {lane} | {P}",
                lane=lane, P=P, value=float(r["value"]), unit="tokens/s", run_min=min(rates), run_max=max(rates),
                n_runs=len(rates), runs=reps, identity=idt, scaling_in_lane=scaling)


def _ru_arch_run(platform, P):
    """A run of the archived ladders: its gpu_performance.csv throughput row (uniform estimator) and the platform's
    workload_identity rows."""
    hits = [(ln, r) for ln, r in _ru_perf if r["row_type"] == "throughput" and r["estimator"] == "uniform"
            and r["metric"] == "total_throughput" and r["platform"] == platform and int(r["ranks"]) == P]
    assert len(hits) == 1, (platform, P, len(hits))
    ln, r = hits[0]
    wid = {x["metric"]: x["value"] for _, x in _ru_perf if x["row_type"] == "workload_identity" and x["platform"] == platform}
    shape = ([int(wid[k]) for k in ("vocab", "hidden", "layers", "heads", "mlp_ratio")]
             if all(wid.get(k) for k in ("vocab", "hidden", "layers", "heads", "mlp_ratio")) else None)
    idt = dict(shape=shape, model=wid.get("model"), seq_len=int(wid["seq_len"]) if wid.get("seq_len") else None,
               global_batch=None, per_rank_batch=int(wid["per_rank_batch"]) if wid.get("per_rank_batch") else None,
               backend=wid.get("backend_detail"), tokens_per_step=int(float(r["tokens_per_step"])), world_size=P,
               identity_source=("gpu_performance.csv workload_identity rows" if wid
                                else "no workload_identity rows for this lane in gpu_performance.csv"))
    return dict(campaign="archived", file="analysis/gpu_performance.csv", line=ln,
                row=f"throughput | uniform | total_throughput | {platform} | {P}", lane=platform, P=P,
                value=float(r["value"]), unit="tokens/s", run_min=float(r["min"]), run_max=float(r["max"]),
                n_runs=int(r["n_runs"]), runs=None, identity=idt)


RU_USE_KEY = {"DDP": "ddp", "FSDP2": "fsdp2", "Megatron Core": "megatron", "TP": "tp", "JAX": "jax", "PP": "pp"}
_ru_use_runs = {x["run_id"]: x for x in _ru_use["runs"]["gpu"] if x.get("final")}


def _ru_1122_run(m, cand):
    """A candidate of the 11-22 W-large job: per-round steady-state rates and the identity of its run folders."""
    g = _ru_use["gpu"][RU_USE_KEY[m]]
    c = g["tok_s_per_candidate"][cand]
    P = int(cand.split("g_")[0])
    assert len(c["values"]) == len(g["rounds"]) == c["n"]
    ids, reps = [], []
    for k, rd in enumerate(g["rounds"]):
        rid = f"u_large_{RU_USE_KEY[m]}_{cand}_{rd}"
        # value k is the run of round k, so a method is paired with the reference run of the same round
        assert abs(_ru_use_runs[rid]["tok_s"] - c["values"][k]) < 1e-6, rid
        mf = json.loads((RU_RUNS1122 / rid / "run_manifest.json").read_text(encoding="utf-8"))
        sm = json.loads((RU_RUNS1122 / rid / "summary_metrics.json").read_text(encoding="utf-8"))
        w = mf["workload"]
        ids.append(dict(shape=[w[k_] for k_ in RU_SHAPE], seq_len=w["seq_len"], global_batch=w["global_batch_size"],
                        per_rank_batch=w.get("per_rank_batch"), paradigm=mf.get("paradigm"),
                        backend=mf.get("stack", {}).get("runtime_backend_detail"), identity_source="run_manifest.json",
                        tokens_per_step=int(sm["tokens_per_step"]), world_size=int(mf["world_size"])))
        reps.append(_ru_rel(RU_RUNS1122 / rid))
    assert all(i_ == ids[0] for i_ in ids) and ids[0]["world_size"] == P, (m, cand)
    return dict(campaign="11-22 W-large job", file=_ru_rel(RU_USE_JSON), line=None,
                row=f"gpu | {RU_USE_KEY[m]} | tok_s_per_candidate | {cand}", lane=f"{m} {cand}", P=P,
                value=float(c["mean"]), values=[float(v) for v in c["values"]], rounds=list(g["rounds"]),
                unit="tokens/s", runs=reps, identity=ids[0])


def _ru_match(ref, run, scaling, P):
    """Matched-reference check from the recorded identities. State: 'matched'; 'matched, partly not recorded' (a field
    is not in the method run's record, so it is not compared); or 'no matched reference'."""
    a, b = ref["identity"], run["identity"]
    detail, bad, unrec = {}, [], []
    plain = a.get("backend") == "single_device" and a["world_size"] == 1
    detail["reference_plain_one_unit_run"] = dict(backend=a.get("backend"), world_size=a["world_size"], ok=plain)
    if not plain:
        bad.append("reference_plain_one_unit_run")
    for f_ in ("shape", "seq_len"):
        if a.get(f_) is None or b.get(f_) is None:
            unrec.append(f_)
            detail[f_] = dict(reference=a.get(f_), method=b.get(f_), ok=None)
        else:
            detail[f_] = dict(reference=a[f_], method=b[f_], ok=a[f_] == b[f_])
            if a[f_] != b[f_]:
                bad.append(f_)
    if scaling == "weak":
        x = b["tokens_per_step"] / P
        detail["tokens_per_step_per_unit"] = dict(reference=a["tokens_per_step"], method=x, ok=x == a["tokens_per_step"])
        if x != a["tokens_per_step"]:
            bad.append("tokens_per_step_per_unit")
    else:
        ok = b["tokens_per_step"] == a["tokens_per_step"]
        detail["global_tokens_per_step"] = dict(reference=a["tokens_per_step"], method=b["tokens_per_step"], ok=ok)
        if not ok:
            bad.append("global_tokens_per_step")
    if a.get("global_batch") and b.get("global_batch"):
        if scaling == "weak":
            k_, v_ = "sequences_per_unit", b["global_batch"] / P
        else:
            k_, v_ = "global_batch_sequences", b["global_batch"]
        detail[k_] = dict(reference=a["global_batch"], method=v_, ok=v_ == a["global_batch"])
        if v_ != a["global_batch"]:
            bad.append(k_)
    if b.get("per_rank_batch") is not None:
        detail["per_rank_batch_recorded"] = dict(reference=a.get("per_rank_batch"), method=b["per_rank_batch"])
    state = "no matched reference" if bad else ("matched, partly not recorded" if unrec else "matched")
    return state, dict(fields=detail, failed=bad, not_recorded=unrec)


def _ru_ci(vals):
    n_ = len(vals)
    m_ = sum(vals) / n_
    sd = math.sqrt(sum((v - m_) ** 2 for v in vals) / (n_ - 1))
    h_ = RU_T95[n_] * sd / math.sqrt(n_)
    return m_, m_ - h_, m_ + h_


RU_ROWS = []


def _ru_gpu(block, method, setting, scaling, ref, run, in_table=True):
    """One GPU cell: U at the run's P against the block's reference, with the check."""
    P = run["P"]
    state, det = _ru_match(ref, run, scaling, P)
    row = dict(block=block, method=method, setting=setting, P=P, platform_unit="GPU", scaling=scaling,
               window="steady state", in_table=in_table, state=state, match=det,
               reference=dict(ref), method_run=dict(run),
               U=None, interval=None, interval_kind=None)
    if state != "no matched reference":
        if "values" in run:  # 11-22 job: each round against that round's reference run
            assert ref["rounds"] == run["rounds"]
            per = [x / (P * q) for x, q in zip(run["values"], ref["values"])]
            u_, lo, hi = _ru_ci(per)
            row.update(U=u_, U_per_round=per, interval=[lo, hi], interval_kind="Student-t 95% over rounds, paired by round")
        elif scaling == "weak":
            row.update(U=run["value"] / (P * ref["value"]),
                       interval=[run["run_min"] / (P * ref["value"]), run["run_max"] / (P * ref["value"])],
                       interval_kind=f"range over {run['n_runs']} runs at the mean reference rate")
        else:  # strong scaling: steady-state time per step T = tokens per step / tokens per second
            T_ref = ref["identity"]["tokens_per_step"] / ref["value"]
            T_m = run["identity"]["tokens_per_step"] / run["value"]
            row.update(U=T_ref / (P * T_m), T_ref_s=T_ref, T_m_s=T_m,
                       interval=[T_ref / (P * run["identity"]["tokens_per_step"] / run["run_min"]),
                                 T_ref / (P * run["identity"]["tokens_per_step"] / run["run_max"])],
                       interval_kind=f"range over {run['n_runs']} runs at the mean reference rate")
    RU_ROWS.append(row)
    return row


# == CPU: the four libraries against the serial run of the same platform and case, steady state ("resident" window)
RU_REF = {}
for plat in (LS6, SPR):
    blk = f"{PL[plat]} CPU"
    grp = [(ln, r) for ln, r in _ru_cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
           and r["case"] == "N=168,K=4" and r["boundary"] == "resident"]
    t1 = {r["T1_s"] for _, r in grp}
    assert len(t1) == 1, (plat, t1)  # one serial run is the reference of every library and worker count
    T1 = float(t1.pop())
    RU_REF[blk] = dict(campaign="main CPU campaign", file="analysis/cpu_metrics.csv", lines=[ln for ln, _ in grp],
                       row=f"strong_scaling | {plat} | N=168,K=4 | resident | column T1_s", value=T1,
                       unit="s per batch (serial run, steady state)", P=1)
    for b in BK:
        for P in (14, 56, 112):
            ln, r = next((ln, r) for ln, r in grp if r["backend"] == b and int(r["P"]) == P)
            U = T1 / (P * float(r["TP_s"]))
            assert abs(U - float(r["efficiency"])) < 1e-12, (plat, b, P)  # U is the file's steady-state efficiency
            RU_ROWS.append(dict(
                block=blk, method=BL[b], setting="", P=P, platform_unit="task slot", scaling="strong",
                window="steady state", in_table=True, state="matched",
                match=dict(fields=dict(case=dict(reference="N=168,K=4", method=r["case"], ok=r["case"] == "N=168,K=4"),
                                       serial_T1_shared_by_the_libraries=dict(ok=True)), failed=[], not_recorded=[]),
                reference=RU_REF[blk], method_run=dict(campaign="main CPU campaign", file="analysis/cpu_metrics.csv",
                                                      line=ln, row=f"strong_scaling | {plat} | N=168,K=4 | resident | {b} | {P}",
                                                      value=float(r["TP_s"]), unit="s per batch", P=P,
                                                      sessions=int(r["sessions"]), cohorts=int(r["cohorts"])),
                U=U, interval=None, interval_kind="none: cpu_metrics.csv holds mean times only"))
    # self-check: at 112 workers U equals E_sess / rho of tab:cpu-perf, i.e. its E_ss
    for b in BK:
        d_ = N["cpu"][f"{PL[plat]}_{b}_112"]
        u_ = next(x["U"] for x in RU_ROWS if x["block"] == blk and x["method"] == BL[b] and x["P"] == 112)
        assert abs(u_ - d_["E_sess"] / d_["rho"]) < 1e-12 and abs(u_ - d_["E_ss"]) < 1e-12, (plat, b)

# == Stampede3 H100, W-small, October runs: reference = one-GPU PyTorch DDP of the same campaign
_ru_b = "Stampede3 H100, W-small, October runs"
RU_REF[_ru_b] = _ru_oct_run("Stampede3 H100 DDP (whole-run timing)", 1)
for m_, lane_, scal_, Ps in (("DDP", "Stampede3 H100 DDP (whole-run timing)", "weak", (4,)),
                             ("FSDP2", "Stampede3 H100 FSDP2", "weak", (1, 2, 4, 8)),
                             ("Megatron Core", MEG_FIX_S3, "weak", (1, 2, 4)),
                             ("JAX", "Stampede3 H100 JAX", "weak", (1, 2, 4, 8)),
                             ("TP", "Stampede3 H100 TP (steps-window power)", "weak", (1, 2, 4)),
                             ("PP", "Stampede3 H100 PP (microbatched, metered)", "strong", (2, 4, 8))):
    for P in Ps:
        _ru_gpu(_ru_b, m_, "", scal_, RU_REF[_ru_b], _ru_oct_run(lane_, P))

# == Stampede3 H100, W-small, archived ladder: its own one-GPU run (single device, no DDP wrapper)
_ru_b = "Stampede3 H100, W-small, archived ladder"
RU_REF[_ru_b] = _ru_arch_run("Stampede3 H100", 1)
for P in (2, 4, 8):
    _ru_gpu(_ru_b, "DDP", "", "weak", RU_REF[_ru_b], _ru_arch_run("Stampede3 H100", P))
for P in (1, 2, 4):  # archived tensor-parallel ladder (the paper uses it for S_log and C_cons)
    _ru_gpu(_ru_b, "TP", "", "weak", RU_REF[_ru_b], _ru_arch_run("Stampede3 H100 TP", P), in_table=False)
for P in (2, 4):  # archived unmetered pipeline ladder (the paper uses it for S_log)
    _ru_gpu(_ru_b, "PP", "", "strong", RU_REF[_ru_b], _ru_arch_run("Stampede3 H100 PP (microbatched)", P), in_table=False)

# == Lonestar6 A100, W-small, October runs: one-GPU DDP (1,000-step run, the campaign's only one-GPU DDP run)
_ru_b = "Lonestar6 A100, W-small, October runs"
RU_REF[_ru_b] = _ru_oct_run("Lonestar6 A100 DDP (1000 steps)", 1)
for m_, set_, lane_, P, intab in (
        ("DDP", "direct", "Lonestar6 A100 DDP (1000 steps, P2P)", 3, True),
        ("DDP", "direct", "Lonestar6 A100 DDP 6 GPUs (P2P)", 6, True),
        ("DDP", "default", "Lonestar6 A100 DDP (1000 steps)", 3, True),
        ("DDP", "default", "Lonestar6 A100 DDP 6 GPUs (default)", 6, True),
        ("DDP", "socket", "Lonestar6 A100 DDP 6 GPUs (socket)", 6, False),
        ("FSDP2", "direct", "Lonestar6 A100 FSDP2 (1000 steps, P2P)", 3, True),
        ("FSDP2", "default", "Lonestar6 A100 FSDP2 (1000 steps)", 3, True),
        ("FSDP2", "default, 200 steps", "Lonestar6 A100 FSDP2", 3, False),
        ("FSDP2", "default, 200 steps", "Lonestar6 A100 FSDP2", 12, False),
        ("Megatron Core", "direct", MEG_FIX_LS6, 3, True),
        ("Megatron Core", "direct", MEG_FIX_LS6, 6, True),
        ("Megatron Core", "default", "Lonestar6 A100 Megatron Core (fixed)", 3, True),
        ("Megatron Core", "default", "Lonestar6 A100 Megatron Core (fixed)", 6, True),
        ("Megatron Core", "", MEG_FIX_LS6, 1, False),
        ("JAX", "", "Lonestar6 A100 JAX", 3, True),
        ("JAX", "", "Lonestar6 A100 JAX", 12, False),
        ("PP", "", "Lonestar6 A100 PP (microbatched, metered)", 2, True),
        ("PP", "", "Lonestar6 A100 PP (microbatched, metered)", 4, True)):
    _ru_gpu(_ru_b, m_, set_, "strong" if m_ == "PP" else "weak", RU_REF[_ru_b], _ru_oct_run(lane_, P), in_table=intab)

# == Lonestar6 A100, W-large, 11-22 job: one-GPU DDP of the same job, paired by round
_ru_b = "Lonestar6 A100, W-large, November runs"
RU_REF[_ru_b] = _ru_1122_run("DDP", "1g_default")
for m_ in ("DDP", "FSDP2", "Megatron Core", "TP"):
    for cand in ("1g_default", "2g_SYS", "2g_default", "3g_SYS", "3g_default"):
        if m_ == "DDP" and cand == "1g_default":
            continue  # the reference run itself
        _ru_gpu(_ru_b, m_, {"SYS": "direct", "default": "default"}[cand.split("_")[1]] if not cand.startswith("1g") else "",
                "weak", RU_REF[_ru_b], _ru_1122_run(m_, cand), in_table=RU_WLARGE_TABLE == "November")

# == Lonestar6 A100, W-large, October runs: one-GPU DDP of the October W-large ladder
_ru_b = "Lonestar6 A100, W-large, October runs"
RU_REF[_ru_b] = _ru_oct_run("Lonestar6 A100 W-large DDP", 1)
for m_, tag_ in (("DDP", "DDP"), ("FSDP2", "FSDP2"), ("Megatron Core", "Megatron Core"), ("TP", "TP")):
    for set_, suf in (("default", ""), ("direct", " (P2P)")):
        lane_ = f"Lonestar6 A100 W-large {tag_}{suf}"
        for P in (1, 3, 6):
            if (m_ == "DDP" and P == 1) or (suf and P == 1) or not any(
                    r["row_type"] == "throughput" and r["lane"] == lane_ and float(r["scale"]) == P for _, r in _ru_ext):
                continue
            _ru_gpu(_ru_b, m_, "" if P == 1 else set_, "weak", RU_REF[_ru_b], _ru_oct_run(lane_, P),
                    in_table=RU_WLARGE_TABLE == "October")

# == Lonestar6 A100, W-xl: is there a one-GPU run of the W-xl model shape in any campaign?
_ru_xl = _ru_oct_run("Lonestar6 A100 W-xl FSDP2", 3)
_ru_one = [(lane_, dict(rungs_)[1]) for lane_, (cl_, _mm, _ss, rungs_) in RU_LANES.items() if 1 in dict(rungs_)]
_ru_xl_ref = [l_ for l_, cfg_ in _ru_one if (RU_RUNS10 / RU_LANES[l_][0] / cfg_).is_dir() and any(
    (x / "summary_metrics.json").exists() for x in (RU_RUNS10 / RU_LANES[l_][0] / cfg_).iterdir())
    and _ru_oct_identity(RU_RUNS10 / RU_LANES[l_][0] / cfg_)[0]["shape"] == _ru_xl["identity"]["shape"]]
# the 11-22 job's one-GPU runs and the archived one-device runs are other candidates
_ru_xl_ref += ["11-22 job one-GPU DDP"] if RU_REF["Lonestar6 A100, W-large, November runs"]["identity"]["shape"] ==     _ru_xl["identity"]["shape"] else []
_ru_xl_ref += [r["platform"] for _, r in _ru_perf if r["row_type"] == "throughput" and r["estimator"] == "uniform"
               and r["metric"] == "total_throughput" and int(r["ranks"]) == 1
               and _ru_arch_run(r["platform"], 1)["identity"]["shape"] == _ru_xl["identity"]["shape"]]
RU_ROWS.append(dict(block="Lonestar6 A100, W-xl, October runs", method="FSDP2", setting="", P=3, platform_unit="GPU",
                    scaling="weak", window="steady state", in_table=False,
                    state="no reference run" if not _ru_xl_ref else "reference found",
                    match=dict(fields=dict(one_gpu_runs_with_this_shape=_ru_xl_ref), failed=[], not_recorded=[]),
                    reference=None, method_run={k: v for k, v in _ru_xl.items()}, U=None, interval=None,
                    interval_kind=None))
assert not _ru_xl_ref

# == Stampede3 PVC, W-small, archived ladder: one tile, single device
_ru_b = "Stampede3 PVC, W-small, archived ladder"
RU_REF[_ru_b] = _ru_arch_run("Stampede3 PVC (native XCCL)", 1)
for set_, plat_ in (("native", "Stampede3 PVC (native XCCL)"), ("socket fallback", "Stampede3 PVC (socket fallback)")):
    for P in (2, 4, 8):
        _ru_gpu(_ru_b, "DDP", set_, "weak", RU_REF[_ru_b], _ru_arch_run(plat_, P))

# == DeepSpeed H100, archived: the only one-GPU run of the platform is the reference candidate
_ru_b = "DeepSpeed H100, W-small, archived ladders"
RU_REF[_ru_b] = _ru_arch_run("Rented H100 SXM (1 node)", 1)
for m_, plats_ in (("DDP", ("Rented H100 SXM (1 node)", "Rented H100 SXM (2 nodes)")),
                   ("TP", ("Rented H100 SXM TP (1 node)", "Rented H100 SXM TP (2 nodes)")),
                   ("PP", ("Rented H100 SXM PP (1 node)", "Rented H100 SXM PP (2 nodes)"))):
    for plat_ in plats_:
        for P in sorted(int(r["ranks"]) for _, r in _ru_perf if r["row_type"] == "throughput"
                        and r["estimator"] == "uniform" and r["metric"] == "total_throughput" and r["platform"] == plat_):
            if P > 1:
                _ru_gpu(_ru_b, m_, plat_.split("(")[1].rstrip(")"), "strong" if m_ == "PP" else "weak",
                        RU_REF[_ru_b], _ru_arch_run(plat_, P), in_table=False)

# == every other run the rule can test: each rung of every October lane and of every archived ladder not used above,
# against the reference of its block. A run folder listed in two lanes (the one-GPU runs of the P2P lanes) is one run.
# The as-recorded Megatron Core lanes (its first runs, and the unfixed harness rerun beside the fix) did not train (the
# paper: the gradient buffer was not handed to the optimizer); they stay out of the table.
RU_SUPERSEDED = {l_: "Megatron Core runs without the gradient-buffer hand-off to the optimizer, which did not train"
                 for l_ in ("Stampede3 H100 Megatron Core", "Lonestar6 A100 Megatron Core",
                            "Lonestar6 A100 Megatron Core (as recorded)")}
assert all(l_ in RU_LANES for l_ in RU_SUPERSEDED)
_ru_seen = {tuple(x["method_run"]["runs"]) for x in RU_ROWS if x["method_run"].get("runs")}
_ru_seen |= {tuple(r_["runs"]) for r_ in RU_REF.values() if r_.get("runs")}
_ru_seen_a = {(x["method_run"]["lane"], x["P"]) for x in RU_ROWS if x["method_run"].get("campaign") == "archived"}
_ru_seen_a |= {(r_["lane"], r_["P"]) for r_ in RU_REF.values() if r_.get("campaign") == "archived"}
_ru_no_row = []  # lane rungs with no throughput row in gpu_ext2610.csv
for lane_, (cl_, mm_, sc_, rungs_) in RU_LANES.items():
    if "W-xl" in lane_:
        continue  # no reference run (above)
    blk_ = ("Stampede3 H100, W-small, October runs" if cl_ == "stampede3" else
            "Lonestar6 A100, W-large, October runs" if "W-large" in lane_ else "Lonestar6 A100, W-small, October runs")
    for P_, _cfg in rungs_:
        if not any(r["row_type"] == "throughput" and r["lane"] == lane_ and float(r["scale"]) == P_ for _, r in _ru_ext):
            _ru_no_row.append([lane_, P_])
            continue
        run_ = _ru_oct_run(lane_, P_)
        if tuple(run_["runs"]) in _ru_seen:
            continue
        _ru_seen.add(tuple(run_["runs"]))
        x_ = _ru_gpu(blk_, mm_, f"lane {lane_}", sc_, RU_REF[blk_], run_, in_table=False)
        x_.update(found_by="sweep", lane_note=RU_SUPERSEDED.get(lane_))
_ru_arch_ok = [(ln, r) for ln, r in _ru_perf if r["row_type"] == "throughput" and r["estimator"] == "uniform"
               and r["metric"] == "total_throughput"]
for plat_ in sorted({r["platform"] for _, r in _ru_arch_ok}):
    Ps_ = sorted(int(r["ranks"]) for _, r in _ru_arch_ok if r["platform"] == plat_)
    blk_ = next((b_ for b_, pre_ in (("Stampede3 H100, W-small, archived ladder", "Stampede3 H100"),
                                     ("Stampede3 PVC, W-small, archived ladder", "Stampede3 PVC"),
                                     ("DeepSpeed H100, W-small, archived ladders", "Rented H100"))
                 if plat_.startswith(pre_)), None)
    m_ = "TP" if " TP" in plat_ else "PP" if " PP" in plat_ else "DDP"
    for P_ in Ps_:
        if (plat_, P_) in _ru_seen_a:
            continue
        _ru_seen_a.add((plat_, P_))
        run_ = _ru_arch_run(plat_, P_)
        if blk_ is None:  # a ladder of its own platform: its reference would be its own one-unit run
            assert 1 not in Ps_, plat_  # none exists in the records; a new one must be given a block above
            RU_ROWS.append(dict(block=f"{plat_}, archived ladder", method=m_, setting="", P=P_, platform_unit="GPU",
                                scaling="strong" if m_ == "PP" else "weak", window="steady state", in_table=False,
                                state="no reference run",
                                match=dict(fields=dict(one_unit_run_in_this_ladder=False), failed=[], not_recorded=[]),
                                reference=None, method_run=run_, U=None, interval=None, interval_kind=None,
                                found_by="sweep", lane_note=None))
            continue
        x_ = _ru_gpu(blk_, m_, f"lane {plat_}", "strong" if m_ == "PP" else "weak", RU_REF[blk_], run_, in_table=False)
        x_.update(found_by="sweep", lane_note=None)

# == the scorecard cells: Lonestar6 CPU at 112 workers; Stampede3 H100 October runs at four GPUs
assert MEG_FIX == MEG_FIX_S3 and MEG_SC == 4  # the Megatron Core scorecard row is the fixed Stampede3 run
RU_SC = {}
for b in BK:
    RU_SC[b] = next(x for x in RU_ROWS if x["block"] == "Lonestar6 CPU" and x["method"] == BL[b] and x["P"] == 112)
for m_ in FR:
    RU_SC[m_] = next(x for x in RU_ROWS if x["block"] == "Stampede3 H100, W-small, October runs" and x["method"] == m_
                     and x["P"] == 4)
N["ref_eff"] = dict(
    definition=("U = X_m(P) / (P X_ref) in weak scaling, T_ref / (P T_m(P)) in strong scaling; steady state; the "
                "reference is one run of the same workload on one processing unit of the same platform with no "
                "parallel library, from the same campaign as the method's run"),
    references=RU_REF, rows=RU_ROWS, wlarge_table_campaign=RU_WLARGE_TABLE, superseded_lanes=RU_SUPERSEDED,
    lane_rungs_without_throughput_row=_ru_no_row,
    scorecard={k: dict(U=v["U"], state=v["state"], block=v["block"], method=v["method"], P=v["P"]) for k, v in RU_SC.items()},
    sources={_ru_rel(p): sha(p) for p in (ANALYSIS / "cpu_metrics.csv", ANALYSIS / "gpu_ext2610.csv",
                                          ANALYSIS / "gpu_performance.csv", RU_USE_JSON,
                                          RU_BASE / "code" / "analysis" / "gpu_ext2610.py")})

# == results table tab_refeff.tex: the rows of the usefulness results table,
# one block per platform, workload and campaign, with the W-large block from the campaign RU_WLARGE_TABLE names (DDP
# and FSDP2 at the GPU counts that campaign ran). Every other matched row stays in NUMBERS_v2.json ref_eff. Each entry
# is "P: U"; a P with no run of the method in the block prints N/M (checked against every row of the block); a cell with
# no matched reference gets no value and is named in the note. in_table is set here: a row is in the table if it is
# printed. Spec entry: (method, setting printed, P values, setting of the rows to print).
RU_WL_TAB = {"November": ("Lonestar6 A100, W-large, November runs",
                          [("DDP", "direct", (2, 3), "direct"), ("DDP", "default", (2, 3), "default"),
                           ("FSDP2", "", (1,), ""), ("FSDP2", "direct", (2, 3), "direct"),
                           ("FSDP2", "default", (2, 3), "default")]),
             "October": ("Lonestar6 A100, W-large, October runs",
                         [("DDP", "direct", (3, 6), "direct"), ("DDP", "default", (3, 6), "default"),
                          ("FSDP2", "", (1,), ""), ("FSDP2", "direct", (3, 6), "direct"),
                          ("FSDP2", "default", (3, 6), "default")])}
RU_TAB = [
    ("Lonestar6 CPU", [(BL[b], "", (14, 56, 112), "") for b in BK]),
    ("Stampede3 CPU", [(BL[b], "", (14, 56, 112), "") for b in BK]),
    ("Stampede3 H100, W-small, October runs", [("DDP", "", (2, 4, 8), ""), ("FSDP2", "", (1, 2, 4, 8), ""),
                                               ("Megatron Core", "", (1, 2, 4, 8), ""), ("JAX", "", (1, 2, 4, 8), ""),
                                               ("TP", "", (1, 2, 4, 8), ""), ("PP", "", (2, 4, 8), "")]),
    ("Stampede3 H100, W-small, archived ladder", [("DDP", "", (2, 4, 8), "")]),
    ("Lonestar6 A100, W-small, October runs", [
        ("DDP", "direct", (3, 6), "direct"), ("DDP", "default", (3, 6), "default"),
        ("FSDP2", "direct", (3,), "direct"), ("FSDP2", "default", (3,), "default"),
        ("Megatron Core", "direct", (3, 6), "direct"), ("Megatron Core", "default", (3, 6), "default"),
        ("JAX", "", (3,), ""), ("PP", "", (2, 4), "")]),
    RU_WL_TAB[RU_WLARGE_TABLE],
    ("Stampede3 PVC, W-small, archived ladder", [("DDP", "native", (2, 4, 8), "native"),
                                                 ("DDP", "socket fallback", (2, 4, 8), "socket fallback")]),
]
RU_ORDER = ("DDP", "FSDP2", "Megatron Core", "JAX", "TP", "PP")
RU_TAB_LABEL = dict(RU_LABEL, TP="Tensor parallel")  # shorter than the scorecard's label, so the table fits one column
RU_TAB_BLOCKS = [b_ for b_, _s in RU_TAB]
_ru_ext_line = dict(_ru_ext)
_ru_used, _ru_first_only = set(), []


def _ru_ref_text(blk):
    ref = RU_REF[blk]
    if blk.endswith("CPU"):
        return "serial run", f"{ref['value']:.2f}~s per batch"
    if ref["campaign"] == "archived":
        unit = next(r["rank_unit"] for _, r in _ru_perf if _ == ref["line"])
        what = {"GPU card": "one GPU", "tile": "one tile"}[unit]
    else:
        what = f"one-GPU {ref['identity']['paradigm'].upper()}"
    return what, f"{ref['value']:,.0f} tokens/s".replace(",", "{,}")


RT = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table}[t]", "\\centering",
      "\\caption{Reference efficiency $U$ at each measured scale, steady state.}", "\\label{tab:refeff}",
      "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lll@{}}", "\\toprule",
      "Solution & Setting & $U$ at $P$ \\\\", "\\midrule"]
for i, (blk, spec) in enumerate(RU_TAB):
    if i:
        RT.append("\\midrule")
    what, val = _ru_ref_text(blk)
    RT += [f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{blk}}}}} \\\\", f"Reference & {what} & {val} \\\\"]
    for m_, set_, Ps, key_ in spec:
        cells_ = []
        for P in Ps:
            hit = [x for x in RU_ROWS if x["block"] == blk and x["method"] == m_ and x["setting"] == key_ and x["P"] == P]
            if hit:
                assert len(hit) == 1 and hit[0]["U"] is not None, (blk, m_, key_, P)
                mark_ = ""
                if hit[0]["state"] == "matched, partly not recorded":
                    assert "shape" in hit[0]["match"]["not_recorded"], (blk, m_, key_, P)
                    mark_ = ""  # no dagger: Table IX prints no note; the shape gap is in ref_eff
                cells_.append(f"{P}: {f2(hit[0]['U'])}{mark_}")
                _ru_used.add(id(hit[0]))
                continue
            other = [x for x in RU_ROWS if x["block"] == blk and x["method"] == m_ and x["P"] == P]
            if other:  # this method ran at P only in a first Megatron Core run: no entry, named in the note
                assert all(x["method_run"].get("lane") in RU_SUPERSEDED for x in other), (blk, m_, P)
                _ru_first_only.append((blk, m_, P))
            else:  # N/M: no run of this method at this P anywhere in the block's campaign, platform and workload
                pass  # no N/M cell: Table IX prints only measured entries
        name_ = BL.get(m_.lower(), RU_TAB_LABEL.get(m_, m_)) if blk.endswith("CPU") else RU_TAB_LABEL[m_]
        assert cells_, (blk, m_, set_)
        RT.append(f"{name_} & {set_} & {', '.join(cells_)} \\\\")
for x in RU_ROWS:
    x["in_table"] = id(x) in _ru_used
# every printed entry is one entry of the spec, and every spec entry is printed (a value or N/M) or named in the note
_ru_spec_keys = [(b_, m_, k_, p_) for b_, s_ in RU_TAB for m_, _st, ps_, k_ in s_ for p_ in ps_]
assert len(set(_ru_spec_keys)) == len(_ru_spec_keys)
assert sorted((x["block"], x["method"], x["setting"], x["P"]) for x in RU_ROWS if x["in_table"]) == sorted(
    k_ for k_ in _ru_spec_keys if any((x["block"], x["method"], x["setting"], x["P"]) == k_ for x in RU_ROWS))
assert all(any((x["block"], x["method"], x["setting"], x["P"]) == k_ for x in RU_ROWS)
           or (k_[0], k_[1], k_[3]) in _ru_first_only
           or not any(x["block"] == k_[0] and x["method"] == k_[1] and x["P"] == k_[3] for x in RU_ROWS)
           for k_ in _ru_spec_keys)
# a matched row is left out of the table only for one of three reasons: the first Megatron Core runs (they did not
# train), the W-large campaign the table does not use, or it is not a row of the results table
_ru_wl_other = next(b_ for k_, (b_, _s) in RU_WL_TAB.items() if k_ != RU_WLARGE_TABLE)
_ru_left = [x for x in RU_ROWS if x["U"] is not None and not x["in_table"]]
for x in _ru_left:
    x["not_in_table_because"] = (
        RU_SUPERSEDED[x["method_run"]["lane"]] if x["method_run"].get("lane") in RU_SUPERSEDED
        else f"W-large campaign not printed (RU_WLARGE_TABLE = {RU_WLARGE_TABLE})" if x["block"] == _ru_wl_other
        else "not a row of F.5's usefulness results table (tab_refeff prints the F.5 rows; author, 2026-11-24)"
        if x["block"] in RU_TAB_BLOCKS else None)
assert all(x["not_in_table_because"] for x in _ru_left), [(x["block"], x["method"], x["setting"], x["P"])
                                                           for x in _ru_left if not x["not_in_table_because"]]
# the notes, each built from the rows it describes
# the setting glosses, each only when a row with that setting is printed
_ru_printed_set = {set_ for _b, spec_ in RU_TAB for _m, set_, _p, _k in spec_}
_ru_gloss = [g_ for s_, g_ in (("direct", "Direct: \\texttt{NCCL\\_P2P\\_LEVEL=SYS}"),
                               ("default", "default: NCCL's default settings"),
                               ("socket", "socket: NCCL's socket path forced between the two nodes"),
                               ("host-staged", "host-staged: two-node runs with \\texttt{NCCL\\_NET\\_GDR\\_LEVEL=LOC}"))
             if s_ in _ru_printed_set]
assert _ru_gloss[0].startswith("Direct")
if "host-staged" in _ru_printed_set:
    # the plain archived Stampede3 DDP ladder's two-node run: its legacy manifest omits the NCCL settings (METRICS.md)
    _ru_a8 = max(x["P"] for x in RU_ROWS if x["block"] == "Stampede3 H100, W-small, archived ladder"
                 and x["method"] == "DDP" and x["setting"] == "")
    _ru_gloss.append(f"the other archived {_ru_a8}-GPU DDP run has no NCCL settings on record")
notes_ = ["Entries are $P$: $U$, with $P$ in task slots (CPU), GPUs, or tiles (PVC).", "; ".join(_ru_gloss) + "."]
# measured steps on Lonestar6 A100, W-small: the sentence below is checked against measured_steps of every entry
_ru_b = "Lonestar6 A100, W-small, October runs"
_ru_steps, _ru_p1000 = {}, set()
for x in RU_ROWS:
    if x["block"] == _ru_b and x["in_table"]:
        want = (1000 if x["method"] in ("DDP", "FSDP2") and x["P"] <= 3 and "200 steps" not in x["setting"]
                else 100 if x["method"] == "PP" else 200)
        got = int(float(_ru_ext_line[x["method_run"]["line"]]["measured_steps"]))
        assert got == want, (x["method"], x["setting"], x["P"], got, want)
        _ru_steps[want] = _ru_steps.get(want, 0) + 1
        if want == 1000:
            _ru_p1000.add(x["P"])
assert int(float(_ru_ext_line[RU_REF[_ru_b]["line"]]["measured_steps"])) == 1000 and set(_ru_steps) == {1000, 200, 100}
_ru_200 = any("200 steps" in x["setting"] for x in RU_ROWS if x["block"] == _ru_b and x["in_table"])
notes_.append("Lonestar6 A100, W-small: the reference and the DDP and FSDP2 entries "
              + (f"at {min(_ru_p1000)} GPUs" if len(_ru_p1000) == 1 else f"at up to {max(_ru_p1000)} GPUs")
              + " ran 1,000 measured steps" + (", except where 200 steps is marked" if _ru_200 else "")
              + "; pipeline parallel ran 100 and the rest 200.")
if any("$^\\dagger$" in l_ for l_ in RT):
    notes_.append("$^\\dagger$: model shape not in the run record; matched on tokens per step.")
for blk, m_, Ps_ in sorted({(b_, m_, tuple(sorted(p_ for bb_, mm_, p_ in _ru_first_only if (bb_, mm_) == (b_, m_))))
                            for b_, m_, _p in _ru_first_only}):
    notes_.append(f"{RU_TAB_LABEL[m_]} has no fixed run at {', '.join(map(str, Ps_))} {blk.split(', ')[0]} GPUs (its first "
                  "runs did not train).")
_ru_nm = [x for x in RU_ROWS if x["block"] in RU_TAB_BLOCKS and x["state"] == "no matched reference"]
for blk in sorted({x["block"] for x in _ru_nm}):
    per_ = {}
    for x in _ru_nm:
        if x["block"] == blk:
            f_ = x["match"]["fields"]["sequences_per_unit"]
            per_.setdefault(x["method"], set()).add(f_["method"])
            ref_seq = f_["reference"]
    assert all(len(v) == 1 for v in per_.values())
    parts = [(RU_TAB_LABEL[m_], next(iter(v))) for m_, v in per_.items()]
    wl_ = blk.split(", ")[1]
    notes_.append(f"No matched reference on {wl_}: {parts[0][0]} ran {parts[0][1]:.0f} sequences per GPU"
                  + "".join(f" and {lab_} {n_:.0f}" for lab_, n_ in parts[1:])
                  + f", against {ref_seq:.0f} in the one-GPU run.")
# runs outside the table for want of a matched one-GPU reference, each reason checked against the rows
_ru_out = []
_ru_xl_row = next(x for x in RU_ROWS if x["block"].startswith("Lonestar6 A100, W-xl"))
if _ru_xl_row["state"] == "no reference run":
    _ru_out.append("W-xl")
# the archived Lonestar6 A100 ladder (no one-unit run; ref_eff "no reference run") is not a row of tab_refeff, so the note
# leaves it out
_ru_ds = [x for x in RU_ROWS if x["block"].startswith("DeepSpeed H100")]
if _ru_ds and all(x["state"] == "no matched reference" and "reference_plain_one_unit_run" in x["match"]["failed"]
                  for x in _ru_ds) and "deepspeed" in RU_REF["DeepSpeed H100, W-small, archived ladders"]["identity"]["backend"].lower():
    _ru_out.append("DeepSpeed H100")
if _ru_out:
    notes_.append("No matched one-GPU run, so not in the table: "
                  + (", ".join(_ru_out[:-1]) + " and " + _ru_out[-1] if len(_ru_out) > 1 else _ru_out[0]) + ".")
# methods with no throughput record in a block (GPU blocks; the archived Stampede3 H100 records hold ladders for DDP,
# TP and pipeline parallel only, and other methods ran there outside a ladder, so that block makes no claim)
_ru_unmeasured = []
for blk, _spec in RU_TAB:
    if blk.endswith("CPU") or blk == "Stampede3 H100, W-small, archived ladder":
        continue
    have = {x["method"] for x in RU_ROWS if x["block"] == blk}
    if blk.startswith("Lonestar6 A100, W-large, November"):
        miss = [m_ for m_ in RU_ORDER if m_ not in have and not _ru_use["gpu"][RU_USE_KEY[m_]]["measured"]]
    else:
        miss = [m_ for m_ in RU_ORDER if m_ not in have]
    if miss:
        _ru_unmeasured.append((blk, miss))
if _ru_unmeasured:
    notes_.append("Not measured: " + "; ".join(
        f"{'every method but DDP' if set(miss) == set(RU_ORDER) - {'DDP'} else ', '.join(RU_TAB_LABEL[m_] for m_ in miss)}"
        f" on {blk.rsplit(', ', 1)[0]}" for blk, miss in _ru_unmeasured)
        + ". N/M: not measured.")
N["ref_eff"]["table_notes"] = notes_
N["ref_eff"]["matched_not_in_table"] = [dict(block=x["block"], method=x["method"], setting=x["setting"], P=x["P"],
                                             U=x["U"], why=x["not_in_table_because"]) for x in _ru_left]
RT += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]  # no note; notes_ kept in NUMBERS
(GEN / "tab_refeff.tex").write_text("\n".join(RT) + "\n", encoding="utf-8")


def _ru_sc_cell(k):
    """Scorecard cell for U: the same shading rule as the other columns; N/M where the reference does not match."""
    v = N["ref_eff"]["scorecard"][k]
    return cell(v["U"]) if v["U"] is not None else "N/M"



SC = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.",
      "\\begin{table*}[t]", "\\centering",
      "\\caption{All measures for the CPU libraries and the GPU training methods.}",
      "\\label{tab:scorecard}", "\\footnotesize", "\\setlength{\\tabcolsep}{1.8pt}", "\\renewcommand{\\arraystretch}{1.12}",
      "\\begin{tabular}{@{}lccccccccccclc@{}}", "\\toprule",
      " & Speedup & \\multicolumn{4}{c}{Performance} & Scalability & \\multicolumn{2}{c}{Portability} & \\multicolumn{3}{c}{Sustainability} & Complexity & Usefulness \\\\",
      "\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-12}\\cmidrule(lr){13-13}\\cmidrule(lr){14-14}",
      "Solution & \\shortstack{Steady-\\\\state rank} & \\shortstack{kTok/s\\\\per GPU} & Utilization & $E_{\\mathrm{sess}}$ & $\\rho$ & $S_{\\log}$ & \\shortstack{Compat-\\\\ibility} & $C_{\\mathrm{cons}}$ & $\\eta_{\\mathrm{work}}$ & $\\mathit{PPSE}_{\\mathrm{ss}}$ & $\\mathit{PPSE}_{\\mathrm{sess}}$ & Changes & $U$ \\\\",
      "\\midrule",
      "\\multicolumn{14}{@{}l}{\\emph{CPU libraries (Lonestar6, 112 workers)}} \\\\"]
pk = {"loky": "0; 0", "threading": "0; 0", "dask": "0; +2", "ray": "1; +1"}
tss_l = {b: N["cpu"][f"Lonestar6_{b}_112"]["T_ss"] for b in BK}
for b in BK:
    d = N["cpu"][f"Lonestar6_{b}_112"]
    sl = N["scal_cpu"][f"N=168,K=4|Lonestar6|{b}|complete"]["S_log"]
    cc = N["cons_cpu"][f"{b}|complete"]["clockfree"]
    ew = N["eta_work"].get(f"Lonestar6|{b}", {}).get("eta")
    SC.append(f"{BL[b]} & {rank(tss_l, b)} & -- & -- & {cell(d['E_sess'])} & {cell(d['rho'])} & {cell(sl)} & {cell(1.0)} & "
              f"{cell(cc)} & {cell(ew) if ew is not None else 'N/M'} & N/M & N/M & {pk[b]} & {_ru_sc_cell(b)} \\\\")
N["gpu_scorecard"] = {}
N["gpu_cells"] = {}
# absolute throughput per GPU at the scale of the row (four GPUs on one Stampede3 node; Megatron Core three Lonestar6 GPUs)
_tok_lane = {"DDP": (_ddp_lane, 4), "TP": ("Stampede3 H100 TP (steps-window power)", 4), "PP": (_pp, 4),
             "FSDP2": ("Stampede3 H100 FSDP2", 4), "Megatron Core": (MEG_FIX, MEG_SC), "JAX": ("Stampede3 H100 JAX", 4)}
TOK_GPU = {}
for m_, (lane, sc) in _tok_lane.items():
    r_ = next((r for r in ext_rows("throughput", lane) if float(r["scale"]) == sc), None)
    TOK_GPU[m_] = float(r_["value"]) / sc if r_ else None
# share of peak: model operations per second per GPU over the H100 bf16 dense peak (round7.json item 8: F = 6 N_matmul
# + 12 L T d per token, 989 TFLOP/s); work replicated across GPUs (tensor parallelism) is not credited
FLOP_TOKEN_SMALL = json.loads((ANALYSIS / "round7.json").read_text(encoding="utf-8"))["items"][
    "8_hardware_utilization"]["arithmetic"]["F_per_token"]
H100_PEAK = 989e12
PEAK_SHARE = {m_: (v * FLOP_TOKEN_SMALL / H100_PEAK if v else None) for m_, v in TOK_GPU.items()}
N["peak_share_w_small"] = dict(PEAK_SHARE, flop_per_token=FLOP_TOKEN_SMALL, peak_tflops=989)
# self-check: on the GPU scorecard rows U is the row's tokens/s per GPU over the reference's tokens/s, exactly,
# and within the rounding of the printed kTok/s per GPU
for m_, (lane_, sc_) in _tok_lane.items():
    u_ = RU_SC[m_]
    assert u_["method_run"]["lane"] == lane_ and u_["P"] == sc_, (m_, lane_, sc_)
    x_ref = u_["reference"]["value"]
    assert abs(u_["U"] - TOK_GPU[m_] / x_ref) < 1e-12, m_
    assert abs(u_["U"] - round(TOK_GPU[m_] / 1000) * 1000 / x_ref) <= 500 / x_ref + 1e-12, m_
# Table XII S_log on the basis of the row's other cells: one Stampede3 H100 node, 1 to 4
# GPUs; pipeline parallelism 2 to 4 stages (factor 2 of its metered ladder). Same no-credit rule as ext_slog and
# N["scal_gpu"]; the full ladders stay in Table VI and Section V (N["scal_gpu"], N["ext2610"] and sl_m are unchanged).
def slog_span(eff, kmax):
    best, pts = 1.0, [(1, 1.0)]
    for k in sorted(k_ for k_ in eff if k_ <= kmax):
        e, hi = eff[k]
        pts.append((k, e if k * hi > best else 0.0))
        best = max(best, k * e)
    return sum(0.5 * (a + b) * math.log2(pb / pa) for (pa, a), (pb, b) in zip(pts, pts[1:])) / math.log2(pts[-1][0])


def _ext_eff(lane):
    return {int(float(r["scale_factor"])): (float(r["value"]), float(r["ci_high"]))
            for r in ext_rows("weak_efficiency", lane) + ext_rows("strong_efficiency", lane)}


def _perf_eff(lane):
    return {k: (e, weak_hi[lane].get(k, e)) for k, e in weak[lane].items()}


SL_NODE = {"DDP": slog_span(_perf_eff("Stampede3 H100"), 4), "FSDP2": slog_span(_ext_eff("Stampede3 H100 FSDP2"), 4),
           "Megatron Core": slog_span(_ext_eff(MEG_FIX), 4), "JAX": slog_span(_ext_eff("Stampede3 H100 JAX"), 4),
           "TP": slog_span(_perf_eff("Stampede3 H100 TP"), 4),
           "PP": slog_span(_ext_eff("Stampede3 H100 PP (microbatched, metered)"), 2)}
assert abs(SL_NODE["Megatron Core"] - ext_slog(MEG_FIX)) < 1e-12  # its fixed runs stop at four GPUs: value unchanged
N["slog_one_node"] = dict(SL_NODE, span="Stampede3 H100, one node: 1 to 4 GPUs; pipeline parallelism 2 to 4 stages")
GROUPS = [("Data-parallel implementations: every GPU holds the whole model", ["DDP", "FSDP2", "Megatron Core", "JAX"]),
          ("Model-splitting methods", ["TP", "PP"])]
for title, members in GROUPS:
    SC += ["\\midrule", f"\\multicolumn{{14}}{{@{{}}l}}{{\\emph{{GPU training methods. {title}}}}} \\\\"]
    for fr in members:
        d = N["port"][fr]
        ch = int(cx[fr]["distinct_interventions"]) + CX_EXTRA.get(fr, 0)
        pk_n = n_packages(cx[fr]["dependencies"])
        g_ = N["gpu_ppse"][fr]
        pss, pse = g_["PPSE_ss"], g_["PPSE_sess"]
        if fr == "PP" and pss is None:  # Lonestar6 microbatched ladder, four stages against two
            pss = N["pp_ls6"]["PPSE_ss"]
        if fr in ("DDP", "TP", "PP"):
            sl_v = [min(sl_m[fr]), max(sl_m[fr])] if len(sl_m[fr]) > 1 else sl_m[fr][0]
            sl_txt = rng(sl_m[fr])
            cc_v = {"DDP": N["cons_gpu"]["x4"], "TP": N["cons_gpu"]["tp_x4"], "PP": N["cons_gpu"].get("pp_x2")}[fr]
        elif fr == "Megatron Core":  # fixed Lonestar6 ladder; one valid platform, so no consistency
            sl_v = ext_slog(MEG_FIX)
            sl_txt, cc_v = (cell(sl_v) if sl_v is not None else "N/M"), None
        else:
            x = N["ext2610"].get(fr, {})
            sl_v = x.get("S_log")
            sl_txt, cc_v = (cell(sl_v) if sl_v is not None else "N/M"), x.get("cons_x4")
        sl_v = SL_NODE[fr]  # Table XII: one Stampede3 H100 node; cc_v above is unchanged
        sl_txt = cell(sl_v)
        capc = lambda v: (cell(v) if v is not None else "N/M")  # noqa: E731
        nat_cfg = N["port_configs"][fr]["native_share"]  # per configuration: independent of how often a run was retried
        mid = (f"{sl_txt} & {cell(nat_cfg)} & {cell(cc_v) if cc_v is not None else 'N/M'} & -- & "
               f"{capc(pss)} & {capc(pse)}")
        gp = gpu_perf.get(fr) if fr != "PP" else N["gpu_perf_pp"]
        es, rh = (gp.get("E_sess"), gp.get("rho")) if gp else (None, None)
        tk = TOK_GPU.get(fr)
        N["gpu_scorecard"][fr] = dict(changes=ch, packages=pk_n)
        N["gpu_cells"][fr] = dict(rank=(gp or {}).get("rank"), tok_s_gpu=tk, peak_share=PEAK_SHARE.get(fr), native_cfg=nat_cfg, E_ss=(gp or {}).get("E_ss"), E_sess=es, rho=rh, PPSE_ss=pss,
                                  PPSE_sess=pse, C_cons=cc_v, S_log=sl_v, S_log_text=sl_txt,
                                  platform=(gp or {}).get("platform", "Stampede3 H100, 4 GPUs"))
        tk_txt = f"{tk / 1000:.0f}" if tk else "N/M"
        rk_txt = (f"{gp['rank']}{'=' if gp.get('tied') else ''}" if gp and gp.get("rank") else "--")
        sh_ = PEAK_SHARE.get(fr)
        SC.append(f"{FRL[fr]} & {rk_txt} & {tk_txt} & {cell(sh_) if sh_ is not None else 'N/M'} & {capc(es)} & {capc(rh)} & {mid} & "
                  f"{ch}; {'+' if pk_n else ''}{pk_n} & {_ru_sc_cell(fr)} \\\\")
SC += ["\\bottomrule", "\\end{tabular}",
       r"\par\vspace{3pt}\footnotesize\raggedright Values above 1 take the shade of 1, and a range takes the shade of its midpoint. $S_{\log}$ runs from one GPU to four on one Stampede3 node (two to four stages for pipeline parallelism); Table~\ref{tab:scal} gives every full ladder. Utilization is model FLOPs utilization (share of peak) against the H100's 989~TFLOP/s bf16 peak. Compatibility is the per-configuration native share: the fraction of configurations with a run that completed without site changes or fallback paths. ``='' marks overlapping 95\% intervals. N/M: not measured; a dash: does not apply.",
       "\\end{table*}"]
(GEN / "tab_scorecard.tex").write_text("\n".join(SC) + "\n", encoding="utf-8")
(GEN / "tab_scorecard_gpu.tex").unlink(missing_ok=True)
N["gpu_scorecard"]["DDP"].update(S_log_min=min(sl_ddp), S_log_max=max(sl_ddp), PPSE_ss_min=ppse_ss)
for m_ in ("DDP", "TP", "PP"):
    N["gpu_scorecard"][m_].update(S_log_range=[min(sl_m[m_]), max(sl_m[m_])], PPSE_sess_8gpu=ppse_sess[m_])

# ======================================================= W-large: a compute-bound workload on Lonestar6 A100
# 705M parameters, 1 GPU, 3 GPUs on one node and 6 GPUs on two nodes, three runs per scale, every node metered.
# Model FLOPs per token (matmuls, forward and backward): 6 N_matmul + 12 L T d, N_matmul = L (4 d^2 + 8 d^2) + d V.
A100_PEAK = 312e12
LG = {"DDP": "Lonestar6 A100 W-large DDP", "FSDP2": "Lonestar6 A100 W-large FSDP2",
      "Megatron Core": "Lonestar6 A100 W-large Megatron Core", "TP": "Lonestar6 A100 W-large TP"}
_Ld, _LL, _LV, _LT = 1536, 24, 8192, 1024
FLOP_TOKEN_LARGE = 6 * (_LL * 12 * _Ld * _Ld + _Ld * _LV) + 12 * _LL * _LT * _Ld
N["large"] = {"flop_per_token": FLOP_TOKEN_LARGE, "methods": {}}


def _row(rt, lane, **kw):
    for r in ext_rows(rt, lane):
        if all(abs(float(r[k]) - v) < 1e-9 for k, v in kw.items()):
            return r
    return None


# default NCCL, and the same runs with one site change (NCCL_P2P_LEVEL=SYS: direct peer copies between the node's
# GPUs, which sit on two sockets; probe job 3533459); both share the default one-GPU runs
LGP = {m_: lane + " (P2P)" for m_, lane in LG.items()}


def _large(lanes):
    out = {}
    for m_, lane in lanes.items():
        d_ = {}
        if _row("throughput", lane, scale=1) is None:
            continue
        for P_ in (1, 3, 6):
            t = _row("throughput", lane, scale=P_)
            if t is None:
                continue
            e = _row("weak_efficiency", lane, scale_factor=P_) if P_ > 1 else None
            en = _row("energy", lane, scale=P_)
            se = _row("session", lane, scale=P_)
            d_[P_] = dict(tok_s_gpu=float(t["value"]) / P_, mem_gib=float(t["max_memory_gib"]),
                          E=float(e["value"]) if e else 1.0, E_min=float(e["run_min"]) if e else None,
                          E_max=float(e["run_max"]) if e else None,
                          E_sess=float(se["E_sess"]) if se and se.get("E_sess") else None,
                          PPSE_ss=float(en["PPSE_ss"]) if en and en.get("PPSE_ss") else None,
                          PPSE_sess=float(en["PPSE_sess"]) if en and en.get("PPSE_sess") else None,
                          w_gpu=float(en["steps_w"]) / P_ if en else None)
            d_[P_]["util"] = d_[P_]["tok_s_gpu"] * FLOP_TOKEN_LARGE / A100_PEAK
            if d_[P_]["E_sess"] is not None:
                d_[P_]["rho"] = d_[P_]["E_sess"] / d_[P_]["E"]
        d_["S_log"] = ext_slog(lane)
        out[m_] = {str(k): v for k, v in d_.items()}
    return out


N["large"]["default"] = _large(LG)
N["large"]["methods"] = _large(LGP)
if not N["large"]["methods"]:  # before the site-change runs exist
    N["large"]["methods"] = N["large"]["default"]
# rank within W-large by efficiency at 3 GPUs, the largest scale every method reached; ties where run ranges overlap
_lm = N["large"]["methods"]
_ord = sorted((m_ for m_ in _lm if "3" in _lm[m_]), key=lambda m_: -_lm[m_]["3"]["E"])
for i, m_ in enumerate(_ord):
    prev = _lm[_ord[i - 1]]["3"] if i else None
    cur = _lm[m_]["3"]
    tie = prev is not None and cur["E_max"] >= prev["E_min"]
    cur["rank"] = prev["rank"] if tie else i + 1
N["large"]["rank_order"] = _ord
N["large"]["site_gain_E3"] = {m_: _lm[m_]["3"]["E"] / N["large"]["default"][m_]["3"]["E"]
                              for m_ in _lm if "3" in _lm[m_] and "3" in N["large"]["default"].get(m_, {})}
# a bandwidth model of the W-large data-parallel step at three GPUs: each GPU sends
# 2(P-1)/P of the fp32 gradients per all-reduce at the probe's bus bandwidth (job 3533459), against the one-GPU step time
_LG_PARAMS = 705_133_568
_grad_b = 4 * _LG_PARAMS
_sent = 2 * (3 - 1) / 3 * _grad_b
_t_comp = 4096 / _lm["DDP"]["1"]["tok_s_gpu"] if "DDP" in _lm else None
if _t_comp:
    _bw = {"default": (0.9e9, 1.9e9), "direct": (11.8e9, 14.9e9)}
    _ex = {k: (_sent / hi, _sent / lo) for k, (lo, hi) in _bw.items()}
    N["large"]["exchange_model"] = dict(
        grad_GB=_grad_b / 1e9, sent_per_gpu_GB=_sent / 1e9, t_compute_s=_t_comp,
        t_exchange_default_s=list(_ex["default"]), t_exchange_direct_s=list(_ex["direct"]),
        E_pred_default=[_t_comp / (_t_comp + _ex["default"][1]), _t_comp / (_t_comp + _ex["default"][0])],
        E_pred_direct_no_overlap=[_t_comp / (_t_comp + _ex["direct"][1]), _t_comp / (_t_comp + _ex["direct"][0])],
        E_pred_direct_full_overlap=[_t_comp / max(_t_comp, _ex["direct"][1]), _t_comp / max(_t_comp, _ex["direct"][0])])
_xl = _row("throughput", "Lonestar6 A100 W-xl FSDP2", scale=3)
N["large"]["xl_fsdp2_3"] = (dict(tok_s_gpu=float(_xl["value"]) / 3, mem_gib=float(_xl["max_memory_gib"]),
                                 n_runs=int(_xl["n_runs"])) if _xl else None)
_xlf = ANALYSIS.parent / "runs_2026-10" / "lonestar6" / "ext_xl_ddp_ls6_3"
N["large"]["xl_ddp_3_failed"] = (sum(1 for r in _xlf.iterdir() if (r / "failure_report.json").exists())
                                 if _xlf.is_dir() else None)


# W-small data parallelism at 6 GPUs over two Lonestar6 nodes: default NCCL against the socket path forced
_fd = _row("throughput", "Lonestar6 A100 DDP 6 GPUs (default)", scale=6)
_fs = _row("throughput", "Lonestar6 A100 DDP 6 GPUs (socket)", scale=6)
N["ls6_fallback"] = (dict(default_tok_s=float(_fd["value"]), socket_tok_s=float(_fs["value"]),
                          slowdown=float(_fd["value"]) / float(_fs["value"]), n_runs=int(_fs["n_runs"]))
                     if _fd and _fs else None)


def _f(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


if _lm:
    _ld = N["large"]["default"]
    LT = ["% Generated by paper_v2/scripts/v2_metrics.py; do not edit by hand.", "\\begin{table*}[t]", "\\centering",
          "\\caption{The W-large workload (705 million parameters) on Lonestar6 A100, with default settings and with "
          "direct copies between the node's GPUs.}",
          "\\label{tab:large}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.6pt}",
          "\\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}", "\\toprule",
          " & \\multicolumn{2}{c}{One GPU} & \\multicolumn{6}{c}{Three GPUs, one node} & "
          "\\multicolumn{4}{c}{Six GPUs, two nodes} & \\\\",
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}\\cmidrule(lr){10-13}",
          " & & & \\multicolumn{2}{c}{$E_{\\mathrm{ss}}$} & & & & & \\multicolumn{2}{c}{$E_{\\mathrm{ss}}$} & & & \\\\",
          "\\cmidrule(lr){4-5}\\cmidrule(lr){10-11}",
          "Method & Tokens/s & Share of peak & Default & Direct & Rank & $\\rho$ & $\\mathit{PPSE}_{\\mathrm{ss}}$ & W per GPU & "
          "Default & Direct & $\\mathit{PPSE}_{\\mathrm{ss}}$ & $\\mathit{PPSE}_{\\mathrm{sess}}$ & Peak GiB \\\\",
          "\\midrule"]
    for m_ in ("DDP", "FSDP2", "Megatron Core", "TP"):
        if m_ not in _lm:
            continue
        a, b, c = _lm[m_].get("1", {}), _lm[m_].get("3", {}), _lm[m_].get("6", {})
        bd, cd = _ld.get(m_, {}).get("3", {}), _ld.get(m_, {}).get("6", {})
        rk = b.get("rank")
        tied = rk is not None and sum(1 for x in _lm.values() if x.get("3", {}).get("rank") == rk) > 1
        mem = max(x.get("mem_gib", 0) for x in (a, b, c, bd, cd) if x)
        LT.append(f"{'TP (MLP split)' if m_ == 'TP' else m_} & {a.get('tok_s_gpu', 0):,.0f} & {100 * a.get('util', 0):.0f}\\% & "
                  f"{_f(bd.get('E'))} & {_f(b.get('E'))} & {rk}{'=' if tied else ''} & {_f(b.get('rho'))} & "
                  f"{_f(b.get('PPSE_ss'))} & {_f(b.get('w_gpu'), 0)} & {_f(cd.get('E'))} & {_f(c.get('E'))} & "
                  f"{_f(c.get('PPSE_ss'))} & {_f(c.get('PPSE_sess'))} & {_f(mem, 1)} \\\\")
    LT += ["\\bottomrule", "\\end{tabular}",
           r"\par\vspace{3pt}\footnotesize\raggedright Three runs per scale. Tokens/s and share of peak are per GPU on one GPU, against the A100's 312~TFLOP/s bf16 peak. Default: NCCL's default settings; Direct: \texttt{NCCL\_P2P\_LEVEL=SYS}. Rank, $\rho$, PPSE and power come from the direct runs, with rank by $E_{\mathrm{ss}}$ at three GPUs and ``='' for overlapping run ranges. A dash: not run (TP stays inside one node). Peak GiB is the largest per-GPU allocation at any scale.",
           "\\end{table*}"]
    (GEN / "tab_large.tex").write_text("\n".join(LT) + "\n", encoding="utf-8")

# reanalysis of the existing records (code/analysis/round7_reanalysis.py): loss audit, coverage per
# configuration, CPU spread and rank stability, GPU per-scale spread, S_log variants, start-up seconds, absolute
# throughput and hardware utilization
_r7 = ANALYSIS / "round7.json"
if _r7.exists():
    N["round7"] = json.loads(_r7.read_text(encoding="utf-8"))["items"]
# one further Lonestar6 CPU allocation (code/analysis/cpu_r7_analysis.py): the dense worker ladder
# (1, 2, 4, 7, 14, 28, 56, 112) against the four-point ladder, and sessions of 16 batches against 4 at 112 workers
_c7 = ANALYSIS / "cpu_r7.json"
if _c7.exists():
    c7 = json.loads(_c7.read_text(encoding="utf-8"))
    lad = c7["ladder"]
    N["cpu_r7"] = dict(
        ladder=lad, k16=c7["k16"],
        slog_max_abs_diff=max(abs(r[f"S_log_dense_{iv}"] - r[f"S_log_sparse_{iv}"]) for r in lad.values()
                              for iv in ("ss", "sess")),
        E_ss_min_to_14=min(v["E_ss"] for r in lad.values() for P_, v in r["points"].items() if int(P_) <= 14),
        rho_k4=[min(r["k4"]["rho"] for r in c7["k16"].values()), max(r["k4"]["rho"] for r in c7["k16"].values())],
        rho_k16=[min(r["k16"]["rho"] for r in c7["k16"].values()), max(r["k16"]["rho"] for r in c7["k16"].values())],
        sess_rank_k16=sorted(c7["k16"], key=lambda b: -c7["k16"][b]["k16"]["E_sess"]),
        sess_rank_k4=sorted(c7["k16"], key=lambda b: -c7["k16"][b]["k4"]["E_sess"]),
        gated_sess_112=sorted(b for b, r in lad.items() if 112 in r.get("gated_dense_sess", [])))
# reanalysis of the existing GPU records (code/analysis/stats_r8.py): t-based intervals beside the bootstrap,
# no-credit decisions and scorecard ties under both, run-to-run spread, start-up and per-step time
_s8 = ANALYSIS / "stats_r8.json"
if _s8.exists():
    s8 = json.loads(_s8.read_text(encoding="utf-8"))
    _x4 = {"DDP": "Stampede3 H100 DDP (whole-run timing)", "TP": "Stampede3 H100 TP (steps-window power)",
           "FSDP2": "Stampede3 H100 FSDP2", "Megatron Core": "Stampede3 H100 Megatron Core (fixed)",
           "JAX": "Stampede3 H100 JAX", "PP": "Stampede3 H100 PP (microbatched, metered)"}
    _sc = {m_: ("4" if m_ == "PP" else "4") for m_ in _x4}
    N["stats_r8"] = dict(
        no_credit=s8["no_credit_summary"], ties_same=s8["ties_x4"]["same"], ranks_t=s8["ties_x4"]["t"],
        cv_s3_h100=s8["cv_by_platform"]["Stampede3 H100"],
        rho_x4_10000={m_: s8["startup"][l_][_sc[m_]]["rho_10000"] for m_, l_ in _x4.items()},
        rho_x4_measured={m_: s8["startup"][l_][_sc[m_]]["rho_measured_length"] for m_, l_ in _x4.items()},
        T0_x4={m_: s8["startup"][l_][_sc[m_]]["T0"] for m_, l_ in _x4.items()})
    N["stats_r8"]["rho_x4_10000_range"] = [min(N["stats_r8"]["rho_x4_10000"].values()),
                                           max(N["stats_r8"]["rho_x4_10000"].values())]
# scaling exponents of the new Stampede3 H100 ladders (FSDP2 and JAX to eight GPUs, the fixed Megatron Core to four)
for m_, lane in (("FSDP2", "Stampede3 H100 FSDP2"), ("JAX", "Stampede3 H100 JAX"),
                 ("Megatron Core", "Stampede3 H100 Megatron Core (fixed)")):
    _w = {float(r["scale_factor"]): float(r["value"]) for r in ext_rows("weak_efficiency", lane)}
    if _w:
        _k = max(_w)
        N["alpha"][lane] = alpha(_k, _w[_k])
(GEN / "NUMBERS_v2.json").write_text(json.dumps(N, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
print("v2 metrics written")
print("alpha", {k: round(v, 3) for k, v in N["alpha"].items()})
print("karp-flatt", {k: {P: round(x, 4) for P, x in v.items()} for k, v in N["karp_flatt"].items()})
print("granularity", {k: round(v, 3) for k, v in N["granularity"].items()})
print("stats_r8", {k: v for k, v in N.get("stats_r8", {}).items() if k != "no_credit"})
print("cons_gpu", {k: round(v, 3) for k, v in N["cons_gpu"].items()})
print("port", {k: (round(v['cov_native'], 3), round(v['cov_completed'], 3)) for k, v in N["port"].items()})
print("scal_gpu", {k: (round(v['S_log'], 3), round(v['beta'], 3)) for k, v in N["scal_gpu"].items()})
print("use LS6", {k: (round(v['tau'], 1), v['Hstar'] and round(v['Hstar'], 1), {h: round(u, 3) for h, u in v['U'].items()}) for k, v in N["use"].items() if k.startswith("Lonestar6")})
print("identity max diff", N["identity_max_abs_diff"])
print("eta_work", {k: round(v['eta'], 3) for k, v in N["eta_work"].items()})
print("N=56 gated", {k: v['gated'] for k, v in N['scal_cpu'].items() if k.startswith('N=56') and v['gated']})
print("S_log cpu 168", {k.split('|', 2)[2]: round(v['S_log'], 3) for k, v in N['scal_cpu'].items() if k.startswith('N=168,K=4|Lonestar6')})
