# Read-only computation of every candidate usefulness definition.
# Reads the data files named in SRC; writes computed_values.json and computed_values.txt beside this script.
# Run: python -I compute_usefulness.py
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
SRC = {
    "use": BASE / "runs_2026-11" / "analysis" / "usefulness_method_2026-11-22.json",
    "t19": BASE / "runs_2026-11" / "analysis" / "results_tompecs_2026-11-19.json",
    "cpu": BASE / "derived" / "cpu_metrics.csv",
    "gperf": BASE / "derived" / "gpu_performance.csv",
    "gext": BASE / "derived" / "gpu_ext2610.csv",
    "score": BASE.parent / "code" / "paper" / "scorecard_data.json",
    "tab_large": BASE.parent / "paper_values" / "generated" / "tab_large.tex",
    "tab_score": BASE.parent / "paper_values" / "generated" / "tab_scorecard.tex",
    "pcs": (BASE / "earlier_campaigns" / "raw" / "cpu_study" / "revision_r1" / "revision" / "evidence_tables"
            / "original_primary" / "policy_case_summary.csv"),
}
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
OUT = {}
LINES = []


def say(s=""):
    LINES.append(s)


def ci(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return dict(n=n, mean=m, lo=None, hi=None)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    h = T95[n] * sd / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h)


def fm(d, k=3):
    if d is None:
        return "not measured"
    if isinstance(d, dict):
        if d.get("lo") is None:
            return f"{d['mean']:.{k}f}"
        return f"{d['mean']:.{k}f} [{d['lo']:.{k}f}, {d['hi']:.{k}f}]"
    return f"{d:.{k}f}"


def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


use = json.loads(SRC["use"].read_text(encoding="utf-8"))
t19 = json.loads(SRC["t19"].read_text(encoding="utf-8"))
cpu = list(csv.DictReader(SRC["cpu"].open(encoding="utf-8")))
gperf = list(csv.DictReader(SRC["gperf"].open(encoding="utf-8")))
gext = list(csv.DictReader(SRC["gext"].open(encoding="utf-8")))
score = json.loads(SRC["score"].read_text(encoding="utf-8"))
pcs = list(csv.DictReader(SRC["pcs"].open(encoding="utf-8")))

LS6, SPR = "Lonestar6 (AMD EPYC 7763)", "Stampede3 SPR (Xeon Max 9480)"
LIBS = [("loky", "Loky"), ("threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")]
GM = [("ddp", "DDP"), ("fsdp2", "FSDP2"), ("megatron", "Megatron Core"), ("tp", "TP")]

# ------------------------------------------------------------------ CPU, main campaign (cpu_metrics.csv)
say("=== CPU main campaign, case N=168,K=4 (analysis/cpu_metrics.csv, strong_scaling rows) ===")
OUT["cpu_main"] = {}
for plat in (LS6, SPR):
    for b, lib in LIBS:
        for P in (14, 56, 112):
            rec = {}
            for bd in ("resident", "complete"):
                r = [x for x in cpu if x["row_type"] == "strong_scaling" and x["platform"] == plat
                     and x["case"] == "N=168,K=4" and x["boundary"] == bd and x["backend"] == b and int(x["P"]) == P][0]
                T1, TP = float(r["T1_s"]), float(r["TP_s"])
                rec[bd] = dict(T1=T1, TP=TP, U_common=T1 / (P * TP), E_file=float(r["efficiency"]),
                               U_net_saturating=max(0.0, T1 - TP) / (T1 - T1 / P), one_minus_ratio=1 - TP / T1)
            OUT["cpu_main"][f"{plat}|{lib}|{P}"] = rec
            if P == 112:
                c = rec["complete"]
                say(f"{plat} {lib} P=112: T_serial {c['T1']:.2f} s, T_P {c['TP']:.2f} s, note A U_sess {c['U_common']:.4f} "
                    f"(file E_sess {c['E_file']:.4f}, diff {c['U_common'] - c['E_file']:.1e}); U_ss {rec['resident']['U_common']:.4f}; "
                    f"saturating U_net {c['U_net_saturating']:.4f}; 1 - T_P/T_ref {c['one_minus_ratio']:.4f}")

# ------------------------------------------------------------------ U* (re-implementation of v2_metrics.py lines 381-411)
say()
say("=== U* per selection strategy (policy_case_summary.csv + cpu_metrics.csv calibration_cost and strong_scaling rows) ===")
Rp = {}
for r in pcs:
    Rp[(r["system"], r["policy"])] = Rp.get((r["system"], r["policy"]), 0.0) + float(r["mean_seconds_equal_cohorts"])
cost = {}
for r in cpu:
    if r["row_type"] == "calibration_cost" and r.get("policy_file_name"):
        cost[(r["platform"], r["policy_file_name"])] = float(r["profile_node_s"])
POL = [("fixed", "Default: fixed Loky, 14 workers"), ("fresh", "One-case"), ("steady", "Steady-state"), ("phase", "Full-model")]
OUT["U_star"] = {}
for plat, sysname in ((LS6, "ls6"), (SPR, "stampede3")):
    Rs = {p: Rp[(sysname, p)] for p, _ in POL}
    oracle = 0.0
    for case in ("N=56,K=1", "N=56,K=4", "N=168,K=1", "N=168,K=4"):
        rows = [r for r in cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
                and r["boundary"] == "complete" and r["case"] == case]
        cand = [float(r["TP_s"]) for r in rows] + [float(rows[0]["T1_s"])]
        oracle += min(cand)
    Rstar = min(oracle, min(Rs.values()))
    for p, lab in POL:
        C = 0.0 if p == "fixed" else cost[(plat, p)]
        U = {H: H * Rstar / (C + H * Rs[p]) for H in (1, 10, 100, 1000)}
        Hs = None if p == "fixed" else C / (Rs["fixed"] - Rs[p])
        OUT["U_star"][f"{plat}|{p}"] = dict(label=lab, C=C, R=Rs[p], Rstar=Rstar, tau=C / Rs[p], Hstar=Hs, U=U)
        say(f"{plat} {lab}: C {C:.0f}, R {Rs[p]:.1f}, R* {Rstar:.1f}, tau {C / Rs[p]:.1f}, H* {('-' if Hs is None else f'{Hs:.1f}')}, "
            f"U*(10) {U[10]:.3f}, U*(100) {U[100]:.3f}, U*(1000) {U[1000]:.3f}")
# tasks per four-case trace and tasks at H*
trace_tasks = 168 * 4 + 56 * 4 + 168 + 56
OUT["U_star"]["tasks_per_trace"] = trace_tasks
say(f"tasks per four-case trace: {trace_tasks}; Lonestar6 one-case H* x tasks = "
    f"{OUT['U_star'][LS6 + '|fresh']['Hstar'] * trace_tasks:.0f}")
tc = t19["gpu"]["testing_cost"]
C19, R19 = tc["C_node_s"], tc["1000_steps"]["R"]
hs19 = {k: C19 / (v["R_default"] - R19) for k, v in tc["1000_steps"]["horizons"].items()}
OUT["U_star_gpu_1119"] = dict(C=C19, R=R19, recommendation=tc["recommendation"],
                              U10=10 * R19 / (C19 + 10 * R19), U100=100 * R19 / (C19 + 100 * R19),
                              U1000=1000 * R19 / (C19 + 1000 * R19), Hstar_vs_each_default=hs19)
say(f"GPU 11-19 strategy across 4 methods x 2 settings (results_tompecs_2026-11-19.json): C {C19:.1f}, R = R* {R19:.1f}, "
    f"pick {tc['recommendation']}, U*(10) {OUT['U_star_gpu_1119']['U10']:.3f}, U*(100) {OUT['U_star_gpu_1119']['U100']:.3f}, "
    f"U*(1000) {OUT['U_star_gpu_1119']['U1000']:.3f}; H* against each method's default: "
    + ", ".join(f"{k} {v:.3f}" for k, v in hs19.items()))

# ------------------------------------------------------------------ GPU W-large, 11-22 whole-job task times
say()
say("=== GPU W-large on Lonestar6, 11-22 runs (usefulness_method_2026-11-22.json), task = 12,288,000 tokens, node-s ===")
G = use["gpu"]
Rref = G["ddp"]["job_node_s_per_candidate"]["1g_default"]["values"]
OUT["gpu_large"] = {"R_ref_ddp_1gpu": ci(Rref)}
say(f"R_ref (DDP, 1 GPU): {fm(ci(Rref), 1)}")
for key, name in GM:
    g = G[key]
    J = {c: v["values"] for c, v in g["job_node_s_per_candidate"].items()}
    X = {c: v["values"] for c, v in g["tok_s_per_candidate"].items()}
    own1 = J["1g_default"]
    rec = {"R_1gpu_own": ci(own1), "reading1": dict(C=g["C"], R=g["R"]["mean"], Rstar=g["R_star"]["mean"],
                                                   R_default=g["R_default"]["mean"], U10=g["U10"]["mean"],
                                                   U100=g["U100"]["mean"], recommendation=g["recommendation"])}
    for n in (2, 3):
        fx = g["fixed_gpu_count"][f"{n}g"]
        C = fx["C"]
        d, a = J[f"{n}g_default"], J[f"{n}g_SYS"]
        md, ma = sum(d) / 3, sum(a) / 3
        rec_sel = J[fx["recommendation"]]
        best = a if ma < md else d
        o = dict(C=C, recommendation=fx["recommendation"], hindsight_best=fx["hindsight_best"],
                 R_default=ci(d), R_alt=ci(a), R_sel=ci(rec_sel),
                 # D3: R*/R_default, hindsight best over the two candidates
                 D3=ci([b / x for b, x in zip(best, d)]), D3_of_means=min(ma, md) / md,
                 # D7: min(1, R_alt/R_default)
                 D7_ratio=ci([y / x for x, y in zip(d, a)]), D7=min(1.0, ma / md),
                 D7_steady=ci([x / y for x, y in zip(X[f"{n}g_default"], X[f"{n}g_SYS"])]),
                 # H*
                 Hstar=(C / (md - sum(rec_sel) / 3)) if md - sum(rec_sel) / 3 > 0 else None,
                 Hstar_alt=(C / (md - ma)) if md > ma else None,
                 # D1 current U(H), fixed count
                 D1={H: ci([H * b / (C + H * r) for b, r in zip(best, rec_sel)]) for H in (1, 10, 100)},
                 # D5 payoff
                 D5=ci([max(0.0, (x - r - C) / x) for x, r in zip(d, rec_sel)]),
                 D5_unclamped=ci([(x - r - C) / x for x, r in zip(d, rec_sel)]),
                 D5_H10=ci([max(0.0, 1 - (r + C / 10) / x) for x, r in zip(d, rec_sel)]),
                 # cost-inclusive form of D7: min(1, (R_sel + C/H)/R_default)
                 A1=ci([min(1.0, (r + C) / x) for x, r in zip(d, rec_sel)]),
                 A10=ci([min(1.0, (r + C / 10) / x) for x, r in zip(d, rec_sel)]),
                 # D6
                 D6={H: ci([1 - (r + (C / H if H else 0.0)) / q for r, q in zip(rec_sel, Rref)]) for H in (1, 10, 0)},
                 D6_saturating={H: ci([max(0.0, q - (r + (C / H if H else 0.0))) / (q - q / n) for r, q in zip(rec_sel, Rref)])
                                for H in (1, 10, 0)},
                 # D4
                 D4={H: ci([q / (n * (r + (C / H if H else 0.0))) for r, q in zip(rec_sel, Rref)]) for H in (1, 10, 0)},
                 D4_default=ci([q / (n * x) for x, q in zip(d, Rref)]),
                 D4_ownref={H: ci([q / (n * (r + (C / H if H else 0.0))) for r, q in zip(rec_sel, own1)]) for H in (1, 10, 0)},
                 break_even_H_vs_ref=None)
        mr, mq = sum(rec_sel) / 3, sum(Rref) / 3
        if mq > mr:
            o["break_even_H_vs_ref"] = C / (mq - mr)
        rec[f"{n}g"] = o
        hs_txt = "never" if o["Hstar"] is None else format(o["Hstar"], ".3f")
        be_txt = "never (not faster in the mean)" if o["break_even_H_vs_ref"] is None else format(o["break_even_H_vs_ref"], ".2f")
        say(f"{name} {n} GPUs: C {C:.1f}; R_default {fm(o['R_default'], 1)}; R_SYS {fm(o['R_alt'], 1)}; pick {fx['recommendation']}")
        say(f"   D3 R*/R_default {fm(o['D3'])} (of means {o['D3_of_means']:.3f}); D7 min(1,R_alt/R_default) {o['D7']:.3f}, per-round ratio {fm(o['D7_ratio'])}; "
            f"steady tok/s default/SYS {fm(o['D7_steady'])}; H* {hs_txt}")
        say(f"   D1 U(1) {fm(o['D1'][1])}, U(10) {fm(o['D1'][10])}, U(100) {fm(o['D1'][100])}")
        say(f"   D5 payoff {fm(o['D5'])} (unclamped {fm(o['D5_unclamped'])}); H=10 {fm(o['D5_H10'])}; cost-inclusive A(1) {fm(o['A1'])}, A(10) {fm(o['A10'])}")
        say(f"   D6 U_net H=1 {fm(o['D6'][1])}, H=10 {fm(o['D6'][10])}, H=inf {fm(o['D6'][0])}; saturating H=inf {fm(o['D6_saturating'][0])}")
        say(f"   D4 common ref H=1 {fm(o['D4'][1])}, H=10 {fm(o['D4'][10])}, H=inf {fm(o['D4'][0])}; default settings {fm(o['D4_default'])}; "
            f"own 1-GPU ref H=inf {fm(o['D4_ownref'][0])}; break-even H vs 1-GPU DDP {be_txt}")
    say(f"{name} 1 GPU own task time: {fm(rec['R_1gpu_own'], 1)}; Reading 1 (ruled out): C {g['C']:.1f}, U(10) {g['U10']['mean']:.3f}, U(100) {g['U100']['mean']:.3f}")
    OUT["gpu_large"][key] = rec

say()
say("CPU 11-22 Reading 1 (ruled out by the author; worker count as candidate) from usefulness_method_2026-11-22.json:")
OUT["cpu_reading1"] = {}
for key, name in (("joblib", "Loky"), ("joblib_threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")):
    e = use["cpu"][key]["end_to_end"]
    R, Rd, C = e["R"]["values"], e["R_default"]["values"], e["C"]
    pay = ci([max(0.0, (x - r - C) / x) for x, r in zip(Rd, R)])
    pay_u = ci([(x - r - C) / x for x, r in zip(Rd, R)])
    OUT["cpu_reading1"][key] = dict(C=C, R=e["R"]["mean"], Rstar=e["R_star"]["mean"], R_default=e["R_default"]["mean"],
                                    U10=e["U10"]["mean"], U100=e["U100"]["mean"], D3=ci([s / x for s, x in zip(e["R_star"]["values"], Rd)]),
                                    D5=pay, D5_unclamped=pay_u, recommendation=e["recommendation"])
    say(f"{name}: C {C:.1f}, R {e['R']['mean']:.1f}, R* {e['R_star']['mean']:.1f}, R_default {e['R_default']['mean']:.1f}, "
        f"U(10) {e['U10']['mean']:.3f}, U(100) {e['U100']['mean']:.3f}, R*/R_default {fm(OUT['cpu_reading1'][key]['D3'])}, "
        f"note C payoff {fm(pay)} (unclamped {fm(pay_u)})")

# ------------------------------------------------------------------ 11-19 W-large and W-xl (steady state)
say()
say("=== 11-19 runs (results_tompecs_2026-11-19.json): steady-state tokens/s, W-large 3 GPUs and W-xl ===")
OUT["t19"] = {}
ref19 = t19["gpu"]["W-large"]["ddp"]["1gpu"]["tok_s"]["mean"]
mref19 = t19["gpu"]["W-large"]["ddp"]["1gpu"]["mem_alloc_gib"]["mean"]
for key, name in GM:
    w = t19["gpu"]["W-large"][key]
    x1, xs, xd = w["1gpu"]["tok_s"]["mean"], w["3gpu_SYS"]["tok_s"]["mean"], w["3gpu_default"]["tok_s"]["mean"]
    m1, m3 = w["1gpu"]["mem_alloc_gib"]["mean"], w["3gpu_SYS"]["mem_alloc_gib"]["mean"]
    o = dict(tok1=x1, tok3_SYS=xs, tok3_default=xd, E3_SYS=w["E3_SYS"]["mean"], E3_default=w["E3_default"]["mean"],
             D7_steady=xd / xs, D4_steady=xs / (3 * ref19), D4_steady_default=xd / (3 * ref19),
             mem1=m1, mem3=m3, U_mem=mref19 / (3 * m3), U_mem_own=m1 / (3 * m3))
    OUT["t19"][key] = o
    say(f"{name}: tok/s 1 GPU {x1:.0f}, 3 SYS {xs:.0f}, 3 default {xd:.0f}; E3 SYS {o['E3_SYS']:.3f}, default {o['E3_default']:.3f}; "
        f"default/SYS {o['D7_steady']:.3f}; common-ref steady {o['D4_steady']:.3f} (default {o['D4_steady_default']:.3f}); "
        f"peak GiB 1 GPU {m1:.2f}, 3 GPUs {m3:.2f}; U_mem vs DDP 1 GPU {o['U_mem']:.3f}")
xl = t19["gpu"]["W-xl"]
OUT["t19"]["wxl_fsdp2"] = dict(tok_SYS=xl["SYS"]["tok_s"]["mean"], tok_default=xl["default"]["tok_s"]["mean"],
                               D7_steady=xl["default"]["tok_s"]["mean"] / xl["SYS"]["tok_s"]["mean"],
                               n_SYS=xl["SYS"]["tok_s"]["n"], n_default=xl["default"]["tok_s"]["n"])
say(f"W-xl FSDP2 3 GPUs: tok/s SYS {xl['SYS']['tok_s']['mean']:.0f} (n={xl['SYS']['tok_s']['n']}), default {xl['default']['tok_s']['mean']:.0f} "
    f"(n={xl['default']['tok_s']['n']}); default/SYS {OUT['t19']['wxl_fsdp2']['D7_steady']:.3f}. DDP: out of memory. No one-GPU run of any method.")

# ------------------------------------------------------------------ October runs (gpu_ext2610.csv), steady state
say()
say("=== October 2026 runs (analysis/gpu_ext2610.csv throughput rows), steady-state tokens/s ===")
thr = {(r["lane"], r["scale"]): r for r in gext if r["row_type"] == "throughput"}
ses = {(r["lane"], r["scale"]): r for r in gext if r["row_type"] == "session"}


def X(lane, scale):
    r = thr.get((lane, str(scale)))
    return None if r is None else float(r["value"])


def Xr(lane, scale):
    r = thr[(lane, str(scale))]
    return float(r["value"]), float(r["ci_low_thr"]), float(r["ci_high_thr"])


OUT["oct"] = {"wsmall_s3": {}, "wsmall_ls6": {}, "wlarge_ls6": {}}
S3 = [("DDP", "Stampede3 H100 DDP (whole-run timing)"), ("FSDP2", "Stampede3 H100 FSDP2"),
      ("Megatron Core", "Stampede3 H100 Megatron Core (fixed)"), ("JAX", "Stampede3 H100 JAX"),
      ("TP", "Stampede3 H100 TP (steps-window power)"), ("PP", "Stampede3 H100 PP (microbatched, metered)")]
ref_oct = X("Stampede3 H100 DDP (whole-run timing)", 1)
ref_arch = [float(r["value"]) for r in gperf if r["row_type"] == "throughput" and r["platform"] == "Stampede3 H100"
            and r["estimator"] == "uniform" and r["metric"] == "total_throughput" and r["ranks"] == "1"][0]
Tref_sess = float(ses[("Stampede3 H100 DDP (whole-run timing)", "1")]["T_sess_s"])
say(f"W-small Stampede3 H100: one-GPU DDP reference October {ref_oct:.0f} tok/s; archived single device {ref_arch:.0f} tok/s")
sc = {r["solution"]: r for r in score["scorecard"]}
SCN = {"DDP": "Data parallel (DDP)", "FSDP2": "FSDP2", "Megatron Core": "Megatron Core", "JAX": "JAX",
       "TP": "Tensor parallel (MLP split)", "PP": "Pipeline parallel"}
for m, lane in S3:
    x4, lo4, hi4 = Xr(lane, 4)
    x1 = X(lane, 1)
    base = x1 if x1 else X(lane, 2)
    s4 = ses[(lane, "4")]
    steps = int(thr[(lane, "4")]["measured_steps"])
    o = dict(tok4=x4, tok1=x1, U=x4 / (4 * ref_oct), U_lo=lo4 / (4 * ref_oct), U_hi=hi4 / (4 * ref_oct),
             U_archived_ref=x4 / (4 * ref_arch),
             adoption_X1_over_ref=(x1 / ref_oct if x1 else None),
             E_ss_own=(x4 / (4 * x1) if x1 else x4 / (2 * X(lane, 2)) * 1.0),
             kTok_per_gpu=x4 / 4000, scorecard_kTok=sc[SCN[m]]["tokens_per_s_per_gpu"] / 1000,
             T_sess4=float(s4["T_sess_s"]), E_sess_file=float(s4["E_sess"]), measured_steps=steps,
             U_sess=(Tref_sess / float(s4["T_sess_s"]) if steps == 200 and m != "PP" else None),
             one_minus=1 - ref_oct / x4, saturating=max(0.0, 1 - ref_oct / x4) / (1 - 1 / 4))
    OUT["oct"]["wsmall_s3"][m] = o
    us_txt = "not comparable" if o["U_sess"] is None else format(o["U_sess"], ".3f")
    say(f"{m}: 4-GPU tok/s {x4:.0f} [{lo4:.0f}, {hi4:.0f}]; note A U {o['U']:.3f} [{o['U_lo']:.3f}, {o['U_hi']:.3f}] (archived ref {o['U_archived_ref']:.3f}); "
        f"X1/X_ref {('n/a (no 1-stage run)' if x1 is None else f'{x1 / ref_oct:.3f}')}; kTok/s per GPU {o['kTok_per_gpu']:.1f} "
        f"(scorecard_data {o['scorecard_kTok']:.1f}); session: T_sess {o['T_sess4']:.1f} s, file E_sess {o['E_sess_file']:.3f}, "
        f"common-ref U_sess {us_txt}; "
        f"1 - X_ref/X_P {o['one_minus']:.3f}; saturating {o['saturating']:.3f}")
ms = [m for m, _ in S3]
uvals = [OUT["oct"]["wsmall_s3"][m]["U"] for m in ms]
OUT["oct"]["wsmall_s3_const_multiple_check"] = [OUT["oct"]["wsmall_s3"][m]["U"] / OUT["oct"]["wsmall_s3"][m]["scorecard_kTok"] for m in ms]
say("note A U divided by the scorecard's kTok/s per GPU, per method: " +
    ", ".join(f"{v:.6f}" for v in OUT["oct"]["wsmall_s3_const_multiple_check"]))

ref_ls6 = X("Lonestar6 A100 DDP (1000 steps)", 1)
say(f"W-small Lonestar6 A100: one-GPU DDP reference {ref_ls6:.0f} tok/s")
LS = [("DDP", "Lonestar6 A100 DDP (1000 steps)", "Lonestar6 A100 DDP (1000 steps, P2P)", 3),
      ("FSDP2", "Lonestar6 A100 FSDP2 (1000 steps)", "Lonestar6 A100 FSDP2 (1000 steps, P2P)", 3),
      ("Megatron Core", "Lonestar6 A100 Megatron Core (fixed)", "Lonestar6 A100 Megatron Core (fixed, P2P)", 3),
      ("Megatron Core", "Lonestar6 A100 Megatron Core (fixed)", "Lonestar6 A100 Megatron Core (fixed, P2P)", 6),
      ("DDP", "Lonestar6 A100 DDP 6 GPUs (default)", "Lonestar6 A100 DDP 6 GPUs (P2P)", 6)]
for m, ld, lp, n in LS:
    xd, dlo, dhi = Xr(ld, n)
    xp, plo, phi = Xr(lp, n)
    o = dict(tok_default=xd, tok_p2p=xp, D7_steady=min(1.0, xd / xp), D7_range=[dlo / phi, dhi / plo],
             D4_p2p=xp / (n * ref_ls6), D4_default=xd / (n * ref_ls6))
    OUT["oct"]["wsmall_ls6"][f"{m}|{n}"] = o
    say(f"{m} {n} GPUs: default {xd:.0f}, direct copies {xp:.0f}; default/direct {o['D7_steady']:.3f} [{o['D7_range'][0]:.3f}, {o['D7_range'][1]:.3f}]; "
        f"common-ref direct {o['D4_p2p']:.3f}, default {o['D4_default']:.3f}")
xj = X("Lonestar6 A100 JAX", 3)
xpp2, xpp4 = X("Lonestar6 A100 PP (microbatched, metered)", 2), X("Lonestar6 A100 PP (microbatched, metered)", 4)
OUT["oct"]["wsmall_ls6"]["JAX|3"] = dict(tok=xj, D4=xj / (3 * ref_ls6))
OUT["oct"]["wsmall_ls6"]["PP|2"] = dict(tok=xpp2, D4=xpp2 / (2 * ref_ls6))
OUT["oct"]["wsmall_ls6"]["PP|4"] = dict(tok=xpp4, D4=xpp4 / (4 * ref_ls6))
say(f"JAX 3 GPUs (one settings lane only): {xj:.0f}, common-ref {xj / (3 * ref_ls6):.3f}; PP 2 stages {xpp2:.0f}, common-ref {xpp2 / (2 * ref_ls6):.3f}; "
    f"PP 4 stages on 2 nodes {xpp4:.0f}, common-ref {xpp4 / (4 * ref_ls6):.3f}")
sock = X("Lonestar6 A100 DDP 6 GPUs (socket)", 6)
OUT["oct"]["wsmall_ls6"]["DDP|6|socket"] = sock
say(f"DDP 6 GPUs socket lane: {sock:.0f} tok/s")

refL = X("Lonestar6 A100 W-large DDP", 1)
say(f"W-large Lonestar6 A100 (October, 3 runs per scale): one-GPU DDP reference {refL:.0f} tok/s")
for m, tag in (("DDP", "DDP"), ("FSDP2", "FSDP2"), ("Megatron Core", "Megatron Core"), ("TP", "TP")):
    for n in (3, 6):
        ld, lp = f"Lonestar6 A100 W-large {tag}", f"Lonestar6 A100 W-large {tag} (P2P)"
        if (ld, str(n)) not in thr:
            OUT["oct"]["wlarge_ls6"][f"{m}|{n}"] = None
            say(f"{m} {n} GPUs: not run")
            continue
        xd, dlo, dhi = Xr(ld, n)
        xp, plo, phi = Xr(lp, n)
        x1 = X(ld, 1)
        o = dict(tok1=x1, tok_default=xd, tok_p2p=xp, E_default=xd / (n * x1), E_p2p=xp / (n * x1),
                 D7_steady=min(1.0, xd / xp), D7_range=[dlo / phi, dhi / plo],
                 D4_p2p=xp / (n * refL), D4_default=xd / (n * refL))
        OUT["oct"]["wlarge_ls6"][f"{m}|{n}"] = o
        say(f"{m} {n} GPUs: 1-GPU {x1:.0f}; default {xd:.0f} (E {o['E_default']:.3f}); direct {xp:.0f} (E {o['E_p2p']:.3f}); "
            f"default/direct {o['D7_steady']:.3f} [{o['D7_range'][0]:.3f}, {o['D7_range'][1]:.3f}]; common-ref direct {o['D4_p2p']:.3f}, default {o['D4_default']:.3f}")

# ------------------------------------------------------------------ archived platforms (gpu_performance.csv, uniform estimator)
say()
say("=== Archived ladders (analysis/gpu_performance.csv, uniform estimator), note A common reference per platform ===")
arch = {}
for r in gperf:
    if r["row_type"] == "throughput" and r["estimator"] == "uniform" and r["metric"] == "total_throughput":
        arch[(r["platform"], int(r["ranks"]))] = float(r["value"])
OUT["archived"] = {}
for ref_plat, lanes in (("Rented H100 SXM (1 node)", ["Rented H100 SXM (1 node)", "Rented H100 SXM TP (1 node)", "Rented H100 SXM PP (1 node)",
                                                       "Rented H100 SXM (2 nodes)", "Rented H100 SXM TP (2 nodes)", "Rented H100 SXM PP (2 nodes)"]),
                        ("Stampede3 PVC (native XCCL)", ["Stampede3 PVC (native XCCL)", "Stampede3 PVC (socket fallback)"]),
                        ("Stampede3 H100", ["Stampede3 H100", "Stampede3 H100 TP", "Stampede3 H100 PP (microbatched)"])):
    ref = arch[(ref_plat, 1)]
    for lane in lanes:
        for (p, n), v in sorted(arch.items()):
            if p == lane and n > 1:
                u = v / (n * ref)
                OUT["archived"][f"{lane}|{n}"] = dict(tok=v, ref=ref, U=u)
                say(f"{lane} at {n}: {v:.0f} tok/s, U = {u:.3f} (ref {ref:.0f}){'   <-- above 1' if u > 1 else ''}")
for n in (3, 6, 12, 24):
    v = arch[("Lonestar6 A100", n)]
    OUT["archived"][f"Lonestar6 A100 archived DDP|{n}"] = dict(tok=v, ref=ref_ls6, U=v / (n * ref_ls6))
    say(f"Lonestar6 A100 archived DDP ladder at {n}: {v:.0f} tok/s, U vs October 1-GPU DDP = {v / (n * ref_ls6):.3f}")

# ------------------------------------------------------------------ printed table values and rank correlations
say()
say("=== Printed values and Spearman rank correlations ===")


def tex_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" in line and line.strip().endswith("\\\\"):
            cells = [re.sub(r"\\cellcolor\{[^}]*\}", "", c).strip().rstrip("\\").strip() for c in line.split("&")]
            rows[cells[0]] = cells
    return rows


TL = tex_rows(SRC["tab_large"])
TS = tex_rows(SRC["tab_score"])
pl = {}
for name, key in (("DDP", "ddp"), ("FSDP2", "fsdp2"), ("Megatron Core", "megatron"), ("TP (MLP split)", "tp")):
    c = TL[name]
    pl[key] = dict(tok1=float(c[1].replace("{,}", "").replace(",", "")), share=float(c[2].replace("\\%", "")) / 100,
                   E_def=float(c[3]), E_dir=float(c[4]), rho=float(c[6]))
OUT["printed_tab_large"] = pl
keys = [k for k, _ in GM]
d7w = [OUT["gpu_large"][k]["3g"]["D7"] for k in keys]
d5 = [OUT["gpu_large"][k]["3g"]["D5"]["mean"] for k in keys]
d4w = [OUT["gpu_large"][k]["3g"]["D4"][0]["mean"] for k in keys]
d6w = [OUT["gpu_large"][k]["3g"]["D6"][10]["mean"] for k in keys]
d1w = [OUT["gpu_large"][k]["3g"]["D1"][10]["mean"] for k in keys]
printed_ratio = [pl[k]["E_def"] / pl[k]["E_dir"] for k in keys]
oct_ratio = [OUT["oct"]["wlarge_ls6"][f"{n}|3"]["D7_steady"] for _, n in GM]
prod = [pl[k]["tok1"] * pl[k]["E_dir"] for k in keys]
corr = {}
for label, v in (("D7 whole-job 3 GPUs", d7w), ("D5 payoff 3 GPUs", d5), ("D4 common ref H=inf 3 GPUs", d4w),
                 ("D6 U_net H=10 3 GPUs", d6w), ("D1 U(10) 3 GPUs", d1w)):
    corr[label] = {"tab:large tokens/s 1 GPU": spearman(v, [pl[k]["tok1"] for k in keys]),
                   "tab:large E_ss default": spearman(v, [pl[k]["E_def"] for k in keys]),
                   "tab:large E_ss direct": spearman(v, [pl[k]["E_dir"] for k in keys]),
                   "tab:large rho": spearman(v, [pl[k]["rho"] for k in keys]),
                   "printed E_default/E_direct": spearman(v, printed_ratio),
                   "printed tokens/s x E_direct": spearman(v, prod)}
    say(f"{label}: " + "; ".join(f"{a} {b:+.2f}" for a, b in corr[label].items()))
say("W-large 3 GPUs, method order DDP, FSDP2, Megatron Core, TP:")
say("  D7 whole-job (11-22): " + ", ".join(f"{v:.3f}" for v in d7w))
say("  printed E_default/E_direct (tab:large, 2 decimals): " + ", ".join(f"{v:.3f}" for v in printed_ratio))
say("  October unrounded default/direct tok/s: " + ", ".join(f"{v:.3f}" for v in oct_ratio))
say("  D4 common ref H=inf (11-22): " + ", ".join(f"{v:.3f}" for v in d4w))
say("  printed tokens/s x E_direct / (DDP tokens/s): " + ", ".join(f"{p / pl['ddp']['tok1']:.3f}" for p in prod))
OUT["corr_wlarge"] = corr
OUT["wlarge_vectors"] = dict(D7=d7w, printed_ratio=printed_ratio, oct_ratio=oct_ratio, D4=d4w,
                             printed_product=[p / pl["ddp"]["tok1"] for p in prod])

share = {}
for m in ms:
    row = TS[{"DDP": "DDP", "TP": "Tensor parallel (MLP split)", "PP": "Pipeline parallel"}.get(m, m)]
    share[m] = float(row[3])
cs = {"scorecard kTok/s per GPU": spearman(uvals, [sc[SCN[m]]["tokens_per_s_per_gpu"] for m in ms]),
      "scorecard share of peak": spearman(uvals, [share[m] for m in ms]),
      "scorecard E_sess": spearman(uvals, [sc[SCN[m]]["E_sess"] for m in ms]),
      "scorecard E_ss": spearman(uvals, [sc[SCN[m]]["E_ss"] for m in ms]),
      "scorecard PPSE_ss": spearman(uvals, [sc[SCN[m]]["PPSE_ss"] for m in ms])}
OUT["corr_wsmall_noteA"] = cs
say("note A on W-small Stampede3 (6 methods) vs " + "; ".join(f"{a} {b:+.2f}" for a, b in cs.items()))
lib_names = [n for _, n in LIBS]
ua = [OUT["cpu_main"][f"{LS6}|{n}|112"]["complete"]["U_common"] for n in lib_names]
cc = {"tab:cpu-perf E_sess": spearman(ua, [sc[n]["E_sess"] for n in lib_names]),
      "tab:cpu-perf E_ss": spearman(ua, [sc[n]["E_ss"] for n in lib_names]),
      "rho": spearman(ua, [sc[n]["retention_rho"] for n in lib_names]),
      "eta_work": spearman(ua, [sc[n]["eta_work"] for n in lib_names])}
OUT["corr_cpu_noteA"] = cc
say("note A U_sess on CPU Lonestar6 (4 libraries) vs " + "; ".join(f"{a} {b:+.2f}" for a, b in cc.items()))
say("max |note A U_sess - scorecard E_sess| over the 4 libraries: " +
    f"{max(abs(u - sc[n]['E_sess']) for u, n in zip(ua, lib_names)):.2e}")

(HERE / "computed_values.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
