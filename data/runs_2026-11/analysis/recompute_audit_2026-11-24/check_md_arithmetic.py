# Read-only: redo a sample of the derived values stated in ALL_RESULTS_2026-11-19.md from the run-level CSV and JSON
# records, and compare with what the md prints. Also gathers the newer measurements of numbers the paper prints.
# Student-t 95% intervals over runs or rounds: mean +/- t(0.975, n-1) sd / sqrt(n).
# Run: python -I check_md_arithmetic.py > check_md_arithmetic.txt
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 13: 2.160, 15: 2.131}


def ci(v):
    n = len(v)
    m = sum(v) / n
    if n < 2:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    h = T[n - 1] * sd / math.sqrt(n)
    return m, m - h, m + h


def f(c, p=3):
    m, lo, hi = c
    if lo is None:
        return f"{m:.{p}f}"
    return f"{m:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def cv(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) / m


def rows(p):
    return list(csv.DictReader(p.open(encoding="utf-8")))


# ================================================================ 11-19 GPU main runs
g = rows(AT / "gpu_runs_2026-11-19.csv")
by = {r["run_id"]: r for r in g}
print("=== A. 11-19 W-large on 3 GPUs (gpu_runs_2026-11-19.csv), md section 1 table ===")
MD1 = {"ddp": dict(x1=(20459, 20421, 20498), e3s=(0.512, 0.511, 0.513), e3d=(0.049, 0.047, 0.052), gain=(10.4, 9.9, 10.9), en=(1.51, 1.48, 1.53)),
       "fsdp2": dict(x1=(14141, 12541, 15741), e3s=(0.489, 0.385, 0.593), e3d=(0.103, 0.092, 0.114), gain=(4.8, 3.8, 5.8), en=(1.54, 1.43, 1.65)),
       "megatron": dict(x1=(8337, 8323, 8351), e3s=(0.481, 0.480, 0.482), e3d=(0.059, 0.058, 0.060), gain=(8.2, 8.0, 8.3), en=(1.37, 1.37, 1.37)),
       "tp": dict(x1=(11044, 11025, 11064), e3s=(0.374, 0.315, 0.433), e3d=(0.080, 0.074, 0.086), gain=(4.9, 4.0, 5.8), en=(1.89, 1.78, 1.99))}
R6 = [f"r0{i}" for i in range(1, 7)]
for m, md in MD1.items():
    one = {r: by[f"p2_large_{m}_1g_default_{r}"] for r in R6}
    sysr = {r: by[f"p3_large_{m}_3g_SYS_{r}"] for r in R6}
    dfl = {r: by[f"p4_large_{m}_3g_default_{r}"] for r in R6 if f"p4_large_{m}_3g_default_{r}" in by}
    x1 = [float(one[r]["tok_s"]) for r in R6]
    x3 = [float(sysr[r]["tok_s"]) for r in R6]
    e3s = [float(sysr[r]["tok_s"]) / (3 * float(one[r]["tok_s"])) for r in R6]
    e3d = [float(dfl[r]["tok_s"]) / (3 * float(one[r]["tok_s"])) for r in dfl]
    gain = [float(sysr[r]["tok_s"]) / float(dfl[r]["tok_s"]) for r in dfl]
    en = [float(sysr[r]["gpu_j_per_token"]) / float(one[r]["gpu_j_per_token"]) for r in R6]
    sop = [float(one[r]["share_of_peak"]) for r in R6]
    print(f"{m}: 1-GPU tok/s {f(ci(x1), 0)} (md {md['x1']}), CV {cv(x1):.4f}; 3-GPU direct tok/s CV {cv(x3):.4f}; "
          f"E3 direct {f(ci(e3s))} (md {md['e3s']}); E3 default n={len(e3d)} {f(ci(e3d))} (md {md['e3d']}); "
          f"gain {f(ci(gain), 2)} (md {md['gain']}); energy/token 3 vs 1 {f(ci(en), 2)} (md {md['en']}); share of peak 1 GPU {sum(sop) / 6:.3f}")
print("note: energy ratio from the CSV column gpu_j_per_token, which is rounded to 4 decimals in the CSV.")
# Megatron Core start-up, the md prose of sections 1 and 6
print("Megatron Core start-up (startup_s column, process start to the first warm-up step):")
for lab, pre in (("1 GPU (phase 2)", "p2_large_megatron_1g_default"), ("3 GPUs direct (phase 3)", "p3_large_megatron_3g_SYS"),
                 ("3 GPUs default (phase 4)", "p4_large_megatron_3g_default")):
    v = [(r, float(by[f"{pre}_{r}"]["startup_s"])) for r in R6 if f"{pre}_{r}" in by]
    print(f"  {lab}: " + ", ".join(f"{r} {x:.1f}" for r, x in v) + f"; range {min(x for _, x in v):.1f} to {max(x for _, x in v):.1f}; mean {sum(x for _, x in v) / len(v):.1f}")
t19 = json.loads((AT / "results_tompecs_2026-11-19.json").read_text(encoding="utf-8"))
for lab in ("1gpu", "3gpu_SYS"):
    v = t19["gpu"]["W-large"]["megatron"][lab]["overhead_s"]["values"]
    print(f"  JSON overhead_s megatron {lab} (session minus step time): " + ", ".join(f"{x:.1f}" for x in v))
print("md says: 'from process start to the first step it takes 71 to 73 s on one GPU in every round, against 44 to 48 s on three'.")
# W-xl
print("W-xl FSDP2 3 GPUs:")
for lab, pre, n in (("direct", "p5a_xl_fsdp2_3g_SYS", 5), ("default", "p5b_xl_fsdp2_3g_default", 3)):
    v = [by[f"{pre}_r0{i}"] for i in range(1, n + 1)]
    tok = [float(r["tok_s"]) for r in v]
    st = [float(r["step_s"]) for r in v]
    e = [0.197 / s for s in st]
    print(f"  {lab}: tok/s {f(ci(tok), 0)}; step s {f(ci(st), 2)}; E = 0.197/step {f(ci(e), 4)}")
c = [float(by[k]["launch_to_exit_s"]) for k in by if k.startswith("p1_")]
print(f"testing cost C = sum of launch_to_exit_s over {len(c)} calibration runs: {sum(c):.1f} node-s (md 843)")

# ================================================================ 11-19 CPU
print()
print("=== B. 11-19 CPU, 112 workers, N=168, K=4 (cpu_runs_2026-11-19.csv), md section 2 table ===")
cr = rows(AT / "cpu_runs_2026-11-19.csv")
lib = defaultdict(list)
for r in cr:
    lib[r["library"]].append(r)
MD2 = {"joblib": (4.12, 27.1, 6.5), "ray": (4.27, 41.1, 18.1), "dask": (4.59, 32.6, 9.6), "joblib_threading": (4.73, 29.9, 7.0)}
for k, v in lib.items():
    v = sorted(v, key=lambda r: r["round"])
    ss = [float(r["steady_per_batch_s"]) for r in v]
    se = [float(r["complete_session_s"]) for r in v]
    su = [float(r["startup_s"]) for r in v]
    td = [float(r["teardown_s"]) for r in v]
    le = [float(r["launch_to_exit_s"]) for r in v]
    print(f"{k} (n={len(v)}): steady {f(ci(ss))}; session {f(ci(se), 2)}; start-up {f(ci(su), 2)}; teardown {sum(td) / len(td):.2f}; "
          f"launch to exit {f(ci(le), 2)}; md {MD2[k]}")
    if k == "ray":
        print(f"  Ray round 1 session {se[0]:.2f}; rounds 2 to 10 range {min(se[1:]):.2f} to {max(se[1:]):.2f}; without round 1 {f(ci(se[1:]), 1)} (md 38.9 [38.1, 39.8])")

# ================================================================ 11-19 follow-up
print()
print("=== C. 11-19 follow-up jobs (gpu_followup_runs_2026-11-19.csv), md section 6 ===")
fr = rows(AT / "gpu_followup_runs_2026-11-19.csv")
cells = defaultdict(list)
for r in fr:
    rid = r["run_id"]
    if rid.startswith("f1_"):
        cells[rid.split("_default_")[1].rsplit("_r", 1)[0]].append(r)
for k, v in sorted(cells.items()):
    tok = [float(r["tok_s"]) for r in v]
    med = [float(r["step_ms_median"]) for r in v]
    sh = [float(r["slow_steps_share"]) for r in v]
    print(f"FSDP2 1 GPU {k} (n={len(v)}): tok/s {f(ci(tok), 0)}; median step {min(med):.1f} to {max(med):.1f} ms; slow share {min(sh):.2f} to {max(sh):.2f}")
allf = [float(r["tok_s"]) for r in fr if r["run_id"].startswith("f1_")]
print(f"all 16 FSDP2 one-GPU runs: {f(ci(allf), 0)} (md 12,530 [11,630, 13,440])")
for pre in ("f2_large_ddp_1g_default_rbstep_log", "f2_large_ddp_1g_default_rbend_nolog", "f3_large_fsdp2_3g_SYS_rbstep_log", "f3_large_fsdp2_3g_SYS_rbend_nolog"):
    v = [float(r["tok_s"]) for r in fr if r["run_id"].startswith(pre)]
    print(f"{pre}: tok/s {f(ci(v), 0)}")
for pre in ("f4_large_megatron_1g_default", "f4_large_megatron_3g_SYS"):
    v = [float(r["startup_s"]) for r in fr if r["run_id"].startswith(pre)]
    print(f"{pre}: start-up {f(ci(v), 1)}")
f0 = [r for r in fr if r["run_id"].startswith("f0_")][0]
print(f"f0 smoke run: median {f0['step_ms_median']} ms, p95 {f0['step_ms_p95']} ms, slowest {f0['step_ms_max']} ms (a median above the p95 is not possible for one set of steps)")
g3 = [float(r["tok_s"]) for r in fr if r["run_id"].startswith("g3_")]
print(f"g3 W-xl 155 steps: tok/s {f(ci(g3), 0)} (md 1,166 [1,073, 1,258])")
fsdp_c301_002 = [float(by[f"p3_large_fsdp2_3g_SYS_{r}"]["tok_s"]) for r in R6]
print(f"FSDP2 3 GPUs direct on c301-002, 11-19 morning: mean {sum(fsdp_c301_002) / 6:.0f} (md 'about 20,500')")

# ================================================================ 11-22 job
print()
print("=== D. 11-22 job (usefulness_method_2026-11-22.json), run rows recomputed ===")
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
cpu22 = [r for r in use["runs"]["cpu"] if r.get("phase") == "reuse" and r.get("final", True) and r.get("status") == "ok"]
print(f"CPU reuse rows: {len(cpu22)}; phases present: {sorted({r.get('phase') for r in use['runs']['cpu']})}")
R = defaultdict(lambda: defaultdict(float))
cnt = defaultdict(lambda: defaultdict(int))
case = defaultdict(list)
for r in cpu22:
    R[(r["backend"], r["workers"])][r["round"]] += r["end_to_end_s"]
    cnt[(r["backend"], r["workers"])][r["round"]] += 1
    case[(r["backend"], r["workers"], r["tasks"], r["batches"])].append(r["end_to_end_s"])
for b in ("joblib", "joblib_threading", "dask", "ray"):
    parts = []
    for w in (14, 56, 112, 128):
        vals = [R[(b, w)][k] for k in sorted(R[(b, w)])]
        n_ok = sorted(cnt[(b, w)].values())
        parts.append(f"{w}: {f(ci(vals), 1)} (cases per round {n_ok})")
        j = use["cpu"][b]["end_to_end"]["R_per_count"][str(w)]["mean"]
        assert abs(sum(vals) / len(vals) - j) < 1e-6, (b, w)
    print(f"{b}: R per count (sum of 4 cases per round) " + "; ".join(parts))
print("N=56, K=4 complete session at 56 and 112 workers, 11-22 means (s): " + "; ".join(
    f"{b} {sum(case[(b, 56, 56, 4)]) / len(case[(b, 56, 56, 4)]):.2f} -> {sum(case[(b, 112, 56, 4)]) / len(case[(b, 112, 56, 4)]):.2f}"
    for b in ("joblib", "joblib_threading", "dask", "ray")))
print("N=168, K=4 complete session at 112 workers, 11-22 means (s): " + "; ".join(
    f"{b} {sum(case[(b, 112, 168, 4)]) / len(case[(b, 112, 168, 4)]):.2f}" for b in ("joblib", "joblib_threading", "dask", "ray")))
print("N=168, K=4 complete session at 56 and 112 workers, 11-22 means (s): " + "; ".join(
    f"{b} {sum(case[(b, 56, 168, 4)]) / len(case[(b, 56, 168, 4)]):.2f} -> {sum(case[(b, 112, 168, 4)]) / len(case[(b, 112, 168, 4)]):.2f}"
    for b in ("joblib", "joblib_threading", "dask", "ray")))
G = use["gpu"]
for gm in ("ddp", "fsdp2", "megatron", "tp"):
    t = G[gm]["tok_s_per_candidate"]
    rd = G[gm]
    print(f"{gm}: 3g_SYS tok/s {f(ci(t['3g_SYS']['values']), 0)} (json mean {t['3g_SYS']['mean']:.0f}); "
          f"R_default / R at 3 GPUs {rd['R_default']['mean'] / rd['R']['mean']:.2f}; E3 own one-GPU base, direct "
          f"{sum(a / (3 * b) for a, b in zip(t['3g_SYS']['values'], t['1g_default']['values'])) / 3:.3f}, default "
          f"{sum(a / (3 * b) for a, b in zip(t['3g_default']['values'], t['1g_default']['values'])) / 3:.3f}")

# ================================================================ 11-23 job
print()
print("=== E. 11-23 CPU defaults job (cpu_defaults_2026-11-23.json), run rows recomputed ===")
cd = json.loads((AT / "cpu_defaults_2026-11-23.json").read_text(encoding="utf-8"))
reuse = [r for r in cd["runs"] if r["phase"] == "reuse" and r["status"] == "ok" and r.get("final", True)]
Rb = defaultdict(lambda: defaultdict(float))
pc = defaultdict(lambda: defaultdict(list))
for r in reuse:
    Rb[(r["backend"], r["settings"])][r["round"]] += r["end_to_end_s"]
    pc[(r["backend"], r["settings"])][(r["tasks"], r["batches"])].append((r["round"], r["end_to_end_s"]))
MD5 = {"joblib": (64.7, 65.4), "joblib_threading": (72.3, 72.0), "dask": (80.3, 68.5), "ray": (114.6, 113.8)}
for b in ("joblib", "joblib_threading", "dask", "ray"):
    vb = [Rb[(b, "benchmark")][k] for k in ("r01", "r02", "r03")]
    vd = [Rb[(b, "default")][k] for k in ("r01", "r02", "r03")]
    dd = [y - x for x, y in zip(vb, vd)]
    print(f"{b}: R_benchmark {f(ci(vb), 1)}; R_default {f(ci(vd), 1)}; default - benchmark per round " + ", ".join(f"{x:+.1f}" for x in dd)
          + f"; mean {f(ci(dd), 1)}; md {MD5[b]}")
    if b == "dask":
        per_case_round = []
        for kcase in sorted(pc[(b, "benchmark")]):
            bb = dict(pc[(b, "benchmark")][kcase])
            dd2 = dict(pc[(b, "default")][kcase])
            per_case_round.append(all(dd2[k] < bb[k] for k in bb))
        print(f"  Dask default faster in every round and every case: {all(per_case_round)}; gap / R_benchmark {-sum(dd) / sum(vb):.4f}")
cons = {"joblib": 66.6, "joblib_threading": 68.0, "dask": 78.0, "ray": 109.8}
print("consistency with 11-22 (R_benchmark here minus R at 112 on 11-22): " + "; ".join(
    f"{b} {sum(Rb[(b, 'benchmark')].values()) / 3 - cons[b]:+.1f} s ({(sum(Rb[(b, 'benchmark')].values()) / 3 - cons[b]) / cons[b] * 100:+.1f}%)" for b in cons))
print("N=168, K=4 per-case means (benchmark, default): " + "; ".join(
    f"{b} {sum(x for _, x in pc[(b, 'benchmark')][(168, 4)]) / 3:.2f}, {sum(x for _, x in pc[(b, 'default')][(168, 4)]) / 3:.2f}"
    for b in ("joblib", "joblib_threading", "dask", "ray")))
print(f"batch times recorded in the 11-23 run rows: {any('batch' in k and k != 'batches' for k in cd['runs'][0])} (keys: {sorted(cd['runs'][0])})")

# ================================================================ cpu_metrics.csv: 56 tasks in four batches
print()
print("=== F. Main CPU campaign (analysis/cpu_metrics.csv), N=56, K=4, complete session, 56 against 112 workers (tex 630 to 631) ===")
cm = rows(BASE / "derived" / "cpu_metrics.csv")
for plat in ("Lonestar6 (AMD EPYC 7763)", "Stampede3 SPR (Xeon Max 9480)"):
    parts = []
    for b in ("loky", "threading", "dask", "ray"):
        t = {int(r["P"]): float(r["TP_s"]) for r in cm if r["row_type"] == "strong_scaling" and r["platform"] == plat
             and r["case"] == "N=56,K=4" and r["boundary"] == "complete" and r["backend"] == b}
        parts.append(f"{b} {t.get(56, float('nan')):.2f} -> {t.get(112, float('nan')):.2f} ({'slower' if t.get(112, 0) > t.get(56, 0) else 'not slower'})")
    print(f"{plat}: " + "; ".join(parts))
