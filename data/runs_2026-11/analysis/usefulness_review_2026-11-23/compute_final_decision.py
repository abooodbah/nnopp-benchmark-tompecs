# Read-only figures for the usefulness measure U.
# 1. What one-worker runs exist in the CPU records (main campaign condition files and analysis/cpu_metrics.csv).
# 2. CPU efficiency against each library's own smallest measured scale (14 workers) beside the serial-reference value.
# 3. The final usefulness values: U_m(P, W) = X_m(P, W) / (P X_ref(W)) or T_ref(W) / (P T_m(P, W)), steady state.
# Writes computed_values_final_decision.txt and .json beside this script.
# Run: python -I compute_final_decision.py
import csv
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
JB = BASE / "earlier_campaigns" / "raw" / "cpu_study"
V1 = json.loads((HERE / "computed_values.json").read_text(encoding="utf-8"))
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
cpu = list(csv.DictReader((BASE / "derived" / "cpu_metrics.csv").open(encoding="utf-8")))
OUT, LINES = {}, []
LS6, SPR = "Lonestar6 (AMD EPYC 7763)", "Stampede3 SPR (Xeon Max 9480)"
LIBS = ["Loky", "Threading", "Dask", "Ray"]
GM = [("ddp", "DDP"), ("fsdp2", "FSDP2"), ("megatron", "Megatron Core"), ("tp", "TP")]


def say(s=""):
    LINES.append(s)


def ci(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    h = 4.303 * sd / math.sqrt(n)
    return dict(mean=m, lo=m - h, hi=m + h)


def fm(d):
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


# ==== 1. one-worker runs in the records
say("=== 1. Worker counts in the CPU records ===")
files = sorted(glob.glob(str(JB / "results" / "**" / "conditions.csv"), recursive=True))
cnt = defaultdict(Counter)
rows = 0
for f in files:
    for x in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
        rows += 1
        cnt[x["backend"]][int(float(x["workers"]))] += 1
say(f"main CPU campaign: {len(files)} conditions.csv files under results/, {rows} condition rows "
    "(the continuation files are cumulative, so rows repeat across files)")
OUT["conditions"] = {b: dict(sorted(v.items())) for b, v in cnt.items()}
for b, v in sorted(cnt.items()):
    say(f"  {b}: rows per worker count " + ", ".join(f"{k}: {n}" for k, n in sorted(v.items())))
lib_at_1 = sum(v.get(1, 0) for b, v in cnt.items() if b != "serial")
say(f"  rows with a library (not serial) at 1 worker: {lib_at_1}")
ss = [x for x in cpu if x["row_type"] == "strong_scaling"]
t1 = defaultdict(set)
for x in ss:
    t1[(x["platform"], x["case"], x["boundary"])].add(round(float(x["T1_s"]), 6))
say(f"analysis/cpu_metrics.csv: {len(ss)} strong_scaling rows; worker counts {sorted({int(x['P']) for x in ss})}; "
    f"{len(t1)} (platform, case, window) groups; groups where the four libraries do not share one T1: "
    f"{sum(len(v) != 1 for v in t1.values())}")
ser = [x for x in cpu if x["backend"] == "serial"]
say(f"  rows with backend serial: {len(ser)} (consistency and cpu_memory rows; P = 1)")
OUT["cpu_metrics"] = dict(strong_scaling_rows=len(ss), groups=len(t1), library_rows_at_1_worker=lib_at_1)
r22 = use["cpu"]["joblib"]["end_to_end"]["R_per_count"]
say(f"11-22 usefulness job: worker counts {sorted(int(k) for k in r22)}; 11-23 job: 112 task slots only")

# ==== 2. CPU: own smallest scale (14 workers) against the serial reference
say()
say("=== 2. CPU, case N=168, K=4: efficiency against the library's own 14-worker run, beside the serial reference ===")
say("E_own(P) = 14 T_m(14) / (P T_m(P)); E_serial(P) = T_serial / (P T_m(P)); E_own = E_serial(P) / E_serial(14)")
OUT["cpu_split"] = {}
for plat, short in ((LS6, "Lonestar6"), (SPR, "Stampede3")):
    for bd, lab in (("complete", "complete session"), ("resident", "steady state")):
        own, ser_ = {}, {}
        for name in LIBS:
            T = {}
            for P in (14, 56, 112):
                r = [x for x in ss if x["platform"] == plat and x["case"] == "N=168,K=4" and x["boundary"] == bd
                     and x["backend"] == name.lower() and int(x["P"]) == P][0]
                T[P] = (float(r["T1_s"]), float(r["TP_s"]))
            for P in (56, 112):
                own[(name, P)] = 14 * T[14][1] / (P * T[P][1])
            for P in (14, 56, 112):
                ser_[(name, P)] = T[P][0] / (P * T[P][1])
        o_own = sorted(LIBS, key=lambda n: -own[(n, 112)])
        o_ser = sorted(LIBS, key=lambda n: -ser_[(n, 112)])
        OUT["cpu_split"][f"{short}|{bd}"] = dict(own={f"{n}|{P}": v for (n, P), v in own.items()},
                                                serial={f"{n}|{P}": v for (n, P), v in ser_.items()},
                                                order_own_112=o_own, order_serial_112=o_ser)
        say(f"{short}, {lab}:")
        for name in LIBS:
            say(f"  {name}: serial reference at 14, 56, 112: " + ", ".join(f"{ser_[(name, P)]:.3f}" for P in (14, 56, 112))
                + f"; own 14-worker reference at 56, 112: {own[(name, 56)]:.3f}, {own[(name, 112)]:.3f}; "
                f"difference at 112: {own[(name, 112)] - ser_[(name, 112)]:+.3f}")
        say(f"  order at 112, serial reference: {', '.join(o_ser)}; own reference: {', '.join(o_own)}; "
            f"{'same order' if o_own == o_ser else 'order changes'}")

# ==== 3. final usefulness values, steady state
say()
say("=== 3. Final values: steady-state reference efficiency ===")
OUT["final"] = {}
say("CPU, 112 workers, case N=168, K=4, reference: serial run on the same platform (analysis/cpu_metrics.csv):")
for plat, short in ((LS6, "Lonestar6"), (SPR, "Stampede3")):
    vals = {n: V1["cpu_main"][f"{plat}|{n}|112"]["resident"]["U_common"] for n in LIBS}
    t1v = V1["cpu_main"][f"{plat}|Loky|112"]["resident"]["T1"]
    OUT["final"][f"cpu|{short}"] = dict(T_ref=t1v, U=vals)
    say(f"  {short}: T_ref {t1v:.2f} s; " + ", ".join(f"{n} {v:.3f}" for n, v in vals.items()))
say("GPU, W-small, Stampede3 H100, 4 GPUs, reference: October one-GPU DDP (analysis/gpu_ext2610.csv):")
for m in ("DDP", "FSDP2", "Megatron Core", "JAX", "TP", "PP"):
    o = V1["oct"]["wsmall_s3"][m]
    OUT["final"][f"wsmall_s3|{m}"] = dict(U=o["U"], lo=o["U_lo"], hi=o["U_hi"], E_own=o["E_ss_own"])
    say(f"  {m}: U {o['U']:.3f} [{o['U_lo']:.3f}, {o['U_hi']:.3f}]; efficiency against its own smallest scale {o['E_ss_own']:.3f}")
say("GPU, W-small, Lonestar6 A100, reference: October one-GPU DDP:")
for k, o in V1["oct"]["wsmall_ls6"].items():
    if isinstance(o, dict):
        txt = (f"direct copies {o['D4_p2p']:.3f}, default {o['D4_default']:.3f}" if "D4_p2p" in o else f"{o['D4']:.3f}")
        OUT["final"][f"wsmall_ls6|{k}"] = o
        say(f"  {k.replace('|', ' at ')} GPUs: {txt}")
say("GPU, W-large, Lonestar6 A100, 11-22 runs, steady-state tokens/s, reference: one-GPU DDP of the same job, paired by round:")
G = use["gpu"]
q = G["ddp"]["tok_s_per_candidate"]["1g_default"]["values"]
say(f"  X_ref {sum(q) / 3:.0f} tokens/s")
for g, name in GM:
    X = {c: v["values"] for c, v in G[g]["tok_s_per_candidate"].items()}
    o = {"1": ci([a / b for a, b in zip(X["1g_default"], q)])}
    for n in (2, 3):
        for s in ("SYS", "default"):
            o[f"{n}_{s}"] = ci([a / (n * b) for a, b in zip(X[f"{n}g_{s}"], q)])
    own3 = ci([a / (3 * b) for a, b in zip(X["3g_SYS"], X["1g_default"])])
    OUT["final"][f"wlarge|{g}"] = dict(o, own_3_SYS=own3)
    say(f"  {name}: 1 GPU {fm(o['1'])}; 2 GPUs direct {fm(o['2_SYS'])}, default {fm(o['2_default'])}; "
        f"3 GPUs direct {fm(o['3_SYS'])}, default {fm(o['3_default'])}; own-reference efficiency at 3 GPUs direct {fm(own3)}")
say("Other platforms, archived ladders (analysis/gpu_performance.csv, uniform estimator), reference: that platform's one-device DDP run:")
for k, v in V1["archived"].items():
    if not k.startswith("Lonestar6") and not k.startswith("Stampede3 H100"):
        OUT["final"][f"archived|{k}"] = v["U"]
        say(f"  {k.replace('|', ' at ')}: {v['U']:.3f}{'  (above 1)' if v['U'] > 1 else ''}")
# reference runs behind the archived ladders, and the archived Stampede3 H100 data-parallel ladder
gperf = list(csv.DictReader((BASE / "derived" / "gpu_performance.csv").open(encoding="utf-8")))
arch = {(r["platform"], int(r["ranks"])): float(r["value"]) for r in gperf
        if r["row_type"] == "throughput" and r["estimator"] == "uniform" and r["metric"] == "total_throughput"}
say("one-device runs in analysis/gpu_performance.csv (tokens/s): " + "; ".join(
    f"{p_} {v:.0f}" for (p_, n), v in sorted(arch.items()) if n == 1))
s3 = {n: arch[("Stampede3 H100", n)] / (n * arch[("Stampede3 H100", 1)]) for n in (2, 4, 8)}
OUT["final"]["archived_s3_ddp"] = s3
say("archived Stampede3 H100 data-parallel ladder (10 runs per scale), own one-GPU reference: "
    + ", ".join(f"{n} GPUs {v:.3f}" for n, v in s3.items()))
say(f"October Stampede3 H100 data parallelism at 4 GPUs against the October one-GPU run: {V1['oct']['wsmall_s3']['DDP']['U']:.3f}; "
    f"against the archived one-GPU run: {V1['oct']['wsmall_s3']['DDP']['U_archived_ref']:.3f}")
say(f"U divided by kTok/s per GPU on the six Stampede3 rows: "
    + ", ".join(f"{v:.6f}" for v in V1["oct"]["wsmall_s3_const_multiple_check"]))

# how the CPU S_log of tab:scal is anchored (Lonestar6 Loky, steady state: 0.90 printed)
def slog(points):
    us = [math.log2(p_ / points[0][0]) for p_, _ in points]
    area = sum((points[i][1] + points[i + 1][1]) / 2 * (us[i + 1] - us[i]) for i in range(len(points) - 1))
    return area / us[-1]
e = OUT["cpu_split"]["Lonestar6|resident"]["serial"]
pts = [(14, e["Loky|14"]), (56, e["Loky|56"]), (112, e["Loky|112"])]
OUT["slog_check"] = dict(from_14=slog(pts), from_1=slog([(1, 1.0)] + pts))
say(f"S_log check, Lonestar6 Loky steady state: from 14 workers {slog(pts):.3f}; with the serial run as the point P = 1 "
    f"{slog([(1, 1.0)] + pts):.3f}; tab:scal prints 0.90")

above = [(k, v) for k, v in OUT["final"].items() if isinstance(v, float) and v > 1]
say(f"values above 1 in the final set: {len(above)}: " + "; ".join(f"{k} {v:.3f}" for k, v in above))

(HERE / "computed_values_final_decision.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values_final_decision.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
