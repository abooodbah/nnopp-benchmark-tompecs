# Read-only cross-check of the reference-efficiency values U.
# Independent of computed_values.json: reads the CSV files directly and prints CSV row numbers (header = row 1).
# U = X_m / (P X_ref) for weak scaling; U = T_ref / (P T_m) for strong scaling (CPU; pipeline at a fixed global batch,
# where T is proportional to 1/X, so U = X_m / (P X_ref) as well).
# Inputs: data/derived/cpu_metrics.csv, data/derived/gpu_ext2610.csv (the two files behind the scorecard), plus, for the rows outside the
# scorecard, data/derived/gpu_performance.csv and data/runs_2026-11/analysis/usefulness_method_2026-11-22.json.
# Compared with usefulness_review_2026-11-23/computed_values_final_decision.json.
# Run: python -I recompute_u.py > recompute_u.txt
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
FD = json.loads((AT / "usefulness_review_2026-11-23" / "computed_values_final_decision.json").read_text(encoding="utf-8"))
OUT = {}


def rows_of(path):
    return [(i + 2, r) for i, r in enumerate(csv.DictReader(path.open(encoding="utf-8")))]


def tci(vals, t):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    h = t * sd / math.sqrt(n)
    return m, m - h, m + h


# ================================================================ CPU
cpu = rows_of(BASE / "derived" / "cpu_metrics.csv")
LS6, SPR = "Lonestar6 (AMD EPYC 7763)", "Stampede3 SPR (Xeon Max 9480)"
print("=== 1. CPU, case N=168, K=4, window 'resident' (steady state), reference: serial run (T1_s) ===")
print("row | platform | library | P | T1_s | TP_s | cohorts | sessions | U = T1/(P TP) | efficiency column | U - column | review (cpu_split serial) | U - review")
OUT["cpu"] = {}
for plat, short in ((LS6, "Lonestar6"), (SPR, "Stampede3")):
    for lib in ("loky", "threading", "dask", "ray"):
        for P in (14, 56, 112):
            hit = [(n, r) for n, r in cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
                   and r["case"] == "N=168,K=4" and r["boundary"] == "resident" and r["backend"] == lib and int(r["P"]) == P]
            assert len(hit) == 1, (plat, lib, P, len(hit))
            n, r = hit[0]
            T1, TP = float(r["T1_s"]), float(r["TP_s"])
            u = T1 / (P * TP)
            col = float(r["efficiency"])
            name = {"loky": "Loky", "threading": "Threading", "dask": "Dask", "ray": "Ray"}[lib]
            fab = FD["cpu_split"][f"{short}|resident"]["serial"][f"{name}|{P}"]
            OUT["cpu"][f"{short}|{name}|{P}"] = dict(row=n, U=u, T1=T1, TP=TP, cohorts=r["cohorts"], sessions=r["sessions"])
            print(f"{n} | {short} | {name} | {P} | {T1:.2f} | {TP:.4f} | {r['cohorts']} | {r['sessions']} | {u:.4f} | {col:.4f} | "
                  f"{u - col:+.1e} | {fab:.4f} | {u - fab:+.1e}")
# serial rows in cpu_metrics.csv (any row type) for the reference value
print("serial reference check: every strong_scaling row of a group shares one T1_s:")
for plat in (LS6, SPR):
    t1s = sorted({round(float(r["T1_s"]), 6) for n, r in cpu if r["row_type"] == "strong_scaling" and r["platform"] == plat
                  and r["case"] == "N=168,K=4" and r["boundary"] == "resident"})
    print(f"  {plat}: T1_s values {t1s}")
# tab_cpu_perf printed values at 112 (rounded): E_ss, E_sess, rho; self-check
tab = {"Lonestar6": {"Loky": (0.51, 0.37, 0.71), "Threading": (0.45, 0.32, 0.71), "Dask": (0.46, 0.30, 0.66), "Ray": (0.50, 0.24, 0.48)},
       "Stampede3": {"Loky": (0.50, 0.38, 0.75), "Threading": (0.47, 0.32, 0.69), "Dask": (0.42, 0.29, 0.70), "Ray": (0.43, 0.24, 0.55)}}
print("plan step 1.5 self-check at 112: U against printed E_ss, and against printed E_sess / printed rho (both rounded in the table):")
for short, d in tab.items():
    for name, (ess, esess, rho) in d.items():
        u = OUT["cpu"][f"{short}|{name}|112"]["U"]
        print(f"  {short} {name}: U {u:.4f}; printed E_ss {ess:.2f} (match at 2 dp: {f'{u:.2f}' == f'{ess:.2f}'}); "
              f"printed E_sess/rho {esess / rho:.4f} (difference {u - esess / rho:+.4f})")
# 14-worker anomaly check (Stampede3 threading)
print("14-worker values, steady state (for the Stampede3 threading check):")
for short in ("Lonestar6", "Stampede3"):
    print("  " + short + ": " + ", ".join(f"{name} {OUT['cpu'][f'{short}|{name}|14']['U']:.3f} (TP {OUT['cpu'][f'{short}|{name}|14']['TP']:.2f} s)"
                                      for name in ("Loky", "Threading", "Dask", "Ray")))

# ================================================================ GPU, gpu_ext2610.csv
gx = rows_of(BASE / "derived" / "gpu_ext2610.csv")
thr = {(r["lane"], r["scale"]): (n, r) for n, r in gx if r["row_type"] == "throughput"}
ses = {(r["lane"], r["scale"]): (n, r) for n, r in gx if r["row_type"] == "session"}
eff = {(r["lane"], r["to_scale"]): (n, r) for n, r in gx if r["row_type"] in ("weak_efficiency", "strong_efficiency")}


def X(lane, s):
    n, r = thr[(lane, str(s))]
    return n, float(r["value"]), float(r["ci_low_thr"]), float(r["ci_high_thr"]), int(r["tokens_per_step"]), int(r["measured_steps"])


def window_check(lane, s):
    n, x, lo, hi, tps, steps = X(lane, s)
    ns, rs = ses[(lane, str(s))]
    t_steps = tps * steps / x
    return f"steps window {t_steps:.2f} s (tokens_per_step x measured_steps / value) against T_sess {float(rs['T_sess_s']):.2f} s (session row {ns})"


print()
print("=== 2. GPU W-small, Stampede3 H100, October runs (gpu_ext2610.csv); reference: one-GPU DDP lane 'Stampede3 H100 DDP (whole-run timing)' ===")
REF_S3 = "Stampede3 H100 DDP (whole-run timing)"
nref, xref, _, _, tref, _ = X(REF_S3, 1)
print(f"reference row {nref}: {xref:.1f} tokens/s, tokens_per_step {tref}; {window_check(REF_S3, 1)}")
print("  so the reference value is a steady-state (steps-window) rate, not a whole-run rate.")
S3 = [("DDP", REF_S3, "weak", "dp"), ("FSDP2", "Stampede3 H100 FSDP2", "weak", "dp"),
      ("Megatron Core", "Stampede3 H100 Megatron Core (fixed)", "weak", "dp"), ("JAX", "Stampede3 H100 JAX", "weak", "dp"),
      ("TP", "Stampede3 H100 TP (steps-window power)", "weak", "tp"), ("PP", "Stampede3 H100 PP (microbatched, metered)", "strong", "pp")]
REV_SC = {"DDP": 0.868, "FSDP2": 0.265, "Megatron Core": 0.328, "JAX": 0.939, "TP": 0.309, "PP": 0.104}
F5_S3 = {"DDP": {4: 0.868}, "FSDP2": {1: 0.302, 2: 0.272, 4: 0.265, 8: 0.264}, "Megatron Core": {1: 0.336, 2: 0.324, 4: 0.328},
         "JAX": {1: 0.989, 2: 0.937, 4: 0.939, 8: 0.815}, "TP": {1: 0.988, 2: 0.358, 4: 0.309}, "PP": {2: 0.144, 4: 0.104, 8: 0.073}}
print("method | P | row | tokens/s | tokens_per_step | U | interval from ci_low_thr/ci_high_thr over the fixed reference | F.5 | U - F.5 | matched-reference check")
OUT["s3"] = {}
for m, lane, kind, cls in S3:
    for s in (1, 2, 4, 8):
        if (lane, str(s)) not in thr:
            continue
        n, x, lo, hi, tps, steps = X(lane, s)
        u = x / (s * xref)
        f5 = F5_S3[m].get(s)
        if kind == "weak":
            ok_a = tps == s * tref
            if cls == "tp":
                chk = (f"global batch {tps} = P x {tref}: {ok_a} (reading a: global batch per GPU count matches the reference); "
                       f"reading b: each TP GPU processes the whole batch of {tps} tokens, against {tref} for the reference: "
                       f"{tps == tref}")
            else:
                chk = f"tokens per GPU {tps // s} = reference {tref}: {ok_a}"
        else:
            chk = f"global batch {tps} = reference {tref}: {tps == tref} (strong scaling, fixed global batch)"
        OUT["s3"][f"{m}|{s}"] = dict(row=n, U=u, lo=lo / (s * xref), hi=hi / (s * xref))
        f5s = "" if f5 is None else f"{f5:.3f}"
        d = "" if f5 is None else f"{u - f5:+.4f}"
        print(f"{m} | {s} | {n} | {x:.1f} | {tps} | {u:.4f} | [{lo / (s * xref):.4f}, {hi / (s * xref):.4f}] | {f5s} | {d} | {chk}")
print("own-scale efficiency rows (weak/strong_efficiency) at 4 GPUs for the F.5 last column:")
for m, lane, kind, cls in S3:
    if (lane, "4") in eff:
        n, r = eff[(lane, "4")]
        print(f"  {m}: row {n}, {r['row_type']} from {r['from_scale']} to 4: {float(r['value']):.4f}")
print("U divided by kTok/s per GPU at 4 GPUs: " + ", ".join(
    f"{m} {OUT['s3'][f'{m}|4']['U'] / (X(lane, 4)[1] / 4000):.6f}" for m, lane, _, _ in S3) + f"; 1000 / reference = {1000 / xref:.6f}")

print()
print("=== 3. Scorecard rows: the ten values of the plan (step 1.4) against this recomputation ===")
print("row | plan value | recomputed | difference | source rows")
for name, key in (("Loky", "Lonestar6|Loky|112"), ("Threading", "Lonestar6|Threading|112"), ("Dask", "Lonestar6|Dask|112"), ("Ray", "Lonestar6|Ray|112")):
    plan = {"Loky": 0.514, "Threading": 0.449, "Dask": 0.460, "Ray": 0.495}[name]
    u = OUT["cpu"][key]["U"]
    print(f"{name} | {plan:.3f} | {u:.4f} | {u - plan:+.4f} | cpu_metrics.csv row {OUT['cpu'][key]['row']} (T1_s and TP_s of that row)")
for m in ("DDP", "FSDP2", "Megatron Core", "JAX", "TP", "PP"):
    u = OUT["s3"][f"{m}|4"]["U"]
    print(f"{m} | {REV_SC[m]:.3f} | {u:.4f} | {u - REV_SC[m]:+.4f} | gpu_ext2610.csv row {OUT['s3'][f'{m}|4']['row']} over row {nref}")
# against the stored json itself
print("against computed_values_final_decision.json, key final: " + "; ".join(
    f"{m} {FD['final'][f'wsmall_s3|{m}']['U'] - OUT['s3'][f'{m}|4']['U']:+.1e}" for m in ("DDP", "FSDP2", "Megatron Core", "JAX", "TP", "PP")))

print()
print("=== 4. GPU W-small, Lonestar6 A100, October runs; reference: 'Lonestar6 A100 DDP (1000 steps)' at 1 GPU ===")
REF_L = "Lonestar6 A100 DDP (1000 steps)"
nrl, xrl, _, _, trl, _ = X(REF_L, 1)
print(f"reference row {nrl}: {xrl:.1f} tokens/s, tokens_per_step {trl}; {window_check(REF_L, 1)}")
LS = [("DDP direct", "Lonestar6 A100 DDP (1000 steps, P2P)", 3, 0.718), ("DDP default", "Lonestar6 A100 DDP (1000 steps)", 3, 0.129),
      ("DDP direct", "Lonestar6 A100 DDP 6 GPUs (P2P)", 6, 0.419), ("DDP default", "Lonestar6 A100 DDP 6 GPUs (default)", 6, 0.117),
      ("DDP socket (ordinary network between nodes)", "Lonestar6 A100 DDP 6 GPUs (socket)", 6, None),
      ("FSDP2 direct (1000 steps)", "Lonestar6 A100 FSDP2 (1000 steps, P2P)", 3, 0.355), ("FSDP2 default (1000 steps)", "Lonestar6 A100 FSDP2 (1000 steps)", 3, 0.097),
      ("FSDP2 default (200 steps)", "Lonestar6 A100 FSDP2", 3, None), ("FSDP2 default (200 steps, 4 nodes)", "Lonestar6 A100 FSDP2", 12, None),
      ("Megatron Core fixed direct", "Lonestar6 A100 Megatron Core (fixed, P2P)", 3, 0.325), ("Megatron Core fixed default", "Lonestar6 A100 Megatron Core (fixed)", 3, 0.104),
      ("Megatron Core fixed direct", "Lonestar6 A100 Megatron Core (fixed, P2P)", 6, 0.233), ("Megatron Core fixed default", "Lonestar6 A100 Megatron Core (fixed)", 6, 0.095),
      ("JAX (one settings lane)", "Lonestar6 A100 JAX", 3, 0.226), ("JAX (one settings lane, 4 nodes)", "Lonestar6 A100 JAX", 12, None),
      ("PP (strong)", "Lonestar6 A100 PP (microbatched, metered)", 2, 0.184), ("PP (strong)", "Lonestar6 A100 PP (microbatched, metered)", 4, 0.131)]
print("label | P | row | tokens/s | tokens_per_step | U | F.5 | U - F.5 | matched")
for lab, lane, s, f5 in LS:
    n, x, lo, hi, tps, steps = X(lane, s)
    u = x / (s * xrl)
    strong = lab.startswith("PP")
    ok = (tps == trl) if strong else (tps == s * trl)
    f5s = "not in F.5" if f5 is None else f"{f5:.3f}"
    d = "" if f5 is None else f"{u - f5:+.4f}"
    print(f"{lab} | {s} | {n} | {x:.1f} | {tps} | {u:.4f} | {f5s} | {d} | {ok} ({steps} steps)")

print()
print("=== 5. GPU W-large, Lonestar6 A100, October runs (gpu_ext2610.csv, 3 runs, 30 steps); reference: W-large DDP at 1 GPU ===")
REF_WL = "Lonestar6 A100 W-large DDP"
nwl, xwl, _, _, twl, _ = X(REF_WL, 1)
print(f"reference row {nwl}: {xwl:.1f} tokens/s, tokens_per_step {twl} (4 sequences of 1,024)")
print("method | setting | P | row | tokens/s | tokens_per_step | tokens per GPU | U | matched (per-GPU batch = 4096)")
for tag in ("DDP", "FSDP2", "Megatron Core", "TP"):
    for setting, suffix in (("default", ""), ("direct", " (P2P)")):
        lane = f"Lonestar6 A100 W-large {tag}{suffix}"
        for s in (1, 3, 6):
            if (lane, str(s)) not in thr:
                continue
            if s == 1 and setting == "direct":
                continue
            n, x, lo, hi, tps, steps = X(lane, s)
            u = x / (s * xwl)
            print(f"{tag} | {setting if s > 1 else 'one GPU'} | {s} | {n} | {x:.1f} | {tps} | {tps // s} | {u:.4f} | {tps // s == twl}")

print()
print("=== 6. GPU W-large, Lonestar6 A100, 11-22 runs (usefulness_method_2026-11-22.json), paired by round with one-GPU DDP ===")
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
G = use["gpu"]
q = G["ddp"]["tok_s_per_candidate"]["1g_default"]["values"]
print(f"reference: ddp 1g_default values {', '.join(f'{v:.1f}' for v in q)}; mean {sum(q) / 3:.1f}")
# tokens per step from the run rows (tok_s x step_s), to check the batch of each method
tps = {}
for r in use["runs"]["gpu"]:
    if r.get("tok_s") and r.get("step_s") and r["phase"] != "0":
        tps.setdefault((r["method"], r["gpus"]), set()).add(round(r["tok_s"] * r["step_s"]))
print("tokens per step from the run rows (tok_s x step_s): " + "; ".join(f"{k[0]} {k[1]} GPU {sorted(v)}" for k, v in sorted(tps.items())))
F5_WL = {"ddp": {"2_SYS": 0.602, "2_default": 0.601, "3_SYS": 0.512, "3_default": 0.052},
         "fsdp2": {"1": 0.759, "2_SYS": 0.386, "2_default": 0.431, "3_SYS": 0.357, "3_default": 0.075}}
for g in ("ddp", "fsdp2", "megatron", "tp"):
    Xv = {c: v["values"] for c, v in G[g]["tok_s_per_candidate"].items()}
    parts = []
    for c in ("1g_default", "2g_SYS", "2g_default", "3g_SYS", "3g_default"):
        n = int(c[0])
        m, lo, hi = tci([a / (n * b) for a, b in zip(Xv[c], q)], 4.303)
        key = "1" if n == 1 else f"{n}_{c.split('_')[1]}"
        f5 = F5_WL.get(g, {}).get(key)
        fd = FD["final"][f"wlarge|{g}"].get(key, {}).get("mean")
        parts.append(f"{c} {m:.4f} [{lo:.4f}, {hi:.4f}]" + ("" if f5 is None else f" (F.5 {f5:.3f})")
                     + ("" if fd is None else f" (json diff {m - fd:+.1e})"))
    print(f"{g}: " + "; ".join(parts))

print()
print("=== 7. Archived ladders (gpu_performance.csv, estimator uniform, metric total_throughput) ===")
gp = rows_of(BASE / "derived" / "gpu_performance.csv")
arch = {(r["platform"], int(r["ranks"])): (n, float(r["value"]), r["n_runs"]) for n, r in gp
        if r["row_type"] == "throughput" and r["estimator"] == "uniform" and r["metric"] == "total_throughput"}
for lane, ref in (("Stampede3 PVC (native XCCL)", "Stampede3 PVC (native XCCL)"), ("Stampede3 PVC (socket fallback)", "Stampede3 PVC (native XCCL)"),
                  ("Stampede3 H100", "Stampede3 H100")):
    nr, xr, _ = arch[(ref, 1)]
    vals = []
    for (p, s), (n, x, k) in sorted(arch.items()):
        if p == lane and s > 1:
            vals.append(f"{s}: {x / (s * xr):.4f} (row {n}, {k} runs)")
    print(f"{lane}, reference {ref} at 1 (row {nr}, {xr:.1f}): " + "; ".join(vals))
n4, x4, _ = arch[("Stampede3 H100", 4)]
print(f"October DDP at 4 Stampede3 H100 GPUs against the archived one-GPU run: {X(REF_S3, 4)[1] / (4 * arch[('Stampede3 H100', 1)][1]):.4f}")
for s in (3, 6, 12, 24):
    n, x, k = arch[("Lonestar6 A100", s)]
    print(f"archived Lonestar6 A100 DDP ladder at {s} GPUs (row {n}): U against the October one-GPU DDP {x / (s * xrl):.4f} (not in F.5)")

(HERE / "recompute_u.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
