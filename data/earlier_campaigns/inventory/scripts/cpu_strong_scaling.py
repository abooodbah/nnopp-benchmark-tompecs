"""Strong-scaling efficiency and NNoPP portability consistency from the CPU-validity study.

Read-only over the original study. Inputs (per platform):
  results/analysis/continuation_<sys>_validation_4/conditions.csv  (end_to_end_seconds, first_batch_seconds)
  results/analysis/continuation_<sys>_validation_4/phases.csv      (resident_batch_seconds, one row per resident batch)
The validation_4 directory is cumulative: 52 calibration sessions (pilot label, cases 112x3 and 224x3,
2 nodes, one cohort) + 312 confirmatory sessions (cases 56/168 x 1/4 batches, 6 nodes in 4 cohorts).

Averaging: mean over nodes within each cohort (cohort_id = Slurm job), then
equal weight across cohorts. Calibration cases have one cohort of two nodes -> plain two-node mean.

Timing boundaries:
  complete  = end_to_end_seconds (fresh outer process, child launch through exit; includes imports,
              worker readiness, input readiness, all batches, teardown, persistence)
  resident  = mean of resident_batch_seconds (batches 2..K; requires K >= 2)
  first     = first_batch_seconds
  batches   = first + sum(resident)  (sum of batch map timers only)

Speedup S_P = T_1 / T_P with T_1 the serial (P=1) session for the same case and same averaging.
Efficiency E_P = S_P / P (NNoPP eq. 6). ET slope = OLS slope of E on scale level (NNoPP Sec. 4.4);
reported against P and against log2(P), over {14,56,112} and over {1,14,56,112} with E_1 = 1.

Portability (NNoPP eq. 3-4) per backend and case: best_b = min over workers of the backend's time on
each platform; perf = 1/best_b; VR = 1 - mean(perf)/max(perf) over the two platforms; consistency = 1 - VR.
Also a speedup-normalized variant (not in NNoPP v1): perf = T1_platform / best_b, which removes the
per-core speed difference between platforms that the raw-time VR mostly measures.

Usage: python -I cpu_strong_scaling.py [ORIGINAL_ROOT] > output.txt
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from math import log2
from pathlib import Path

csv.field_size_limit(10**9)
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "raw" / "cpu_study"
SYSTEMS = {"ls6": "continuation_ls6_validation_4", "stampede3": "continuation_stampede3_validation_4"}
BACKENDS = ["joblib", "joblib_threading", "dask", "ray"]
LABEL = {"serial": "serial", "joblib": "loky", "joblib_threading": "threading", "dask": "dask", "ray": "ray"}
WORKERS = [14, 56, 112]


def load(system):
    d = ROOT / "results" / "analysis" / SYSTEMS[system]
    cond = list(csv.DictReader(open(d / "conditions.csv", encoding="utf-8")))
    resid = defaultdict(list)
    for r in csv.DictReader(open(d / "phases.csv", encoding="utf-8")):
        if r["phase"] == "resident_batch_seconds":
            resid[r["record_id"]].append(float(r["seconds"]))
    sessions = []
    for r in cond:
        if r["status"] != "ok":
            continue
        rb = resid.get(r["record_id"], [])
        first = float(r["first_batch_seconds"])
        sessions.append({
            "system": system, "cohort": r["cohort_id"], "node": r["block_id"],
            "backend": r["backend"], "P": int(r["workers"]),
            "N": int(r["task_count"]), "K": int(r["requested_batches"]),
            "complete": float(r["end_to_end_seconds"]), "first": first,
            "resident": st.mean(rb) if rb else None,
            "batches": first + sum(rb),
        })
    return sessions


def cohort_mean(vals):
    """vals: list of (cohort, value). Mean within cohort, then equal-weight cohorts."""
    by = defaultdict(list)
    for c, v in vals:
        if v is not None:
            by[c].append(v)
    if not by:
        return None, 0, 0
    return st.mean(st.mean(v) for v in by.values()), len(by), sum(len(v) for v in by.values())


def slope(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def table(sessions, system, N, K, metric):
    sel = [s for s in sessions if s["system"] == system and s["N"] == N and s["K"] == K]
    t = {}
    for be in ["serial"] + BACKENDS:
        for P in ([1] if be == "serial" else WORKERS):
            v = [(s["cohort"], s[metric]) for s in sel if s["backend"] == be and s["P"] == P]
            t[(be, P)] = cohort_mean(v)
    return t


def main():
    sessions = load("ls6") + load("stampede3")
    out = {"strong_scaling": [], "portability": []}
    cases = [(168, 4), (56, 4), (224, 3), (112, 3), (168, 1), (56, 1)]
    for N, K in cases:
        for system in SYSTEMS:
            for metric in (["resident", "batches", "complete"] if K > 1 else ["batches", "complete"]):
                t = table(sessions, system, N, K, metric)
                T1, ncoh, nsess = t[("serial", 1)]
                print(f"\n== {system} N={N} K={K} metric={metric}  serial T1={T1:.3f}s "
                      f"(cohorts={ncoh}, sessions={nsess})")
                print(f"{'backend':10s} {'P':>4s} {'T_P(s)':>10s} {'S_P':>8s} {'E_P':>7s}")
                for be in BACKENDS:
                    Es = []
                    for P in WORKERS:
                        TP, c, n = t[(be, P)]
                        S = T1 / TP
                        E = S / P
                        Es.append(E)
                        print(f"{LABEL[be]:10s} {P:4d} {TP:10.3f} {S:8.2f} {E:7.3f}")
                        out["strong_scaling"].append(dict(system=system, N=N, K=K, metric=metric,
                            backend=LABEL[be], P=P, T1=T1, TP=TP, S=S, E=E, cohorts=c, sessions=n))
                    s_lin = slope(WORKERS, Es)
                    s_log = slope([log2(p) for p in WORKERS], Es)
                    s_log1 = slope([0] + [log2(p) for p in WORKERS], [1.0] + Es)
                    print(f"{'':10s} ET slope: dE/dP={s_lin:+.5f}/worker, dE/dlog2P={s_log:+.4f} "
                          f"(3 levels), dE/dlog2P incl. P=1={s_log1:+.4f}")
                    out["strong_scaling"].append(dict(system=system, N=N, K=K, metric=metric,
                        backend=LABEL[be], slope_per_worker=s_lin, slope_per_log2P=s_log,
                        slope_per_log2P_incl_P1=s_log1))
        # portability: best time per backend (over workers) on each platform
        for metric in (["resident", "complete"] if K > 1 else ["complete"]):
            print(f"\n== Portability N={N} K={K} metric={metric}")
            print(f"{'backend':10s} {'best LS6':>16s} {'best SPR':>16s} {'VR':>7s} {'consistency':>11s}")
            for be in ["serial"] + BACKENDS:
                best = {}
                for system in SYSTEMS:
                    t = table(sessions, system, N, K, metric)
                    cands = [(t[(be, P)][0], P) for P in ([1] if be == "serial" else WORKERS)
                             if t[(be, P)][0] is not None]
                    best[system] = min(cands)
                perf = [1 / best[s][0] for s in SYSTEMS]
                VR = 1 - st.mean(perf) / max(perf)
                # speedup-normalized variant: best own-platform speedup T1_platform / best_b
                spd = [table(sessions, s, N, K, metric)[("serial", 1)][0] / best[s][0] for s in SYSTEMS]
                VRs = 1 - st.mean(spd) / max(spd)
                print(f"{LABEL[be]:10s} {best['ls6'][0]:10.3f}@{best['ls6'][1]:<4d} "
                      f"{best['stampede3'][0]:10.3f}@{best['stampede3'][1]:<4d} {VR:7.4f} {1-VR:11.4f}"
                      f"   speedup LS6/SPR {spd[0]:6.2f}/{spd[1]:6.2f} consistency_S={1-VRs:.4f}")
                out["portability"].append(dict(N=N, K=K, metric=metric, backend=LABEL[be],
                    best_ls6=best["ls6"][0], best_ls6_P=best["ls6"][1],
                    best_spr=best["stampede3"][0], best_spr_P=best["stampede3"][1],
                    VR=VR, consistency=1 - VR, speedup_ls6=spd[0], speedup_spr=spd[1],
                    consistency_speedup=1 - VRs))
    dest = Path(__file__).resolve().parent.parent / "cpu_strong_scaling_results.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
