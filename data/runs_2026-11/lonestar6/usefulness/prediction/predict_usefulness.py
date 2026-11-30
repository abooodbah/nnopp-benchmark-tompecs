"""Step 2a of paper_v2/PLAN_usefulness_per_method_2026-11-21.md: predicted per-method usefulness U, written before
any step 2 job is submitted.

Inputs (read only):
  analysis/cpu_metrics.csv  strong_scaling rows, Lonestar6, boundary complete (harness end_to_end_seconds)
  runs_2026-11/analysis_tompecs/results_tompecs_2026-11-19.json  the 11-19 GPU runs (Appendix B and C)
Output: runs_2026-11/lonestar6/prediction_inputs_usefulness_2026-11-21.json
The markdown prediction file quotes these numbers. The model is fixed here and is not changed after the runs.
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
CPU_CSV = BASE / "analysis" / "cpu_metrics.csv"
GPU_JSON = HERE.parent / "analysis_tompecs" / "results_tompecs_2026-11-19.json"
OUT = HERE / "prediction_inputs_usefulness_2026-11-21.json"

LIBS = {"loky": "joblib", "threading": "joblib_threading", "dask": "dask", "ray": "ray"}
CASES = ["N=168,K=4", "N=56,K=4", "N=168,K=1", "N=56,K=1"]
LADDER = [14, 56, 112]
HS = [10, 100, 1000]


def U(H, C, R, Rs):
    return H * Rs / (C + H * R)


# ------------------------------------------------------------------ CPU
rows = [r for r in csv.DictReader(open(CPU_CSV, newline="", encoding="utf-8"))
        if r["row_type"] == "strong_scaling" and r["platform"].startswith("Lonestar6") and r["boundary"] == "complete"]
T = {(r["case"], r["backend"], int(r["P"])): float(r["TP_s"]) for r in rows}
T1 = {r["case"]: float(r["T1_s"]) for r in rows}

# check: the one-case rule's testing cost (Cal112/3, policy "fresh") is 2 sessions of every candidate at N=112, K=3,
# serial included: 1,634.13 node-s in cpu_metrics.csv (calibration_cost row)
c_check = 2 * (sum(T[("N=112,K=3", b, p)] for b in LIBS for p in LADDER) + T1["N=112,K=3"])
assert abs(c_check - 1634.1311787078157) < 0.01, c_check

cpu = {"check_one_case_rule_C_node_s": c_check}
for lib in LIBS:
    # candidates: 14, 56, 112 workers and the untested default (expected 128 workers on a 128-core node). No existing
    # run at 128 workers, so the default is predicted with the 112-worker values (stated as an assumption).
    tt = {p: {c: T[(c, lib, p)] for c in CASES} for p in LADDER}
    tt["default"] = dict(tt[112])
    cal = {p: T[("N=112,K=3", lib, p)] for p in LADDER}
    cal["default"] = cal[112]
    C = 2 * sum(cal.values())                      # two sessions per tested candidate, default included
    C_wo_default = 2 * sum(cal[p] for p in LADDER)
    rec = min(LADDER, key=lambda p: cal[p])        # the default ties with 112 under the proxy; it cannot be ranked
    R = sum(tt[rec].values())
    Rs = sum(min(tt[k][c] for k in tt) for c in CASES)
    Rd = sum(tt["default"].values())
    tau = C / R
    Hstar = C / (Rd - R) if Rd > R else None
    cpu[lib] = dict(candidates_calibration_s=cal, recommendation=rec, C=C, C_without_default=C_wo_default, R=R,
                    R_star=Rs, R_default=Rd, R_star_over_R=Rs / R, tau=tau, H_star=Hstar,
                    U={h: U(h, C, R, Rs) for h in HS},
                    per_case_s={str(k): v for k, v in tt.items()})

# ------------------------------------------------------------------ GPU
g = json.load(open(GPU_JSON, encoding="utf-8"))["gpu"]
big, cal19 = g["W-large"], g["testing_cost"]["calibration"]
JOB_TOK = 1000 * 3 * 4 * 1024   # one training task = 1,000 steps of 12,288 tokens, as in 11-19 Appendix C section 4
gpu = {}
for m in ("ddp", "fsdp2", "megatron", "tp"):
    d1, ds, dd = big[m]["1gpu"], big[m]["3gpu_SYS"], big[m]["3gpu_default"]
    job = {"1g_default": d1["overhead_s"]["mean"] + JOB_TOK / d1["tok_s"]["mean"],
           "3g_SYS": ds["overhead_s"]["mean"] + JOB_TOK / ds["tok_s"]["mean"],
           "3g_default": dd["overhead_s"]["mean"] + JOB_TOK / dd["tok_s"]["mean"]}
    # calibration run (3 warm-up + 15 measured steps): 3-GPU runs measured on 11-19 (phase 1); 1 GPU predicted as
    # overhead + 18 one-GPU steps; 2-GPU candidates predicted with the 3-GPU calibration time of the same setting
    calrun = {"1g_default": d1["overhead_s"]["mean"] + 18 * d1["step_s"]["mean"],
              "2g_default": cal19[f"{m}_default"]["node_s"], "2g_SYS": cal19[f"{m}_SYS"]["node_s"],
              "3g_default": cal19[f"{m}_default"]["node_s"], "3g_SYS": cal19[f"{m}_SYS"]["node_s"]}
    C = sum(calrun.values())
    # recommendation: highest calibration tokens/s; on 11-19 3 GPUs with direct copies was the fastest for every
    # method; the 2-GPU candidates are assumed slower than it (no existing data)
    rec = max(job, key=lambda k: -job[k])
    R, Rs, Rd = job[rec], min(job.values()), job["3g_default"]
    gpu[m] = dict(job_node_s=job, calibration_run_s=calrun, recommendation=rec, C=C, R=R, R_star=Rs, R_default=Rd,
                  R_star_over_R=Rs / R, tau=C / R, H_star=C / (Rd - R) if Rd > R else None,
                  U={h: U(h, C, R, Rs) for h in HS})

json.dump(dict(cpu=cpu, gpu=gpu, inputs=dict(cpu_csv=str(CPU_CSV.relative_to(BASE)),
                                             gpu_json=str(GPU_JSON.relative_to(BASE)))),
          open(OUT, "w", encoding="utf-8"), indent=1)

print("CPU check C(one-case rule) =", round(c_check, 2))
print("| Method | rec | C | R | R* | R_default | R*/R | tau | H* | U10 | U100 | U1000 |")
for k, v in list(cpu.items())[1:] + list(gpu.items()):
    hs = "never" if v["H_star"] is None else f"{v['H_star']:.2f}"
    print(f"| {k} | {v['recommendation']} | {v['C']:.1f} | {v['R']:.1f} | {v['R_star']:.1f} | {v['R_default']:.1f} | "
          f"{v['R_star_over_R']:.3f} | {v['tau']:.2f} | {hs} | {v['U'][10]:.3f} | {v['U'][100]:.3f} | {v['U'][1000]:.3f} |")
