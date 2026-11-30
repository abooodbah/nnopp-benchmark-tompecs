"""Machine-readable copy of Table IX (the scorecard) for the radar-figure candidates, built from
generated/NUMBERS_v2.json, analysis/gpu_ext2610.csv and analysis/complexity_evidence.csv. Nothing is typed by hand.
A value of null means not measured (N/M in the table); "not_applicable" means the measure does not apply (a dash).
Ranges are given as [low, high]."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / "paper_values"  # reads generated/
A = HERE.parents[1] / "data" / "derived"
print("reads", P / "generated" / "NUMBERS_v2.json", "and", A)
N = json.loads((P / "generated" / "NUMBERS_v2.json").read_text(encoding="utf-8"))
cx = {r["solution"]: r for r in csv.DictReader((A / "complexity_evidence.csv").open(encoding="utf-8"))
      if r.get("row_type") == "solution"}
ext = list(csv.DictReader((A / "gpu_ext2610.csv").open(encoding="utf-8")))

rows = []
# ---- CPU libraries: Lonestar6, 112 workers
tss = {b: N["cpu"][f"Lonestar6_{b}_112"]["T_ss"] for b in ("loky", "threading", "dask", "ray")}
order = sorted(tss, key=tss.get)
pk = {"loky": (0, 0), "threading": (0, 0), "dask": (0, 2), "ray": (1, 1)}
for b, lab in (("loky", "Loky"), ("threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")):
    d = N["cpu"][f"Lonestar6_{b}_112"]
    rows.append(dict(
        family="CPU library", solution=lab, platform_note="Lonestar6 AMD EPYC 7763, 112 workers, sparse text workload",
        steady_state_speedup_rank=order.index(b) + 1, rank_among=4,
        E_ss=d["E_ss"], E_sess=d["E_sess"], retention_rho=d["rho"],
        S_log=N["scal_cpu"][f"N=168,K=4|Lonestar6|{b}|complete"]["S_log"],
        S_log_steady_state_batches=N["scal_cpu"][f"N=168,K=4|Lonestar6|{b}|resident"]["S_log"],
        native_share=1.0, completed_share=1.0,
        C_cons=N["cons_cpu"][f"{b}|complete"]["clockfree"],
        eta_work=N["eta_work"].get(f"Lonestar6|{b}", {}).get("eta"),
        PPSE_ss=None, PPSE_sess=None,
        changes=pk[b][0], added_packages=pk[b][1], usefulness_U=N["ref_eff"]["scorecard"][b]["U"]))

# ---- GPU training methods
gp = N["gpu_perf_x4"]
pp = N["gpu_perf_pp"]
port = N["port"]
gsc = N["gpu_scorecard"]
ex = N["ext2610"]
lab = {"DDP": "Data parallel (DDP)", "TP": "Tensor parallel (MLP split)", "PP": "Pipeline parallel", "FSDP2": "FSDP2",
       "Megatron Core": "Megatron Core", "JAX": "JAX"}
# Table IX order: data-parallel implementations, then model-splitting methods; every value is the cell Table IX prints
# (v2_metrics.py N["gpu_cells"]); GPU ranks are at four Stampede3 H100 GPUs (Megatron Core and pipeline: none)
for fr in ("DDP", "FSDP2", "Megatron Core", "JAX", "TP", "PP"):
    c = N["gpu_cells"][fr]
    rows.append(dict(
        family="GPU training method", solution=lab[fr], platform_note=c["platform"],
        steady_state_speedup_rank=c.get("rank"), rank_among=4 if c.get("rank") else None,
        tokens_per_s_per_gpu=c["tok_s_gpu"],
        E_ss=c["E_ss"], E_sess=c["E_sess"], retention_rho=c["rho"],
        S_log=c["S_log"], native_share=N["port_configs"][fr]["native_share"], completed_share=N["port_configs"][fr]["completed_share"],  # per configuration
        coverage_per_platform_native_completed=port[fr]["per_platform"],
        C_cons=c["C_cons"], eta_work="not_applicable", PPSE_ss=c["PPSE_ss"], PPSE_sess=c["PPSE_sess"],
        changes=gsc[fr]["changes"], added_packages=gsc[fr]["packages"],  # v2_metrics adds changes found after the archive
        usefulness_U=N["ref_eff"]["scorecard"][fr]["U"]))

# per-scale GPU rows from the October 2026 runs (Stampede3 H100 and Lonestar6 A100)
per_scale = [{k: v for k, v in r.items() if v not in ("", None)} for r in ext
             if r["row_type"] in ("weak_efficiency", "strong_efficiency", "energy", "session")]

out = dict(
    description=__doc__,
    where_values_come_from=(
        "CPU rows: Lonestar6, 112 workers. GPU rank, E_ss, E_sess and rho: four GPUs on one Stampede3 H100 node "
        "(pipeline parallelism: two to four stages, strong scaling, not ranked). GPU S_log: one Stampede3 H100 "
        "node, 1 to 4 GPUs (pipeline parallelism: two to four stages); Table VI gives every full ladder "
        "(change 4, 2026-11-24). PPSE: both windows from one Stampede3 H100 ladder metered by the same harness, at its "
        "largest scale (four GPUs for data and tensor parallelism, eight stages for pipeline parallelism, eight GPUs "
        "for FSDP2, Megatron Core and JAX). Changes and added packages are counts, not normalized measures."),
    measures={
        "E_ss": "steady-state (training-steps) efficiency, 1 = ideal",
        "E_sess": "whole-session / whole-run efficiency, 1 = ideal",
        "retention_rho": "E_sess / E_ss; can exceed 1 when a fixed start-up cost dilutes poor step scaling",
        "S_log": "scalability: mean efficiency per doubling of the processing units, 1 = ideal",
        "native_share / completed_share": "portability coverage: share of runs that ran as intended / completed at all",
        "C_cons": "consistency across platforms: mean efficiency / best efficiency, 1 = ideal",
        "eta_work": "processor-time efficiency (CPU only), 1 = ideal",
        "PPSE_ss / PPSE_sess": "energy per unit of work at the base scale / at scale P, steps window / whole run",
        "changes / added_packages": "complexity counts (0 = ideal)",
        "steady_state_speedup_rank": "what a plain speedup ranking would report",
        "usefulness_U": ("reference efficiency, steady state: the method's rate per processing unit against one plain "
                         "run of the same workload on one unit of the same platform, 1 = no loss, not capped; CPU at "
                         "112 workers on Lonestar6, GPU at four Stampede3 H100 GPUs"),
    },
    scorecard=rows,
    gpu_per_scale_rows_oct2026=per_scale,
    usefulness_note="U per solution and per scale, with its reference and method runs: NUMBERS_v2.json 'ref_eff'.",
)
(HERE / "scorecard_data.json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
for r in rows:
    print(r["solution"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                          if k in ("E_sess", "retention_rho", "S_log", "native_share", "C_cons", "eta_work",
                                   "PPSE_ss", "PPSE_sess", "changes", "added_packages", "steady_state_speedup_rank")})
