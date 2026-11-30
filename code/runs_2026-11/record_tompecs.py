"""Per-run record of the 2026-11-19 TOMPECS runs (every GPU and CPU run, one row each).

Reuses the readers in analyze_tompecs.py (importing it re-runs that analysis and rewrites its two outputs unchanged).
Writes only under runs_2026-11/analysis_tompecs/:
  gpu_runs_2026-11-19.csv, cpu_runs_2026-11-19.csv, RUN_RECORD_2026-11-19.md
"""
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_tompecs as A  # noqa: E402

OUT = A.OUT
PHASE = {"0": "pre-flight", "1": "calibration", "2": "1 GPU", "3": "3 GPUs, direct copies", "4": "3 GPUs, default",
         "5": "W-xl"}

# Jobs as reported by sacct on Lonestar6 (read 2026-11-19 after the runs). SU = node-hours x queue rate; the rates
# (gpu-a100-dev 3 SU, development 1 SU per node-hour) reproduce the measured balance change 3,027 -> 3,016 = 11 SU.
# Times: sacct prints Lonestar6 local time (US Central, UTC-6 on 2026-11-19); converted here to UTC.
JOBS = [
    ("3595336", "development", "c303-006", "10:30:36", "10:53:22", "00:22:46", 1, "CPU, 40 runs", "COMPLETED"),
    ("3595350", "gpu-a100-dev", "c301-002", "10:43:39", "12:41:11", "01:57:32", 3, "GPU part 1, 52 runs", "COMPLETED"),
    ("3595351", "gpu-a100-dev", "c301-002", "12:42:02", "14:17:08", "01:35:06", 3, "GPU part 2, 34 runs", "COMPLETED"),
    ("3595354", "gpu-a100-dev", "", "", "", "00:00:00", 3, "spare, nothing left to run", "CANCELLED"),
]
FU_JOBS = [
    ("3595974", "gpu-a100-dev", "c301-004", "16:27:15", "17:40:33", "01:13:18", 3,
     "follow-up 1: cause of the FSDP2 spread, 35 runs", "COMPLETED"),
    ("3595975", "gpu-a100-dev", "", "", "", "00:00:00", 3,
     "follow-up 2 as first submitted; cancelled while waiting and resubmitted inside 3596099", "CANCELLED"),
    ("3596099", "gpu-a100-dev", "c301-002", "19:15:50", "20:22:46", "01:06:56", 3,
     "follow-ups 2 and 3: W-xl step split, longer W-xl runs; 9 runs, 9 split measurements", "COMPLETED"),
]


def hms(s):
    h, m, x = (int(v) for v in s.split(":"))
    return h + m / 60 + x / 3600


def f(x, p):
    return "" if x is None else f"{x:.{p}f}"


# ------------------------------------------------------------------ GPU, one row per run
lx = A.lx
gcols = ["run_id", "job_id", "phase", "round", "model", "method", "gpus", "nccl_p2p_level", "status", "failure_class",
         "launch_to_exit_s", "startup_s", "warmup_s", "steady_s", "measured_steps", "tokens_per_step", "tok_s",
         "step_s", "share_of_peak", "loss_first", "loss_peak", "loss_peak_step", "loss_last", "peak_alloc_gib",
         "peak_reserved_gib", "gpu_energy_steady_j", "gpu_j_per_token", "gpu_mean_w", "cpu_pkg_energy_run_j",
         "cpu_pkg_mean_w"]
grows = []
order = [r["run_id"] for r in csv.DictReader(open(A.G / "launch_exit.csv", newline=""))]
for rid in order:
    r, L = A.runs.get(rid), lx[rid]
    row = dict(run_id=rid, job_id=L["job_id"], phase=L["phase"], round=L["round"], model=L["model"],
               method=L["method"], gpus=L["gpus"], nccl_p2p_level=L["nccl_p2p_level"],
               launch_to_exit_s=f((int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9, 1))
    if r:
        row.update(status=r["status"], failure_class=r["failure_class"], peak_alloc_gib=f(float(r["peak_mem_alloc_gib"]), 2)
                   if r["peak_mem_alloc_gib"] else "", peak_reserved_gib=f(float(r["peak_mem_res_gib"]), 2)
                   if r["peak_mem_res_gib"] else "")
        if r["status"] in "NC" and r["t_steady_start"]:
            ts, tw, t0, t1 = (int(r[k]) for k in ("t_session_start", "t_warmup_start", "t_steady_start", "t_steady_end"))
            row.update(startup_s=f((tw - ts) / 1e9, 1), warmup_s=f((t0 - tw) / 1e9, 1))
    m = A.metrics(rid) if r else None
    if m:
        ss = A.steps(rid)
        pk = max(ss, key=lambda s: s["loss"])
        row.update(steady_s=f(m["step_s"] * m["n_steps"], 2), measured_steps=m["n_steps"],
                   tokens_per_step=r["tokens_per_step"], tok_s=f(m["tok_s"], 0), step_s=f(m["step_s"], 4),
                   share_of_peak=f(m["tok_s"] * A.F[r["model"]] / (m["gpus"] * A.A100_PEAK), 4),
                   loss_first=f(m["loss_first"], 3), loss_peak=f(pk["loss"], 3), loss_peak_step=pk["idx"] + 1,
                   loss_last=f(m["loss_last"], 3), gpu_energy_steady_j=f(m.get("energy_j"), 0),
                   gpu_j_per_token=f(m.get("j_per_tok"), 4), gpu_mean_w=f(m.get("mean_w"), 0),
                   cpu_pkg_energy_run_j=f(m.get("cpu_pkg_j_run"), 0), cpu_pkg_mean_w=f(m.get("cpu_pkg_w_run"), 0))
    grows.append(row)
with open(OUT / "gpu_runs_2026-11-19.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, gcols)
    w.writeheader()
    w.writerows(grows)

# ------------------------------------------------------------------ CPU, one row per run
cl = {r["run_id"]: r for r in csv.DictReader(open(A.C / "results" / "launch_exit.csv", newline=""))}
ccols = ["run_id", "job_id", "round", "library", "workers", "status", "launch_to_exit_s", "complete_session_s",
         "startup_s", "first_batch_s", "batch2_s", "batch3_s", "batch4_s", "steady_per_batch_s", "teardown_s",
         "framework_import_s", "driver_peak_rss_mib"]
crows = []
for rid in [r["run_id"] for r in csv.DictReader(open(A.C / "results" / "launch_exit.csv", newline=""))]:
    j, L = A.SLIM.get(rid), cl[rid]
    tm = (j or {}).get("timings") or {}
    rb = tm.get("resident_batch_seconds") or []
    crows.append(dict(
        run_id=rid, job_id=L["job_id"], round=L["round"], library=L["backend"], workers=L["workers"],
        status=(j or {}).get("status", "missing"), launch_to_exit_s=f((int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9, 2),
        complete_session_s=f(tm.get("end_to_end_seconds"), 2), startup_s=f(tm.get("entry_to_data_ready_seconds"), 2),
        first_batch_s=f(tm.get("first_batch_seconds"), 3),
        **{f"batch{i + 2}_s": f(v, 3) for i, v in enumerate(rb[:3])},
        steady_per_batch_s=f(st.mean(rb), 3) if rb else "", teardown_s=f(tm.get("teardown_seconds"), 2),
        framework_import_s=f(tm.get("framework_import_seconds"), 2),
        driver_peak_rss_mib=f((j or {}).get("driver_peak_rss_bytes") / 2**20, 0) if (j or {}).get("driver_peak_rss_bytes") else ""))
with open(OUT / "cpu_runs_2026-11-19.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ccols)
    w.writeheader()
    w.writerows(crows)

# ------------------------------------------------------------------ markdown record
su_tot = sum(hms(e) * r for _, _, _, _, _, e, r, _, _ in JOBS)
M = ["# TOMPECS runs: complete record (2026-11-19)", "",
     "Every run of `paper_v2/experiment_plan_tompecs_2026-11-19.md`, one row each, generated by "
     "`../record_tompecs.py` from the records in `../results/lonestar6/tompecs/`. The findings and intervals are in "
     "`REPORT_2026-11-19.md` and `results_tompecs_2026-11-19.md`; the same rows as CSV are in "
     "`gpu_runs_2026-11-19.csv` (all columns) and `cpu_runs_2026-11-19.csv`. The paper was not edited.", "",
     "## Jobs and allocation charge", "",
     "| Job | Queue | Node | Start (UTC) | End (UTC) | Elapsed | SU per node-hour | SU | What | State |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for jid, q, node, s, e, el, rate, what, state in JOBS:
    M.append(f"| {jid} | {q} | {node} | {s} | {e} | {el} | {rate} | {hms(el) * rate:.2f} | {what} | {state} |")
M += ["", f"Total charge: {su_tot:.1f} SU. Project <account> balance: 3,027 SU before the jobs, 3,016 SU after "
      "(taccinfo read again later the same day; an earlier reading of 3,021 had not caught up). The allocation expires "
      "2026-11-30.", "",
      "Statuses: N native, C native after the site change (NCCL_P2P_LEVEL=SYS, direct GPU copies), U unsupported "
      "(out of memory), X failed. Counts: " + ", ".join(
          f"{k} {sum(1 for g in grows if g.get('status') == k)}" for k in "NCUX") + f" of {len(grows)} GPU runs; "
      f"{sum(1 for c in crows if c['status'] == 'ok')} of {len(crows)} CPU runs ok.", "",
      "## GPU runs (Lonestar6 c301-002, 3 x A100 40 GB)", "",
      "Times in seconds. Start-up is process start to the first warm-up step; steady is the measured steps. GPU "
      "energy is the board power of the run's GPUs over the measured steps (10 Hz log); CPU energy is the two RAPL "
      "packages over launch to exit. Share of peak uses 312 TFLOP/s per GPU.", "",
      "| Run | Job | Status | Launch to exit | Start-up | Warm-up | Steady | Steps | Tokens/s | Step s | Share of peak "
      "| Loss first / peak (step) / last | Alloc / reserved GiB | GPU J/token | GPU W | CPU pkg W |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for ph in ["0", "1", "5", "2", "3", "4"]:
    sub = [g for g in grows if g["phase"] == ph]
    if not sub:
        continue
    M.append(f"| **Phase {ph}: {PHASE[ph]}** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |")
    for g in sorted(sub, key=lambda g: (g["model"], g["method"], g["gpus"], g["nccl_p2p_level"], g["round"])):
        loss = (f"{g.get('loss_first')} / {g.get('loss_peak')} ({g.get('loss_peak_step')}) / {g.get('loss_last')}"
                if g.get("loss_first") else g.get("failure_class", ""))
        M.append(f"| {g['run_id']} | {g['job_id']} | {g.get('status', '')} | {g['launch_to_exit_s']} | "
                 f"{g.get('startup_s', '')} | {g.get('warmup_s', '')} | {g.get('steady_s', '')} | "
                 f"{g.get('measured_steps', '')} | {g.get('tok_s', '')} | {g.get('step_s', '')} | "
                 f"{g.get('share_of_peak', '')} | {loss} | {g.get('peak_alloc_gib', '')} / {g.get('peak_reserved_gib', '')} | "
                 f"{g.get('gpu_j_per_token', '')} | {g.get('gpu_mean_w', '')} | {g.get('cpu_pkg_mean_w', '')} |")
M += ["", "Phase 5 ran before phases 2 to 4 (the order in the job). Within a round of phases 2 to 4 each method ran "
      "1 GPU, then 3 GPUs with direct copies, then 3 GPUs at default settings; the method order rotated by round.", "",
      "## CPU runs (Lonestar6 c303-006, 112 workers, 168 tasks in 4 batches)", "",
      "Times in seconds. Steady is the mean of batches 2 to 4. Complete session is entry to final result.", "",
      "| Run | Status | Launch to exit | Complete session | Start-up | Batch 1 | Batch 2 | Batch 3 | Batch 4 | "
      "Steady per batch | Teardown | Import | Driver RSS MiB |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for c in sorted(crows, key=lambda c: (c["library"], c["round"])):
    M.append(f"| {c['run_id']} | {c['status']} | {c['launch_to_exit_s']} | {c['complete_session_s']} | {c['startup_s']} | "
             f"{c['first_batch_s']} | {c.get('batch2_s', '')} | {c.get('batch3_s', '')} | {c.get('batch4_s', '')} | "
             f"{c['steady_per_batch_s']} | {c['teardown_s']} | {c['framework_import_s']} | {c['driver_peak_rss_mib']} |")
M += ["", "Runs within a CPU round went in the order joblib, ray, joblib_threading, dask (rotated by round as in the job "
      "script; the launch order is in `../results/lonestar6/tompecs/cpu/results/launch_exit.csv`).", ""]
# ------------------------------------------------------------------ follow-up jobs (evening)
FUC = OUT / "gpu_followup_runs_2026-11-19.csv"
FUJ = OUT / "followup_2026-11-19.json"
if FUC.exists() and FUJ.exists():
    import json
    fu = list(csv.DictReader(open(FUC, newline="")))
    FJ = json.loads(FUJ.read_text(encoding="utf-8"))
    su_fu = sum(hms(e) * r for _, _, _, _, _, e, r, _, _ in FU_JOBS)
    M += ["## Follow-up jobs (same day, evening)", "",
          "Submitted after the main results, to find the cause of the FSDP2 spread (job 1), split the W-xl step into "
          "compute and exchange (job 2) and run W-xl longer (job 3). Scripts: `../lonestar6/followup_*.sbatch`, "
          "`followup_common.sh`, `wxl_split.py`, and `nnopp_tompecs_bench.py` with two new options whose defaults "
          "reproduce the main runs (`--loss-readback step|end`, `--profile-last N`). Records: "
          "`../results/lonestar6/tompecs_followup/`; analysis `../analyze_followup.py` -> `followup_2026-11-19.{json,md}`.",
          "", "| Job | Queue | Node | Start (UTC) | End (UTC) | Elapsed | SU per node-hour | SU | What | State |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for jid, q, node, s, e, el, rate, what, state in FU_JOBS:
        M.append(f"| {jid} | {q} | {node} | {s} | {e} | {el} | {rate} | {hms(el) * rate:.2f} | {what} | {state} |")
    M += ["", f"Follow-up charge: {su_fu:.1f} SU; with the main runs, {su_tot + su_fu:.1f} SU for the day.", "",
          "Statuses: " + ", ".join(f"{k} {FJ['status_counts'][k]}" for k in "NCUX") + f" of {len(fu)} runs "
          "(2 of them smoke runs of the new code paths: f0_, g0_).", "",
          "Run names: f1 FSDP2 one GPU (rbstep/rbend = loss read back every step or only at the end; log/nolog = 10 Hz "
          "power log on or off); f2 DDP one GPU; f3 FSDP2 three GPUs with direct copies; f4 Megatron Core with three "
          "GPUs run before one; g2 W-xl FSDP2 with the last 5 steps' GPU kernels recorded; g3 W-xl FSDP2, 5 + 150 "
          "steps. Slow steps are steps longer than 300 ms (October's slowest FSDP2 one-GPU step was 327 ms); the "
          "share is meaningless for three-GPU runs, whose every step is longer.", "",
          "| Run | Job | Status | Power log | Harness flags | Launch to exit | Start-up | Tokens/s | Median step ms "
          "| p95 step ms | Slowest step ms | Slow-step share | Alloc GiB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(fu, key=lambda r: (r["run_id"][:2], r["run_id"][:-4], r["round"])):
        M.append(f"| {r['run_id']} | {r['job_id']} | {r['status']} | {'on' if r['power_log'] == '1' else 'off'} | "
                 f"{r['harness_args'] or '(none)'} | {r['launch_to_exit_s']} | {r['startup_s']} | {r['tok_s']} | "
                 f"{r['step_ms_median']} | {r['step_ms_p95']} | {r['step_ms_max']} | {r['slow_steps_share']} | "
                 f"{r['peak_alloc_gib']} |")
    S = FJ["wxl_split"]
    lr = S.get("long_runs", {}).get("runs", [])
    if lr:
        M += ["", "Loss in the longer W-xl runs (g3):", "", "| Run | First | Peak (step) | Last | First step below the first |",
              "|---|---|---|---|---|"]
        for x in lr:
            M.append(f"| {x['run']} | {x['loss_first']:.4f} | {x['loss_peak']:.4f} ({x['loss_peak_step']}) | "
                     f"{x['loss_last']:.4f} | {x['first_step_below_first']} |")
    M += ["", "Split measurements (wxl_split.py; c301-002):", "",
          "| Measurement | Value per repeat |", "|---|---|"]
    sp_dir = HERE_FU = A.HERE.parents[1] / "data" / "runs_2026-11" / "lonestar6" / "tompecs_followup" / "gpu_followup" / "split"
    for f in sorted(sp_dir.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["what"] == "compute":
            M.append(f"| {f.stem} (W-{d['size']}) | forward + backward {d['fwd_bwd_s_mean']:.4f} s (fastest "
                     f"{d['fwd_bwd_s_min']:.4f}); AdamW on a one-third shard {d['adamw_third_shard_s_mean']:.4f} s; "
                     f"{d['peak_alloc_gib_fwd_bwd']:.1f} GiB |")
        else:
            t = {o["label"]: o for o in d["results"]}
            M.append(f"| {f.stem} (W-{d['size']}) | 1.41 GB all-reduce {t['probe_repeat_1.4GB_bf16']['busbw_GBps']:.2f} GB/s; "
                     f"block all-gather {t['block_all_gather_bf16']['seconds'] * 1e3:.2f} ms "
                     f"({t['block_all_gather_bf16']['busbw_GBps']:.2f} GB/s); block reduce-scatter "
                     f"{t['block_reduce_scatter_fp32']['seconds'] * 1e3:.2f} ms "
                     f"({t['block_reduce_scatter_fp32']['busbw_GBps']:.2f} GB/s); exchange per step if serial "
                     f"{d['exchange_per_step_s_if_serial']:.3f} s |")
    M.append("")
(OUT / "RUN_RECORD_2026-11-19.md").write_text("\n".join(M), encoding="utf-8")
print(len(grows), "GPU rows,", len(crows), "CPU rows, SU", round(su_tot, 2))
