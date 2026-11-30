"""Metrics from the October 2026 extension runs (FSDP2, Megatron Core, JAX, tensor and microbatched pipeline
parallelism on Stampede3 H100; FSDP2, Megatron Core and JAX on Lonestar6 A100), read-only.

Raw records: runs_2026-10/results/<cluster>/<config>/<repeat>/summary_metrics.json.
Every node of every run was metered; power is the sum over nodes, never extrapolated.

Rows written to gpu_ext2610.csv:
  throughput        per lane and scale: mean global tokens/s (tokens per step / mean step time), runs
  weak_efficiency   mean X(P) / ((P/B) mean X(B)), B = lane's smallest scale, bootstrap 95% interval (FSDP2,
                    Megatron Core, JAX, TP: weak scaling, work per GPU fixed)
  strong_efficiency same estimator for the pipeline (global batch fixed), baseline 2 stages
  energy            per lane and scale: steps-window and whole-run cluster power, energy per token in each window,
                    PPSE_ss and PPSE_sess relative to the lane's smallest scale
  cpu_threading     Lonestar6 CPU: whole-process CPU seconds per session (sum over 4 batches), serial and threading
"""
from __future__ import annotations

import json
from datetime import datetime
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ANALYSIS, Sources, boot_ratio_of_means, write_csv, write_fragment  # noqa: E402

ROOT = os.path.join(os.path.dirname(ANALYSIS), "runs_2026-10")
src = Sources()

LANES = {  # lane: (cluster, method, scaling, [(scale, config), ...])
    "Stampede3 H100 FSDP2": ("stampede3", "FSDP2", "weak",
                             [(1, "ext_fsdp2_1node_scale_1"), (2, "ext_fsdp2_1node_scale_2"),
                              (4, "ext_fsdp2_1node_scale_4"), (8, "ext_fsdp2_2node_scale_8")]),
    "Stampede3 H100 Megatron Core": ("stampede3", "Megatron Core", "weak",
                                     [(1, "ext_megatron_1node_scale_1"), (2, "ext_megatron_1node_scale_2"),
                                      (4, "ext_megatron_1node_scale_4"), (8, "ext_megatron_2node_scale_8")]),
    # Megatron Core with the optimizer hand-off fixed (job 3638946), the same one-node protocol
    "Stampede3 H100 Megatron Core (fixed)": ("stampede3", "Megatron Core", "weak",
                                             [(1, "ext_megatron_fix_1node_scale_1"),
                                              (2, "ext_megatron_fix_1node_scale_2"),
                                              (4, "ext_megatron_fix_1node_scale_4")]),
    "Stampede3 H100 JAX": ("stampede3", "JAX", "weak",
                           [(1, "ext_jax_1node_scale_1"), (2, "ext_jax_1node_scale_2"),
                            (4, "ext_jax_1node_scale_4"), (8, "ext_jax_2node_scale_8")]),
    "Stampede3 H100 TP (steps-window power)": ("stampede3", "TP", "weak",
                                               [(1, "ext_tp_1node_scale_1"), (2, "ext_tp_1node_scale_2"),
                                                (4, "ext_tp_1node_scale_4")]),
    "Stampede3 H100 PP (microbatched, metered)": ("stampede3", "PP", "strong",
                                                  [(2, "ext_pp_1node_stages2"), (4, "ext_pp_1node_stages4"),
                                                   (8, "ext_pp_2node_stages8")]),
    "Stampede3 H100 DDP (whole-run timing)": ("stampede3", "DDP", "weak",
                                              [(1, "ext_ddp_1node_scale_1"), (4, "ext_ddp_1node_scale_4")]),
    "Lonestar6 A100 PP (microbatched, metered)": ("lonestar6", "PP", "strong",
                                                  [(2, "ext_pp_ls6_stages2"), (4, "ext_pp_ls6_stages4")]),
    "Lonestar6 A100 FSDP2": ("lonestar6", "FSDP2", "weak", [(3, "ext_fsdp2_ls6_1node"), (12, "ext_fsdp2_ls6_4node")]),
    "Lonestar6 A100 Megatron Core": ("lonestar6", "Megatron Core", "weak",
                                     [(3, "ext_megatron_ls6_1node"), (12, "ext_megatron_ls6_4node")]),
    "Lonestar6 A100 JAX": ("lonestar6", "JAX", "weak", [(3, "ext_jax_ls6_1node"), (12, "ext_jax_ls6_4node")]),
    # October 2026, Lonestar6 dev queue. W-large: 0.69B parameters, every node metered, 3 warm-up and 30
    # measured steps at every scale (a step exchanges 2.8 GB of gradients); Megatron Core at 2 sequences per GPU
    "Lonestar6 A100 W-large DDP": ("lonestar6", "DDP", "weak", [(1, "ext_large30_ddp_ls6_1"), (3, "ext_large30_ddp_ls6_3"),
                                                                (6, "ext_large30_ddp_ls6_6")]),
    "Lonestar6 A100 W-large FSDP2": ("lonestar6", "FSDP2", "weak", [(1, "ext_large30_fsdp2_ls6_1"),
                                     (3, "ext_large30_fsdp2_ls6_3"), (6, "ext_large30_fsdp2_ls6_6")]),
    "Lonestar6 A100 W-large Megatron Core": ("lonestar6", "Megatron Core", "weak", [(1, "ext_large30_megatron_ls6_1"),
                                             (3, "ext_large30_megatron_ls6_3"), (6, "ext_large30_megatron_ls6_6")]),
    "Lonestar6 A100 W-large TP": ("lonestar6", "TP", "weak", [(1, "ext_large30_tp_ls6_1"), (3, "ext_large30_tp_ls6_3")]),
    "Lonestar6 A100 W-xl FSDP2": ("lonestar6", "FSDP2", "weak", [(3, "ext_xl_fsdp2_ls6_3")]),
    # W-small Megatron Core with the optimizer hand-off fixed, and the as-recorded harness for the bias
    "Lonestar6 A100 Megatron Core (fixed)": ("lonestar6", "Megatron Core", "weak", [(1, "ext_megatron_ls6_fix_1"),
                                             (3, "ext_megatron_ls6_fix_3"), (6, "ext_megatron_ls6_fix_6")]),
    "Lonestar6 A100 Megatron Core (as recorded)": ("lonestar6", "Megatron Core", "weak",
                                                   [(1, "ext_megatron_ls6_asrec_1"), (3, "ext_megatron_ls6_asrec_3")]),
    # retention at a second job length: 1,000 measured steps instead of 200
    "Lonestar6 A100 DDP (1000 steps)": ("lonestar6", "DDP", "weak", [(1, "ext_ddp_ls6_long_1"), (3, "ext_ddp_ls6_long_3")]),
    "Lonestar6 A100 FSDP2 (1000 steps)": ("lonestar6", "FSDP2", "weak",
                                          [(1, "ext_fsdp2_ls6_long_1"), (3, "ext_fsdp2_ls6_long_3")]),
    # W-small DDP at 6 GPUs over two nodes: default NCCL and the socket path forced
    "Lonestar6 A100 DDP 6 GPUs (default)": ("lonestar6", "DDP", "weak", [(6, "ext_ddp_ls6_6")]),
    "Lonestar6 A100 DDP 6 GPUs (socket)": ("lonestar6", "DDP", "weak", [(6, "ext_ddp_ls6_6_socket")]),
    # the same multi-GPU runs with one site change, NCCL_P2P_LEVEL=SYS (direct CUDA peer copies between the node's GPUs,
    # which sit on two sockets; probe job 3533459), against the same default-setting one-GPU runs
    "Lonestar6 A100 W-large DDP (P2P)": ("lonestar6", "DDP", "weak", [(1, "ext_large30_ddp_ls6_1"),
                                         (3, "ext_large30p_ddp_ls6_3"), (6, "ext_large30p_ddp_ls6_6")]),
    "Lonestar6 A100 W-large FSDP2 (P2P)": ("lonestar6", "FSDP2", "weak", [(1, "ext_large30_fsdp2_ls6_1"),
                                           (3, "ext_large30p_fsdp2_ls6_3"), (6, "ext_large30p_fsdp2_ls6_6")]),
    "Lonestar6 A100 W-large Megatron Core (P2P)": ("lonestar6", "Megatron Core", "weak",
                                                   [(1, "ext_large30_megatron_ls6_1"), (3, "ext_large30p_megatron_ls6_3"),
                                                    (6, "ext_large30p_megatron_ls6_6")]),
    "Lonestar6 A100 W-large TP (P2P)": ("lonestar6", "TP", "weak", [(1, "ext_large30_tp_ls6_1"),
                                        (3, "ext_large30p_tp_ls6_3")]),
    "Lonestar6 A100 Megatron Core (fixed, P2P)": ("lonestar6", "Megatron Core", "weak",
                                                  [(1, "ext_megatron_ls6_fix_1"), (3, "ext_megatron_ls6_fixp_3"),
                                                   (6, "ext_megatron_ls6_fixp_6")]),
    "Lonestar6 A100 DDP (1000 steps, P2P)": ("lonestar6", "DDP", "weak", [(1, "ext_ddp_ls6_long_1"),
                                             (3, "ext_ddp_ls6_longp_3")]),
    "Lonestar6 A100 FSDP2 (1000 steps, P2P)": ("lonestar6", "FSDP2", "weak", [(1, "ext_fsdp2_ls6_long_1"),
                                               (3, "ext_fsdp2_ls6_longp_3")]),
    "Lonestar6 A100 DDP 6 GPUs (P2P)": ("lonestar6", "DDP", "weak", [(6, "ext_ddp_ls6_6p")]),
}


def runs(cluster, config):
    d = os.path.join(ROOT, cluster, config)
    out = []
    if not os.path.isdir(d):
        return out
    for rep in sorted(os.listdir(d)):
        p = os.path.join(d, rep, "summary_metrics.json")
        if os.path.exists(p):
            out.append(src.json(p))
    return out


def main():
    rows, frag = [], {"lanes": {}}
    for lane, (cluster, method, scaling, rungs) in LANES.items():
        data = {P: runs(cluster, cfg) for P, cfg in rungs}
        data = {P: r for P, r in data.items() if r}
        if not data:
            continue
        base = min(data)
        X = {P: [r["throughput_tokens_per_s_mean"] for r in rs] for P, rs in data.items()}
        for P, rs in sorted(data.items()):
            rows.append(dict(row_type="throughput", lane=lane, cluster=cluster, method=method, scale=P,
                             nodes=rs[0].get("node_count"), n_runs=len(rs), value=statistics.fmean(X[P]),
                             unit="tokens/s (global)", tokens_per_step=rs[0]["tokens_per_step"],
                             measured_steps=len(rs[0]["step_time_ms"]),
                             max_memory_gib=max(r.get("max_memory_bytes", 0) for r in rs) / 2 ** 30,
                             ci_low_thr=min(X[P]), ci_high_thr=max(X[P])))
            if P != base:
                k = P / base
                e = statistics.fmean(X[P]) / (k * statistics.fmean(X[base]))
                lo, hi = boot_ratio_of_means(X[P], X[base], k)
                mb = statistics.fmean(X[base])
                rows.append(dict(row_type=f"{scaling}_efficiency", lane=lane, cluster=cluster, method=method,
                                 scale_factor=k, from_scale=base, to_scale=P, value=e, ci_low=lo, ci_high=hi,
                                 run_min=min(X[P]) / (k * mb), run_max=max(X[P]) / (k * mb),
                                 n_runs=f"{len(X[base])}+{len(X[P])}"))
            # energy: only runs whose every node was metered
            met = [r for r in rs if r.get("power_all_nodes_metered")]
            if met:
                wss = statistics.fmean(r["cluster_steps_w"] for r in met)
                wrun = statistics.fmean(r["cluster_run_w"] for r in met)
                xm = statistics.fmean(r["throughput_tokens_per_s_mean"] for r in met)
                rows.append(dict(row_type="energy", lane=lane, cluster=cluster, method=method, scale=P,
                                 nodes=met[0].get("node_count"), n_runs=len(met), steps_w=wss, run_w=wrun,
                                 tokens_per_s=xm, mj_per_token_steps=1000 * wss / xm,
                                 window_steps="measured steps only (barrier-bracketed)",
                                 window_run="whole sampled run (from process start, includes model build and warmup)",
                                 scope="every GPU used on every node; cluster power = sum over nodes"))
        # whole-run time per run (run_manifest started_at -> finished_at, one-second resolution): Python process start
        # through the end of the measured steps and power summary; excludes the launcher's own start-up
        tses = {}
        for P, cfg in rungs:
            d = os.path.join(ROOT, cluster, cfg)
            if not os.path.isdir(d):
                continue
            for rep in sorted(os.listdir(d)):
                mp = os.path.join(d, rep, "run_manifest.json")
                sp = os.path.join(d, rep, "summary_metrics.json")
                if os.path.exists(mp) and os.path.exists(sp):
                    m = src.json(mp)
                    t0 = datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
                    t1 = datetime.fromisoformat(m["finished_at"].replace("Z", "+00:00"))
                    tses.setdefault(P, []).append((t1 - t0).total_seconds())
                elif os.path.exists(sp) and src.json(sp).get("run_window"):  # pipeline harness: host clock, sub-second
                    w = src.json(sp)["run_window"]
                    tses.setdefault(P, []).append(w["finished_at"] - w["started_at"])
        if base in tses:
            for P, ts in sorted(tses.items()):
                k = P / base
                rows.append(dict(row_type="session", lane=lane, cluster=cluster, method=method, scale=P,
                                 n_runs=len(ts), T_sess_s=statistics.fmean(ts),
                                 E_sess=(statistics.fmean(tses[base]) / statistics.fmean(ts)) if scaling == "weak"
                                 else (statistics.fmean(tses[base]) / (k * statistics.fmean(ts))),
                                 scope="run_manifest started_at to finished_at, 1 s resolution"))
        # energy per token in each window: steps-window power over steps throughput; whole-run power times whole-run
        # time, charged to the measured tokens (the same window for power and time, so PPSE_sess = e_base / e_P)
        e_rows = {r["scale"]: r for r in rows if r["row_type"] == "energy" and r["lane"] == lane}
        for P, r in e_rows.items():
            r["mj_per_token_run"] = None
            if P in tses:
                tok = data[P][0]["tokens_per_step"] * len(data[P][0]["step_time_ms"])  # tokens in the measured steps
                r["mj_per_token_run"] = 1000 * r["run_w"] * statistics.fmean(tses[P]) / tok
        if base in e_rows:
            b = e_rows[base]
            for P, r in e_rows.items():
                r["PPSE_ss"] = b["mj_per_token_steps"] / r["mj_per_token_steps"]
                r["PPSE_sess"] = (b["mj_per_token_run"] / r["mj_per_token_run"]
                                  if b["mj_per_token_run"] and r["mj_per_token_run"] else None)
        frag["lanes"][lane] = {str(P): len(v) for P, v in data.items()}

    # check of the first-node extrapolation used for the archived Lonestar6 ladder: in the new 4-node runs every node
    # was metered, so node0 x nodes can be compared with the measured sum
    spread = []
    for lane, (cluster, method, scaling, rungs) in LANES.items():
        if cluster != "lonestar6":
            continue
        for P, cfg in rungs:
            for r in runs(cluster, cfg):
                w = [n["steps_node_w"] for n in r.get("power_nodes", []) if n.get("steps_node_w")]
                if len(w) > 1:
                    m = statistics.fmean(w)
                    spread.append((max(abs(x - m) / m for x in w), w[0] * len(w) / sum(w)))
    if spread:
        rows.append(dict(row_type="node_power_check", n_runs=len(spread),
                         max_node_deviation=max(a for a, _ in spread), mean_node_deviation=statistics.fmean(a for a, _ in spread),
                         extrapolated_over_measured_min=min(b for _, b in spread),
                         extrapolated_over_measured_max=max(b for _, b in spread),
                         extrapolated_over_measured_mean=statistics.fmean(b for _, b in spread)))
    cpu_dir = os.path.join(ROOT, "lonestar6_cpu")
    if os.path.isdir(cpu_dir):
        for f in sorted(os.listdir(cpu_dir)):
            if not f.endswith(".json"):
                continue
            d = src.json(os.path.join(cpu_dir, f))
            if d.get("status") != "ok":
                rows.append(dict(row_type="cpu_threading", file=f, status=d.get("status")))
                continue
            rows.append(dict(row_type="cpu_threading", file=f, status="ok", backend=d["config"]["backend"],
                             workers=d["config"]["workers"], batches=len(d["batches"]),
                             whole_process_cpu_s=sum(b["whole_process_cpu_seconds"] for b in d["batches"]),
                             batch_seconds=sum(b["elapsed_seconds"] for b in d["batches"]),
                             end_to_end_seconds=d["timings"].get("end_to_end_seconds")))
    write_csv(os.path.join(ANALYSIS, "gpu_ext2610.csv"), rows, first=["row_type", "lane", "method", "scale"])
    write_fragment("gpu_ext2610", frag, src)
    for r in rows:
        if r["row_type"] != "throughput":
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                   if k in ("row_type", "lane", "scale", "scale_factor", "value", "ci_low", "ci_high", "PPSE_ss",
                            "PPSE_sess", "backend", "whole_process_cpu_s", "status", "file")})


if __name__ == "__main__":
    main()
