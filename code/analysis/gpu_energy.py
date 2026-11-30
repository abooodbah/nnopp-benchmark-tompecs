"""GPU board power, energy per step / token / sample, PIR_P, S_P and PPSE_P per platform and scale,
read from the raw nvidia-smi power samples in the BenchGuard archive (read-only).

Sources (relative to the BenchGuard root):
  A Lonestar6 A100 P10 ladder   capsule.json observation.power_watts (nvidia-smi -lms 250, all 3 GPUs of the
                                global-rank-0 node, window = the 30 measured steps); accepted runs selected by
                                capsule hash from p10_analysis_inputs.json. Also the 4-node collector-on overhead
                                runs (B) and transport pairs (R = InfiniBand, S = socket).
  B Stampede3 H100 P9 overhead  P9-RET/aNN/remote/payload/results/overhead/<cfg>/<rep>/raw_metrics.json (collector-on
                                runs only; 250 ms polling; window = measured steps; 2 polls per GPU)
  C Stampede3 H100 P6           evaluation/p6_archive/live/h100_instrumentation_on/tNN/raw_metrics.json (1 node)
  D Stampede3 H100 legacy       LEGACY-H100/<ladder>/<cfg>/rNN/power_samples.csv (nvidia-smi -l 1, all 4 GPUs of
                                rank-0 node, window = whole run after process-group init, incl. build and warmup)
  E Rented H100 SXM             RENTED/runs/<cfg>/repeats/<rep>/device_metrics.csv (about 2 Hz, timestamped, node 0
                                only, window = whole run incl. initialization)
  PVC                           no power exists (every summary records power status 'absent'); checked below.

Definitions: mean W per sampled GPU = mean of all readings; node-0 W = sum of per-GPU means (for 1-node legacy runs
below 4 GPUs only the first world_size GPUs, which are the active ones); cluster W = node-0 W x node count
(ASSUMPTION: unmetered nodes draw what node 0 draws). Steps window: J/step = cluster W x median measured step time.
Whole-run window (D, E): J/step = cluster W x run duration / measured steps, so start-up energy is charged to the
measured work (D: run_manifest started_at to finished_at, 1 s resolution; E: first to last power timestamp).
mJ/token = 1000 x J/step / global tokens per step; J/sample = J/step / global batch.
Within one ladder (weak scaling): S_P = work tokens/s(P) / work tokens/s(base), where work tokens/s is measured
tokens over the power window's duration (the steps throughput for a steps window); PIR_P = cluster W(P) / cluster
W(base); PPSE_P = S_P / PIR_P (= energy per token at base / energy per token at P). Before 2026-10-21 the whole-run
ladders used steps throughput with whole-run power, which mixes two windows.
GPU board power only (no CPU, DRAM, NIC, switch, cooling).

Usage: python -I gpu_energy.py
"""
from __future__ import annotations

import csv
import io
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ANALYSIS, LEGACY_H100, LEGACY_PVC, LS6_PT, P9_RET, RENTED, Sources, bg,  # noqa: E402
                     write_csv, write_fragment)

src = Sources()


def per_gpu_means(values, gpus):
    return [statistics.fmean(values[i::gpus]) for i in range(gpus) if values[i::gpus]]


def finish(r):
    """Energy per unit of work over the power window. For a steps window, energy per step is window power times step
    time. For a whole-run window (window_s set), energy is window power times the run's duration, charged to the
    tokens of the measured steps; work_tokens_per_s is then those tokens over the run's duration, so throughput and
    power cover the same window and PPSE = S_P / PIR_P = e_base / e_P holds."""
    r["cluster_w"] = r["node0_w"] * r["nodes"]
    r["tokens_per_s"] = r["tokens_per_step"] / r["median_step_s"]  # steps-window throughput, for reference
    if r.get("window_s"):
        r["j_per_step"] = r["cluster_w"] * r["window_s"] / r["n_steps"]
        r["work_tokens_per_s"] = r["tokens_per_step"] * r["n_steps"] / r["window_s"]
    else:
        r["j_per_step"] = r["cluster_w"] * r["median_step_s"]
        r["work_tokens_per_s"] = r["tokens_per_s"]
    r["mj_per_token"] = 1000 * r["j_per_step"] / r["tokens_per_step"]
    r["j_per_sample"] = r["j_per_step"] / (r["tokens_per_step"] / 1024)
    return r


# ------------------------------------------------------------------ A Lonestar6
def lonestar6():
    inputs = src.json(bg("lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json"))
    accepted = {b["capsule_hash"] for b in inputs["source_bindings"]}
    pt = bg(LS6_PT)
    out, seen = [], set()
    for cell in src.listdir(pt):
        for att in src.listdir(os.path.join(pt, cell)):
            runs = os.path.join(pt, cell, att, "finalized-bundle", "attempt", "runs")
            if not src.isdir(runs):
                continue
            for run in src.listdir(runs):
                cp = os.path.join(runs, run, "capsule.json")
                if not src.exists(cp):
                    continue
                c = src.json(cp)
                h = c["integrity"]["capsule_hash"]
                if h not in accepted or h in seen:
                    continue
                seen.add(h)
                pw = c["observation"].get("power_watts") or []
                if not pw:
                    continue
                if run.endswith("_scale"):
                    group = "ladder"
                elif "_overhead_" in run and run.endswith("_B"):
                    group = "overhead_on"
                elif "_transport_" in run:
                    group = "transport_" + run[-1]
                else:
                    group = "other_" + run
                steps = c["observation"]["step_time_ms"]
                g = per_gpu_means(pw, 3)
                out.append(finish(dict(
                    platform="Lonestar6 A100-PCIE-40GB", lane="P10 W-small DDP", group=group, run=run,
                    nodes=c["topology"]["node_count"], ranks=c["topology"]["world_size"], gpus_per_node=3,
                    sampled_gpus=3, polls_per_gpu=len(pw) / 3, poll_period_s=0.25,
                    window="measured steps only (sampler starts after warmup, stops after the 30 measured steps)",
                    scope="all 3 GPUs of the rank-0 node; cluster = node0 x nodes",
                    mean_w_per_sampled_gpu=statistics.fmean(pw), node0_w=sum(g),
                    median_step_s=statistics.median(steps) / 1000, sum_steps_s=sum(steps) / 1000,
                    tokens_per_step=c["workload"]["tokens_per_step"])))
    return out


# ------------------------------------------------------------------ B/C Stampede3 BenchGuard collector
def raw_metric_run(path, run, group, nodes, world):
    m = src.json(path)
    pw = m.get("power_watts") or []
    if not pw:
        return None
    steps = m["step_time_ms"]
    g = per_gpu_means(pw, 4)
    return finish(dict(
        platform="Stampede3 H100", lane="BenchGuard collector W-small DDP", group=group, run=run, nodes=nodes,
        ranks=world, gpus_per_node=4, sampled_gpus=4, polls_per_gpu=len(pw) / 4, poll_period_s=0.25,
        window="measured steps only (collector window recorded by monotonic timestamps)",
        scope="all 4 GPUs of the rank-0 node; cluster = node0 x nodes",
        measured_window_s=(m["measurement_stop_monotonic_ns"] - m["measurement_start_monotonic_ns"]) / 1e9,
        collector_window_s=(m["power"]["collector_stop_monotonic_ns"] - m["power"]["collector_start_monotonic_ns"]) / 1e9,
        mean_w_per_sampled_gpu=statistics.fmean(pw), node0_w=sum(g),
        median_step_s=statistics.median(steps) / 1000, sum_steps_s=sum(steps) / 1000,
        tokens_per_step=m["tokens"][0]))


def p9():
    base = bg(P9_RET)
    out = []
    for a in src.listdir(base):
        ov = os.path.join(base, a, "remote", "payload", "results", "overhead")
        if not src.isdir(ov):
            continue
        for cfg in src.listdir(ov):
            for rep in src.listdir(os.path.join(ov, cfg)):
                p = os.path.join(ov, cfg, rep, "raw_metrics.json")
                if src.exists(p):
                    r = raw_metric_run(p, f"{a}/{cfg}/{rep}", "p9_collector_on", 2, 8)
                    if r:
                        out.append(r)
    return out


def p6():
    base = bg("evaluation/p6_archive/live/h100_instrumentation_on")
    out = []
    for t in src.listdir(base):
        r = raw_metric_run(os.path.join(base, t, "raw_metrics.json"), t, "p6_instrumentation_on", 1, 4)
        if r:
            out.append(r)
    return out


# ------------------------------------------------------------------ D legacy Stampede3
def iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def legacy(ladder, cfg, group):
    d = bg(f"{LEGACY_H100}/{ladder}/{cfg}")
    out = []
    for rep in src.listdir(d):
        rd = os.path.join(d, rep)
        pp = os.path.join(rd, "power_samples.csv")
        if not src.exists(pp):
            continue
        s = src.json(os.path.join(rd, "summary_metrics.json"))
        m = src.json(os.path.join(rd, "run_manifest.json"))
        vals = []
        for line in src.text(pp).splitlines():
            for cell in line.split(","):
                try:
                    vals.append(float(cell))
                except ValueError:
                    pass
        if not vals:
            continue
        world, nodes = s["world_size"], s["node_count"]
        g = per_gpu_means(vals, 4)
        active = g[:world] if nodes == 1 else g
        steps = s["step_time_ms"]
        dur = (iso(m["finished_at"]) - iso(m["started_at"])).total_seconds()
        out.append(finish(dict(
            platform="Stampede3 H100", lane=f"legacy {ladder}", group=group, run=f"{cfg}/{rep}", nodes=nodes,
            ranks=world, gpus_per_node=4, sampled_gpus=4, polls_per_gpu=len(vals) / 4, poll_period_s=1.0,
            window=(f"whole run after process-group init (model build + {m['workload'].get('warmup_steps')} warmup + "
                    f"{m['workload'].get('measured_steps')} measured steps)"),
            scope="all 4 GPUs of rank-0 node; 1-node runs keep the first world_size GPUs; cluster = node0 x nodes",
            run_duration_s_1s_resolution=dur, measured_fraction_of_run=(sum(steps) / 1000 / dur) if dur else None,
            window_s=dur, n_steps=len(steps), sampled_s_at_1hz=len(vals) / 4,
            mean_w_per_sampled_gpu=statistics.fmean(vals),
            mean_w_per_active_gpu=statistics.fmean(active), node0_w=sum(active),
            median_step_s=statistics.median(steps) / 1000, sum_steps_s=sum(steps) / 1000,
            tokens_per_step=s["tokens_per_step"])))
    return out


# ------------------------------------------------------------------ E rented
def ts(s):
    return datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f")


def rented(prefix="ddp_"):
    base = bg(RENTED + "/runs")
    out = []
    for cfg in src.listdir(base):
        if not cfg.startswith(prefix) or "pre_hybrid" in cfg:
            continue
        rp = os.path.join(base, cfg, "repeats")
        for rep in src.listdir(rp):
            d = os.path.join(rp, rep)
            rows = src.csv(os.path.join(d, "device_metrics.csv"))
            man = src.json(os.path.join(d, "run_manifest.json"))
            st = src.csv(os.path.join(d, "step_metrics.csv"))
            steps = [float(r["step_time_ms"]) for r in st]
            thr = [float(r["throughput_tokens_per_s"]) for r in st]
            tok = round(statistics.median(t * s / 1000 for t, s in zip(thr, steps)))
            gp = defaultdict(list)
            for r in rows:
                gp[r["gpu_index"]].append(float(r["power_watts"]))
            nodes, world = man["node_count"], man["device_count"]
            gm = [statistics.fmean(v) for _, v in sorted(gp.items())]
            win = (ts(rows[-1]["gpu_timestamp"]) - ts(rows[0]["gpu_timestamp"])).total_seconds()
            r = dict(platform="Rented H100 SXM", lane=f"task208 DeepSpeed {prefix.rstrip('_').upper()}", group=f"{prefix}{nodes}node", run=f"{cfg}/{rep}",
                     nodes=nodes, ranks=world, gpus_per_node=8, sampled_gpus=len(gp),
                     polls_per_gpu=len(rows) / max(1, len(gp)), poll_period_s=None,
                     window="whole run incl. initialization (timestamped samples; measured steps not timestamped)",
                     scope="node 0 GPUs only; cluster = node0 x nodes",
                     sampled_window_s=win, measured_fraction_of_run=(sum(steps) / 1000 / win) if win else None,
                     window_s=win, n_steps=len(steps),
                     mean_w_per_sampled_gpu=statistics.fmean(float(x["power_watts"]) for x in rows),
                     node0_w=sum(gm), median_step_s=statistics.median(steps) / 1000, sum_steps_s=sum(steps) / 1000,
                     tokens_per_step=tok)
            if len(gp) != world // nodes:
                r["excluded"] = (f"node 0 sampled {len(gp)} GPUs but only {world // nodes} were active and the active "
                                 "set is not recorded; excluded from energy and PIR")
                out.append(r)
                continue
            out.append(finish(r))
    return out


def pvc_power_status():
    status = defaultdict(int)
    for ladder in ("ladder_native", "ladder1_gloo", "ladder1", "ladder_wm"):
        d = bg(f"{LEGACY_PVC}/{ladder}")
        if not src.isdir(d):
            continue
        for cfg in src.listdir(d):
            cd = os.path.join(d, cfg)
            if not src.isdir(cd):
                continue
            for rep in src.listdir(cd):
                sp = os.path.join(cd, rep, "summary_metrics.json")
                if src.exists(sp):
                    status[(src.json(sp).get("power") or {}).get("status")] += 1
    return dict(status)


def agg(rows, label, key):
    """Ladder aggregation by scale with PIR/S/PPSE relative to the ladder's smallest scale."""
    groups = defaultdict(list)
    for r in rows:
        if "excluded" not in r:
            groups[key(r)].append(r)
    if not groups:
        return []
    base = groups[min(groups)]
    w1 = statistics.fmean(x["cluster_w"] for x in base)
    t1 = statistics.fmean(x["work_tokens_per_s"] for x in base)
    out = []
    for k in sorted(groups):
        g = groups[k]
        w = statistics.fmean(x["cluster_w"] for x in g)
        t = statistics.fmean(x["work_tokens_per_s"] for x in g)
        r0 = g[0]
        out.append(dict(
            row_type="ladder_scale", ladder=label, platform=r0["platform"], ranks=r0["ranks"], nodes=r0["nodes"],
            n_runs=len(g), window=r0["window"], scope=r0["scope"],
            polls_per_gpu_mean=statistics.fmean(x["polls_per_gpu"] for x in g),
            measured_fraction_of_window=(statistics.fmean(x["measured_fraction_of_run"] for x in g)
                                         if g[0].get("measured_fraction_of_run") is not None else None),
            mean_w_per_sampled_gpu=statistics.fmean(x["mean_w_per_sampled_gpu"] for x in g),
            mean_w_per_active_gpu=(statistics.fmean(x["mean_w_per_active_gpu"] for x in g)
                                   if "mean_w_per_active_gpu" in g[0] else statistics.fmean(x["node0_w"] / min(x["ranks"], x["sampled_gpus"]) for x in g)),
            node0_w=statistics.fmean(x["node0_w"] for x in g), cluster_w=w,
            power_extrapolated=r0["nodes"] > 1,
            window_s_mean=(statistics.fmean(x["window_s"] for x in g) if g[0].get("window_s") else None),
            tokens_per_s=statistics.fmean(x["tokens_per_s"] for x in g), work_tokens_per_s=t, j_per_step=statistics.fmean(x["j_per_step"] for x in g),
            mj_per_token=statistics.fmean(x["mj_per_token"] for x in g),
            j_per_sample=statistics.fmean(x["j_per_sample"] for x in g),
            S_P=t / t1, PIR_P=w / w1, PPSE_P=(t / t1) / (w / w1), base_ranks=base[0]["ranks"]))
    return out


def main():
    ls6, s9, s6 = lonestar6(), p9(), p6()
    leg = []
    for cfg in ("h100p_ws_ddp_1node_scale_1", "h100p_ws_ddp_1node_scale_2", "h100p_ws_ddp_1node_scale_4",
                "h100p_ws_ddp_2node_scale_8"):
        leg += legacy("ladder6r8", cfg, "ws_ddp_l6r8")
    for cfg in ("h100s3_wm_ddp_1node_scale_1", "h100s3_wm_ddp_1node_scale_2", "h100s3_wm_ddp_1node_scale_4"):
        leg += legacy("ladder1", cfg, "wm_ddp")
    leg += legacy("ladder5gdr", "h100gdroff_wm_ddp_2node_scale_8", "wm_ddp")
    leg += legacy("ladder5gdr", "h100gdroff_ws_ddp_2node_scale_8", "ws_ddp_l5gdr")
    ren = rented()
    tp1 = []
    for cfg in ("h100s3_ws_tp_1node_scale_1", "h100s3_ws_tp_1node_scale_2", "h100s3_ws_tp_1node_scale_4"):
        tp1 += legacy("ladder1", cfg, "ws_tp_l1")
    ren_tp, ren_pp = rented("tp_"), rented("pp_")
    pvc_status = pvc_power_status()

    rows = []
    rows += agg([r for r in ls6 if r["group"] == "ladder"], "Lonestar6 A100 W-small DDP ladder (nodes 1/2/4/8)",
                lambda r: r["ranks"])
    rows += agg([r for r in leg if r["group"] == "ws_ddp_l6r8"], "Stampede3 H100 legacy ladder6r8 W-small DDP (1/2/4/8)",
                lambda r: r["ranks"])
    rows += agg([r for r in leg if r["group"] == "wm_ddp"],
                "Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8)", lambda r: r["ranks"])
    rows += agg([r for r in ren], "Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes)",
                lambda r: r["ranks"])
    rows += agg(tp1, "Stampede3 H100 legacy ladder1 W-small TP (1/2/4)", lambda r: r["ranks"])
    rows += agg([r for r in ren_tp if r["nodes"] == 1], "Rented H100 SXM DeepSpeed TP W-small (1/2/4/8 one node)",
                lambda r: r["ranks"])
    rows += agg([r for r in ren_pp if r["nodes"] == 1],
                "Rented H100 SXM DeepSpeed PP W-small (2/4/8 stages one node; fixed global batch)", lambda r: r["ranks"])
    single = [
        ("Lonestar6 A100 4-node collector-on (overhead B runs)", [r for r in ls6 if r["group"] == "overhead_on"]),
        ("Lonestar6 A100 4-node InfiniBand (transport R)", [r for r in ls6 if r["group"] == "transport_R"]),
        ("Lonestar6 A100 4-node socket (transport S)", [r for r in ls6 if r["group"] == "transport_S"]),
        ("Stampede3 H100 P9 2-node collector-on", s9),
        ("Stampede3 H100 P6 1-node instrumentation-on", s6),
        ("Stampede3 H100 legacy ladder5gdr 2-node host-staged W-small", [r for r in leg if r["group"] == "ws_ddp_l5gdr"]),
    ]
    for label, g in single:
        new = [dict(x, row_type="single_scale") for x in agg(g, label, lambda r: r["ranks"])]
        for x in new:  # one scale only: no PIR/PPSE
            for k in ("S_P", "PIR_P", "PPSE_P", "base_ranks"):
                x.pop(k, None)
        rows += new

    # cross-platform energy per token
    def pick(ladder_prefix, ranks):
        c = [r for r in rows if r["ladder"].startswith(ladder_prefix) and r["ranks"] == ranks]
        return c[0] if c else None

    cross = []
    a = pick("Stampede3 H100 legacy ladder6r8", 1)
    b = pick("Rented H100 SXM", 1)
    l3 = pick("Lonestar6 A100 W-small", 3)
    cross.append(dict(row_type="cross_platform", comparison="mJ/token at 1 GPU",
                      platform="Stampede3 H100 legacy / Rented H100 SXM", value=a["mj_per_token"] / b["mj_per_token"],
                      unit="ratio of mJ/token", a=a["mj_per_token"], b=b["mj_per_token"],
                      comparable="window type matches (whole run incl. warmup/init) but window composition differs: "
                                 f"measured steps are {a['measured_fraction_of_window']:.1%} of the Stampede3 run "
                                 f"and {b['measured_fraction_of_window']:.1%} of the rented sampled window; workloads "
                                 "differ (DeepSpeed bf16 engine + profiler on rented). Descriptive only."))
    cross.append(dict(row_type="cross_platform", comparison="mJ/token at smallest unit, Lonestar6",
                      platform="Lonestar6 A100 (3 GPUs, 1 node)", value=l3["mj_per_token"], unit="mJ/token",
                      comparable="NOT comparable with the 1-GPU H100 values: measured-steps window, 3-GPU DDP baseline"))
    a8 = pick("Stampede3 H100 legacy ladder6r8", 8)
    b8 = pick("Rented H100 SXM", 8)
    p9r = [r for r in rows if r["ladder"].startswith("Stampede3 H100 P9")][0]
    cross.append(dict(row_type="cross_platform", comparison="mJ/token at 8 GPUs",
                      platform="Stampede3 H100 legacy (2 nodes) / Rented H100 SXM (1 node)",
                      value=a8["mj_per_token"] / b8["mj_per_token"], unit="ratio of mJ/token", a=a8["mj_per_token"],
                      b=b8["mj_per_token"],
                      comparable="NOT matched: Stampede3 is 2 nodes with node-1 power extrapolated from node 0; rented "
                                 "is 1 node fully sampled; both windows are whole-run; rented 2-node 8-GPU runs cannot be "
                                 "used (inactive GPUs sampled on node 0)"))
    cross.append(dict(row_type="cross_platform", comparison="window effect, same platform and scale (Stampede3 H100, 8 GPUs, 2 nodes)",
                      platform="P9 measured-window / legacy whole-run", value=p9r["mj_per_token"] / a8["mj_per_token"],
                      unit="ratio of mJ/token", a=p9r["mj_per_token"], b=a8["mj_per_token"],
                      comparable=f"same hardware class and scale; P9 has {p9r['polls_per_gpu_mean']:.1f} polls per GPU; "
                                 "shows the size of the window effect, not a platform difference"))
    a4 = pick("Stampede3 H100 legacy ladder6r8", 4)
    p6r = [r for r in rows if r["ladder"].startswith("Stampede3 H100 P6")][0]
    cross.append(dict(row_type="cross_platform", comparison="window effect, same platform and scale (Stampede3 H100, 4 GPUs, 1 node)",
                      platform="P6 measured-window / legacy whole-run", value=p6r["mj_per_token"] / a4["mj_per_token"],
                      unit="ratio of mJ/token", a=p6r["mj_per_token"], b=a4["mj_per_token"],
                      comparable=f"same hardware class and scale; P6 has {p6r['polls_per_gpu_mean']:.1f} poll per GPU"))
    pvcrow = dict(row_type="cross_platform", comparison="PVC power", platform="Stampede3 PVC", value=None,
                  unit=None, comparable=f"no power recorded; summary power.status counts {pvc_status}")
    cross.append(pvcrow)
    rows += cross

    write_csv(os.path.join(ANALYSIS, "gpu_energy.csv"), rows,
              first=["row_type", "ladder", "platform", "comparison", "ranks", "nodes", "n_runs", "window", "scope",
                     "polls_per_gpu_mean", "measured_fraction_of_window", "mean_w_per_sampled_gpu",
                     "mean_w_per_active_gpu", "node0_w", "cluster_w", "power_extrapolated", "tokens_per_s",
                     "j_per_step", "mj_per_token", "j_per_sample", "S_P", "PIR_P", "PPSE_P", "value", "unit",
                     "comparable"])
    write_fragment("gpu_energy", dict(rows=rows, pvc_power_status=pvc_status,
                                      run_counts=dict(ls6=len(ls6), p9=len(s9), p6=len(s6), legacy=len(leg),
                                                      rented=len(ren),
                                                      rented_excluded=sum(1 for r in ren if "excluded" in r)),
                                      runs=ls6 + s9 + s6 + leg + ren), src)
    for r in rows:
        if r["row_type"] in ("ladder_scale", "single_scale"):
            print(f"{r['ladder'][:45]:45s} P={r['ranks']:>2} n={r['n_runs']:>2} W/gpu={r['mean_w_per_sampled_gpu']:6.1f} "
                  f"clW={r['cluster_w']:7.1f} J/step={r['j_per_step']:7.2f} mJ/tok={r['mj_per_token']:.4f} "
                  f"PPSE={r.get('PPSE_P', float('nan')):.3f}")
        else:
            print(r["comparison"], r["value"])


if __name__ == "__main__":
    main()
