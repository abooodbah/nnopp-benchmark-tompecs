"""Feasibility check: can BenchGuard's stored GPU power samples support NNoPP
power metrics (mean power per GPU, joules per step/sample/token, PIR_P, PPSE_P)?

Read-only. Reads the BenchGuard archive and writes two CSV files plus a JSON
summary next to this script (or to --out). Nothing under the archive is modified.

Sources (all relative to the BenchGuard root):
  A. Lonestar6 A100 P10 (BenchGuard collector, nvidia-smi power.draw -lms 250,
     all 3 GPUs of the global-rank-0 node, window = the 30 measured steps):
     review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p10-ls6-control/
       post-terminal/<cell>/<attempt>/finalized-bundle/attempt/runs/<run>/capsule.json
     Accepted runs are selected by capsule_hash from
     lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json
  B. Stampede3 H100 P9 collector-on overhead runs (same collector design, node 0, 4 GPUs):
     review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p9-e0c5/retrievals/
       production-g11/aXX/remote/payload/results/overhead/<cfg>/<rep>/raw_metrics.json
  C. Stampede3 H100 P6 instrumentation-on trials (1 node, 4 GPUs):
     evaluation/p6_archive/live/h100_instrumentation_on/tXX/raw_metrics.json
  D. Legacy Stampede3 H100 ladders (old h100_anchor_bench.py, nvidia-smi -l 1, all
     4 GPUs of rank-0 node, window = whole run after dist init, no timestamps):
     review_bundle_2026-09-21/snapshot/Benchmarking updated/rebuild/h100/results/<ladder>/<cfg>/<rep>/
  E. Rented H100 SXM task208 wave (timestamped per-GPU device_metrics.csv, ~2 Hz,
     node 0 only, window = whole run incl. init):
     review_bundle_2026-09-21/snapshot/Benchmarking updated/coordination/outputs/.../task208_*/runs/<cfg>/repeats/<rep>/

Assumption used for multi-node cluster power: only the rank-0 node is sampled, so
cluster GPU power = node-0 GPU power x node_count (homogeneous nodes). GPU board
power only: no CPU, DRAM, NIC, switch or facility power.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict

SEP = chr(92)
DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "raw", "benchguard")


def lp(root: str, rel: str) -> str:
    """Windows extended-length path so >260-char archive paths open."""
    p = os.path.normpath(os.path.abspath(os.path.join(root, rel.replace("/", SEP))))
    if os.name == "nt" and not p.startswith(SEP * 2):
        p = SEP * 2 + "?" + SEP + p
    return p


def per_gpu_means(values: list[float], gpus: int) -> list[float]:
    """nvidia-smi --query-gpu emits one line per GPU per poll, in index order."""
    cols = [values[i::gpus] for i in range(gpus)]
    return [statistics.fmean(c) for c in cols if c]


def row(**kw):
    return kw


# ---------------------------------------------------------------- A: Lonestar6
def lonestar6(root: str) -> list[dict]:
    inputs = json.load(open(lp(root, "lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json")))
    accepted = {b["capsule_hash"]: b for b in inputs["source_bindings"]}
    pt = lp(root, "review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p10-ls6-control/post-terminal")
    out, seen = [], set()
    for cell in sorted(os.listdir(pt)):
        for att in sorted(os.listdir(os.path.join(pt, cell))):
            runs = os.path.join(pt, cell, att, "finalized-bundle", "attempt", "runs")
            if not os.path.isdir(runs):
                continue
            for run in sorted(os.listdir(runs)):
                cp = os.path.join(runs, run, "capsule.json")
                if not os.path.exists(cp):
                    continue
                c = json.load(open(cp, encoding="utf-8"))
                h = c["integrity"]["capsule_hash"]
                if h not in accepted or h in seen:
                    continue
                seen.add(h)
                o = c["observation"]
                pw = o.get("power_watts") or []
                wl = c["workload"]
                topo = c["topology"]
                steps = o["step_time_ms"]
                rec = row(
                    source="A_ls6_p10", platform="Lonestar6 A100-PCIE-40GB", run_id=run,
                    job_id=accepted[h]["job_id"], nodes=topo["node_count"], world_size=topo["world_size"],
                    gpus_per_node=3, sampled_gpus=3 if pw else 0, collector="on" if pw else "off",
                    transport=(c.get("transport") or {}).get("observed_transport"),
                    n_power_values=len(pw), n_polls=len(pw) // 3 if pw else 0,
                    poll_interval_s=0.25, window="30 measured steps (after warmup)",
                    measured_steps=len(steps), median_step_s=statistics.median(steps) / 1000,
                    sum_step_s=sum(steps) / 1000, tokens_per_step=wl["tokens_per_step"],
                    global_batch=wl["global_batch_size"], seq_len=wl["sequence_length"],
                    peak_mem_bytes_rank0=(o.get("memory_bytes") or [None])[0],
                )
                if pw:
                    g = per_gpu_means(pw, 3)
                    rec.update(per_gpu_mean_w="/".join(f"{x:.1f}" for x in g), mean_w_per_gpu=statistics.fmean(pw),
                               node0_w=sum(g))
                out.append(rec)
    return out


# ---------------------------------------------------------------- B/C: Stampede3 BenchGuard collector
def raw_metric_runs(root: str, rel_dirs: list[tuple[str, str]], source: str, nodes: int, world: int) -> list[dict]:
    out = []
    for rel, run_id in rel_dirs:
        p = lp(root, rel + "/raw_metrics.json")
        m = json.load(open(p))
        pw = m.get("power_watts") or []
        steps = m["step_time_ms"]
        tok = m.get("tokens") or [None]
        rec = row(
            source=source, platform="Stampede3 H100 (4/node)", run_id=run_id, nodes=nodes, world_size=world,
            gpus_per_node=4, sampled_gpus=4 if pw else 0, collector=m["instrumentation"]["power_sampler"],
            n_power_values=len(pw), n_polls=len(pw) // 4 if pw else 0, poll_interval_s=0.25,
            window="measured steps", measured_steps=len(steps), median_step_s=statistics.median(steps) / 1000,
            sum_step_s=sum(steps) / 1000, tokens_per_step=tok[0], seq_len=1024,
            global_batch=(tok[0] // 1024) if tok[0] else None,
            measured_window_s=(m["measurement_stop_monotonic_ns"] - m["measurement_start_monotonic_ns"]) / 1e9,
            collector_window_s=((m["power"]["collector_stop_monotonic_ns"] - m["power"]["collector_start_monotonic_ns"]) / 1e9) if pw else None,
            peak_mem_bytes_rank0=(m.get("memory_bytes") or [None])[0],
        )
        if pw:
            g = per_gpu_means(pw, 4)
            rec.update(per_gpu_mean_w="/".join(f"{x:.1f}" for x in g), mean_w_per_gpu=statistics.fmean(pw), node0_w=sum(g))
        out.append(rec)
    return out


def p9(root: str) -> list[dict]:
    base = "review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p9-e0c5/retrievals/production-g11"
    dirs = []
    for a in sorted(os.listdir(lp(root, base))):
        ov = f"{base}/{a}/remote/payload/results/overhead"
        if not os.path.isdir(lp(root, ov)):
            continue
        for cfg in sorted(os.listdir(lp(root, ov))):
            for rep in sorted(os.listdir(lp(root, f"{ov}/{cfg}"))):
                if os.path.exists(lp(root, f"{ov}/{cfg}/{rep}/raw_metrics.json")):
                    dirs.append((f"{ov}/{cfg}/{rep}", cfg))
    return raw_metric_runs(root, dirs, "B_stampede3_p9_overhead", nodes=2, world=8)


def p6(root: str) -> list[dict]:
    base = "evaluation/p6_archive/live/h100_instrumentation_on"
    dirs = [(f"{base}/{t}", f"h100_instrumentation_on/{t}") for t in sorted(os.listdir(lp(root, base)))]
    return raw_metric_runs(root, dirs, "C_stampede3_p6_instr_on", nodes=1, world=4)


# ---------------------------------------------------------------- D: legacy Stampede3 ladders
def legacy(root: str) -> list[dict]:
    base = "review_bundle_2026-09-21/snapshot/Benchmarking updated/rebuild/h100/results"
    out = []
    for lad in sorted(os.listdir(lp(root, base))):
        ld = f"{base}/{lad}"
        if not os.path.isdir(lp(root, ld)) or not lad.startswith("ladder"):
            continue
        for cfg in sorted(os.listdir(lp(root, ld))):
            cd = f"{ld}/{cfg}"
            if not os.path.isdir(lp(root, cd)):
                continue
            for rep in sorted(os.listdir(lp(root, cd))):
                rd = f"{cd}/{rep}"
                sp, pp = lp(root, rd + "/summary_metrics.json"), lp(root, rd + "/power_samples.csv")
                if not (os.path.exists(sp) and os.path.exists(pp)):
                    continue
                s = json.load(open(sp))
                vals = []
                for line in open(pp):
                    for cell in line.split(","):
                        try:
                            vals.append(float(cell))
                        except ValueError:
                            pass
                steps = s.get("step_time_ms") or []
                if not steps or not vals:
                    continue
                world, nodes = s["world_size"], s["node_count"]
                active = min(world, 4)
                g = per_gpu_means(vals, 4)
                mf = lp(root, rd + "/run_manifest.json")
                gb = None
                if os.path.exists(mf):
                    gb = json.load(open(mf)).get("workload", {}).get("global_batch_size")
                out.append(row(
                    source="D_stampede3_legacy", platform="Stampede3 H100 (4/node)", run_id=f"{lad}/{cfg}/{rep}",
                    nodes=nodes, world_size=world, gpus_per_node=4, sampled_gpus=4, collector="legacy",
                    n_power_values=len(vals), n_polls=len(vals) // 4, poll_interval_s=1.0,
                    window="whole run after dist init (build+warmup+measure)", measured_steps=len(steps),
                    median_step_s=statistics.median(steps) / 1000, sum_step_s=sum(steps) / 1000,
                    tokens_per_step=s.get("tokens_per_step"), global_batch=gb, seq_len=1024,
                    peak_mem_bytes_rank0=s.get("max_memory_bytes"),
                    per_gpu_mean_w="/".join(f"{x:.1f}" for x in g), mean_w_per_gpu=statistics.fmean(vals),
                    node0_w=sum(g[:active]) if nodes == 1 else sum(g),
                    note="node0_w = active GPUs only (first world_size GPUs) on 1-node runs",
                ))
    return out


# ---------------------------------------------------------------- E: rented H100
def rented(root: str) -> list[dict]:
    base = ("review_bundle_2026-09-21/snapshot/Benchmarking updated/coordination/outputs/agent3_engine/"
            "telemetry/task208_tpds_observed_wave_v1/runs")
    out = []
    for cfg in sorted(os.listdir(lp(root, base))):
        if "pre_hybrid" in cfg:
            continue
        rp = f"{base}/{cfg}/repeats"
        if not os.path.isdir(lp(root, rp)):
            continue
        for rep in sorted(os.listdir(lp(root, rp))):
            d = f"{rp}/{rep}"
            dm = lp(root, d + "/device_metrics.csv")
            if not os.path.exists(dm):
                continue
            rows = list(csv.DictReader(open(dm)))
            man = json.load(open(lp(root, d + "/run_manifest.json")))
            steps = [float(r["step_time_ms"]) for r in csv.DictReader(open(lp(root, d + "/step_metrics.csv")))]
            thr = [float(r["throughput_tokens_per_s"]) for r in csv.DictReader(open(lp(root, d + "/step_metrics.csv")))]
            gpus = sorted({r["gpu_index"] for r in rows})
            pw = [float(r["power_watts"]) for r in rows]
            by_t = defaultdict(list)
            for r in rows:
                by_t[r["sample_time_utc"]].append(float(r["power_watts"]))
            busy = [float(r["power_watts"]) for r in rows if float(r["utilization_pct"]) > 0]
            tok = statistics.median(t * s / 1000 for t, s in zip(thr, steps))
            g = defaultdict(list)
            for r in rows:
                g[r["gpu_index"]].append(float(r["power_watts"]))
            gm = [statistics.fmean(g[k]) for k in gpus]
            out.append(row(
                source="E_rented_h100", platform="Rented H100 SXM (8/node)", run_id=f"{cfg}/{rep}",
                nodes=man["node_count"], world_size=man["device_count"], gpus_per_node=8, sampled_gpus=len(gpus),
                collector="task207 device sampler", n_power_values=len(pw), n_polls=len(pw) // max(1, len(gpus)),
                poll_interval_s=None, window="whole run incl. init (timestamps per sample)",
                measured_steps=len(steps), median_step_s=statistics.median(steps) / 1000, sum_step_s=sum(steps) / 1000,
                tokens_per_step=round(tok), global_batch=round(tok / 1024), seq_len=1024,
                per_gpu_mean_w="/".join(f"{x:.1f}" for x in gm), mean_w_per_gpu=statistics.fmean(pw),
                node0_w=sum(gm), busy_mean_w_per_gpu=statistics.fmean(busy) if busy else None,
                first_ts=rows[0]["gpu_timestamp"], last_ts=rows[-1]["gpu_timestamp"],
                note="sampled GPUs = node 0 only; measured steps are ~2-5% of the sampled window",
            ))
    return out


# ---------------------------------------------------------------- derived metrics
def derive(r: dict) -> dict:
    if r.get("node0_w") is None:
        return r
    if r["source"] == "E_rented_h100" and r["sampled_gpus"] != r["world_size"] // r["nodes"]:
        # node 0 sampled 8 GPUs but only world/nodes were active and the active set is not recorded
        r["note"] = (r.get("note") or "") + "; excluded from PIR: sampled GPUs != active GPUs per node"
        return r
    cluster_w = r["node0_w"] * r["nodes"]
    r["cluster_w_est"] = cluster_w
    r["j_per_step_est"] = cluster_w * r["median_step_s"]
    if r.get("global_batch"):
        r["j_per_sample_est"] = r["j_per_step_est"] / r["global_batch"]
    if r.get("tokens_per_step"):
        r["mj_per_token_est"] = 1000 * r["j_per_step_est"] / r["tokens_per_step"]
    r["tokens_per_s"] = (r["tokens_per_step"] / r["median_step_s"]) if r.get("tokens_per_step") else None
    return r


def ppse_table(rows: list[dict], key, label: str) -> list[dict]:
    """Weak-scaling PIR/PPSE per ladder: S_P = thr_P/thr_1 (scaled speedup), PIR_P = W_P/W_1."""
    groups = defaultdict(list)
    for r in rows:
        if r.get("cluster_w_est") and r.get("tokens_per_s"):
            groups[key(r)].append(r)
    base = groups.get(min(groups)) if groups else None
    out = []
    if not base:
        return out
    w1 = statistics.fmean(x["cluster_w_est"] for x in base)
    t1 = statistics.fmean(x["tokens_per_s"] for x in base)
    for k in sorted(groups):
        g = groups[k]
        w = statistics.fmean(x["cluster_w_est"] for x in g)
        t = statistics.fmean(x["tokens_per_s"] for x in g)
        s, pir = t / t1, w / w1
        out.append(dict(ladder=label, scale=k, n_runs=len(g), mean_cluster_w=w, mean_tokens_per_s=t,
                        S_P_scaled=s, PIR_P=pir, PPSE_P=s / pir,
                        mean_w_per_sampled_gpu=statistics.fmean(x["mean_w_per_gpu"] for x in g),
                        mean_j_per_step=statistics.fmean(x["j_per_step_est"] for x in g),
                        mean_mj_per_token=statistics.fmean(x["mj_per_token_est"] for x in g)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    rows = []
    for fn in (lonestar6, p9, p6, legacy, rented):
        try:
            rows += fn(a.root)
        except Exception as exc:  # report and continue: feasibility, not production
            print(f"[warn] {fn.__name__}: {exc!r}")
    rows = [derive(r) for r in rows]
    cols = sorted({k for r in rows for k in r})
    first = ["source", "platform", "run_id", "nodes", "world_size", "collector", "n_power_values", "n_polls",
             "mean_w_per_gpu", "per_gpu_mean_w", "node0_w", "cluster_w_est", "median_step_s", "tokens_per_step",
             "global_batch", "j_per_step_est", "j_per_sample_est", "mj_per_token_est"]
    cols = first + [c for c in cols if c not in first]
    with open(os.path.join(a.out, "benchguard_power_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    ls6_scale = [r for r in rows if r["source"] == "A_ls6_p10" and "_scale" in r["run_id"]]
    tables = ppse_table(ls6_scale, lambda r: r["nodes"], "LS6 A100 DDP W-small weak, nodes 1/2/4/8 (5 blocks)")
    l6 = [r for r in rows if r["source"] == "D_stampede3_legacy" and "ladder6r8/h100p_ws_ddp" in r["run_id"]]
    tables += ppse_table(l6, lambda r: r["world_size"], "Stampede3 H100 legacy ladder6r8 DDP W-small weak, GPUs 1/2/4/8 (10 reps)")
    wm = [r for r in rows if r["source"] == "D_stampede3_legacy" and (
        "ladder1/h100s3_wm_ddp_1node" in r["run_id"] or "ladder5gdr/h100gdroff_wm_ddp_2node" in r["run_id"])]
    tables += ppse_table(wm, lambda r: r["world_size"],
                         "Stampede3 H100 legacy W-medium DDP, GPUs 1/2/4 (ladder1, 5 reps) + 8 (ladder5gdr GDR-off, 3 reps)")
    for par in ("ddp", "tp"):
        rr = [r for r in rows if r["source"] == "E_rented_h100" and r["run_id"].startswith(par + "_")]
        tables += ppse_table(rr, lambda r: r["world_size"], f"Rented H100 {par.upper()} weak, GPUs 1/2/4/8/16 (3 reps; whole-run window)")
    # single-scale comparisons that need no PIR: LS6 transport pairs, LS6 and P9 collector-on runs
    extra = []
    for lab, sel in (
        ("LS6 4-node RDMA (transport R)", lambda r: r["source"] == "A_ls6_p10" and r["run_id"].endswith("_R")),
        ("LS6 4-node socket (transport S)", lambda r: r["source"] == "A_ls6_p10" and r["run_id"].endswith("_S")),
        ("LS6 4-node overhead collector-on (B)", lambda r: r["source"] == "A_ls6_p10" and "_overhead_" in r["run_id"] and r["run_id"].endswith("_B")),
        ("Stampede3 P9 2-node collector-on", lambda r: r["source"] == "B_stampede3_p9_overhead" and r.get("n_power_values")),
        ("Stampede3 P6 1-node instrumentation-on", lambda r: r["source"] == "C_stampede3_p6_instr_on"),
    ):
        g = [r for r in rows if sel(r) and r.get("j_per_step_est")]
        if g:
            extra.append(dict(group=lab, n_runs=len(g),
                              mean_polls_per_gpu=statistics.fmean(x["n_polls"] for x in g),
                              mean_w_per_gpu=statistics.fmean(x["mean_w_per_gpu"] for x in g),
                              mean_cluster_w=statistics.fmean(x["cluster_w_est"] for x in g),
                              median_step_s=statistics.fmean(x["median_step_s"] for x in g),
                              mean_j_per_step=statistics.fmean(x["j_per_step_est"] for x in g),
                              mean_j_per_sample=statistics.fmean(x["j_per_sample_est"] for x in g),
                              mean_mj_per_token=statistics.fmean(x["mj_per_token_est"] for x in g)))
    for e in extra:
        print(f"{e['group']:40s} n={e['n_runs']:>2} polls/gpu={e['mean_polls_per_gpu']:5.1f} W/gpu={e['mean_w_per_gpu']:6.1f} "
              f"cluster W={e['mean_cluster_w']:7.1f} step={e['median_step_s']*1000:7.2f} ms J/step={e['mean_j_per_step']:7.2f} "
              f"J/sample={e['mean_j_per_sample']:.4f} mJ/tok={e['mean_mj_per_token']:.4f}")
    with open(os.path.join(a.out, "benchguard_power_single_scale_groups.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(extra[0].keys()))
        w.writeheader()
        w.writerows(extra)
    with open(os.path.join(a.out, "benchguard_ppse_feasibility.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tables[0].keys()))
        w.writeheader()
        w.writerows(tables)

    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    summary = {s: dict(runs=len(v), with_power=sum(1 for x in v if x.get("n_power_values")),
                       scales=sorted({(x["nodes"], x["world_size"]) for x in v}))
               for s, v in by_src.items()}
    json.dump(dict(summary=summary, ppse=tables), open(os.path.join(a.out, "benchguard_power_feasibility.json"), "w"),
              indent=1, default=str)
    for s, v in summary.items():
        print(s, v)
    print()
    for t in tables:
        print(f"{t['ladder'][:40]:40s} P={t['scale']:>2} n={t['n_runs']:>2} W={t['mean_cluster_w']:8.1f} "
              f"W/gpu={t['mean_w_per_sampled_gpu']:6.1f} tok/s={t['mean_tokens_per_s']:11.0f} S={t['S_P_scaled']:6.3f} "
              f"PIR={t['PIR_P']:6.3f} PPSE={t['PPSE_P']:6.3f} J/step={t['mean_j_per_step']:7.2f} mJ/tok={t['mean_mj_per_token']:.4f}")


if __name__ == "__main__":
    main()
