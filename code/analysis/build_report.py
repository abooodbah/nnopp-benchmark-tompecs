"""Merge the per-script fragments into analysis/metrics.json and render analysis/METRICS.md.

Every number in METRICS.md is formatted from the fragments written by the five metric scripts; the prose around
the numbers is fixed text in this file. metrics.json carries all fragment values plus the union of source files
read (path, sha256, and which script read them) and the sha256 of each script.

Usage: python -I build_report.py   (after gpu_performance, gpu_energy, gpu_support_states, cpu_metrics,
                                     complexity_evidence)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ANALYSIS, FRAGMENTS  # noqa: E402

NAMES = ["gpu_performance", "gpu_support_states", "gpu_energy", "cpu_metrics", "complexity_evidence"]
HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    fr = {}
    for n in NAMES:
        with open(os.path.join(FRAGMENTS, n + ".json"), encoding="utf-8") as fh:
            fr[n] = json.load(fh)
    return fr


def f(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:,}"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{d}f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def metrics_json(fr):
    sources = {}
    for n in NAMES:
        for s in fr[n]["sources"]:
            e = sources.setdefault(s["path"], {"path": s["path"], "sha256": s["sha256"], "read_by": []})
            if e["sha256"] != s["sha256"]:
                e.setdefault("sha256_conflict", []).append({n: s["sha256"]})
            e["read_by"].append(n)
    scripts = {}
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".py"):
            with open(os.path.join(HERE, fn), "rb") as fh:
                scripts[fn] = hashlib.sha256(fh.read()).hexdigest()
    sections = {n: {k: v for k, v in fr[n].items() if k != "sources"} for n in NAMES}
    out = dict(schema="nnopp_extended_metrics_v1", generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               scripts_sha256=scripts, sections=sections, source_file_count=len(sources),
               sources=sorted(sources.values(), key=lambda e: e["path"]))
    with open(os.path.join(ANALYSIS, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    return out


def gpu_perf_md(g):
    L = ["## 1. GPU performance: DDP W-small (TinyTransformerLM)", ""]
    L.append("Throughput unit: global tokens per second (`throughput_tokens_per_s`; global batch x 1024 tokens / step "
             "time). Two per-run estimators: **uniform** = global tokens per step / median measured step time (same on "
             "every platform); **registered** = each study's own estimator (mean of per-step tokens/s for the legacy "
             "Stampede3 H100, PVC and rented harnesses; median-based for Lonestar6). Intervals are 10,000-replicate "
             "percentile bootstraps over runs (seed 20261015) computed here, not the paper's.")
    L.append("")
    L.append("### 1.1 Workload identity per platform")
    L.append("")
    rows = []
    for w in g["workload_identity"]:
        rows.append([w["lane"], f"{w.get('model')} {w.get('layers', '?')}L/{w.get('hidden', '?')}h/{w.get('heads', '?')}hd/"
                                f"vocab {w.get('vocab', '?')}" + (f", {w['params']:,} params" if w.get("params") else ""),
                     w.get("per_rank_batch"), w.get("seq_len"), f"{w.get('warmup', '?')}+{w.get('measured')}",
                     w.get("torch"), w.get("rank_unit"), w.get("flags")])
    L.append(table(["Lane", "Model", "Per-rank batch", "Seq len", "Warmup+measured", "PyTorch", "Rank unit", "Flags"], rows))
    L.append("")
    L.append("The Stampede3 H100 and PVC harnesses are the same file apart from the device API; Lonestar6 uses a "
             "separate implementation of the same block structure; the rented H100 wave uses a DeepSpeed engine. The "
             "rented lane is therefore a **workload-implementation mismatch** (bf16 engine weights instead of autocast, "
             "gradient clipping 1.0, CUDA-event timer, torch profiler active during measured steps), even though the "
             "model dimensions on its launch command line are the same.")
    L.append("")
    L.append("### 1.2 Throughput per scale (uniform estimator)")
    L.append("")
    rows = []
    for p in g["scale_points"]:
        if p["estimator"] != "uniform":
            continue
        rows.append([p["lane"], p["ranks"], p["nodes"], f(p["mean_tokens_per_s"]), f(p["per_rank"]), p["n"]])
    L.append(table(["Lane", "Ranks", "Nodes", "Total tokens/s", "Tokens/s per rank", "Runs"], rows))
    L.append("")
    L.append("### 1.3 Matched comparison")
    L.append("")
    L.append("**Per-rank throughput at the smallest unit** (uniform estimator):")
    L.append("")
    rows = [[m["platform"], m["ranks"], f(m["value"]), m["n_runs"], m["note"]] for m in g["matched"]
            if m["estimator"] == "uniform" and m["comparison"] == "per_rank_throughput_smallest_unit"]
    L.append(table(["Platform", "Ranks", "Tokens/s per rank", "Runs", "Unit"], rows))
    L.append("")
    s3 = [m for m in g["matched"] if m["estimator"] == "uniform" and m["comparison"] == "per_rank_throughput_smallest_unit"]
    by = {m["platform"]: m["value"] for m in s3}
    L.append(f"Stampede3 H100 / rented H100 at 1 card: {f(by['Stampede3 H100'] / by['Rented H100 SXM (1 node)'], 2)}x; "
             f"Stampede3 H100 / Lonestar6 per A100 (3-GPU node / 3): {f(by['Stampede3 H100'] / by['Lonestar6 A100'], 1)}x; "
             f"Stampede3 H100 card / PVC tile: {f(by['Stampede3 H100'] / by['Stampede3 PVC (native XCCL)'], 2)}x. "
             "The Lonestar6 gap is larger than an A100-PCIe versus H100 hardware difference would suggest for this "
             "model; the archive does not explain it, and the LS6 smallest unit is a 3-rank DDP run rather than a single "
             "device, so this ratio is **not a matched per-GPU comparison**.")
    L.append("")
    L.append("**Per-rank throughput at the largest rank count common to Stampede3 H100, rented H100 and PVC (8 ranks)**:")
    L.append("")
    rows = [[m["platform"], m["ranks"], f(m["value"]), m["n_runs"], m["note"]] for m in g["matched"]
            if m["estimator"] == "uniform" and m["comparison"] in ("per_rank_throughput_8_ranks",
                                                                   "per_rank_throughput_LS6_nearest_to_8")]
    L.append(table(["Platform", "Ranks", "Tokens/s per rank", "Runs", "Topology"], rows))
    L.append("")
    L.append("Lonestar6 has no 8-GPU rung (its ladder is 3/6/12/24 GPUs), so no scale is common to all four platforms. "
             "At 8 ranks only the two H100 lanes share a topology (2 nodes x 4 GPUs). PVC 8 ranks are 8 tiles on one node "
             "(4 cards only if FLAT enumeration maps two tiles per card, which these runs do not record).")
    L.append("")
    L.append("**Weak-scaling efficiency at matched scale factors** (ratio of means; mean T(P) / ((P/P0) x mean T(P0))):")
    L.append("")
    rows = []
    for e in g["efficiencies"]:
        if e["estimator"] not in ("uniform", "registered_block_geomean"):
            continue
        rows.append([e["platform"], e["comparison"], f"{e['from_ranks']}->{e['to_ranks']} ranks ({e['from_nodes']}->{e['to_nodes']} nodes)",
                     e["estimator"], f(e["value"]), f"[{f(e['ci_low'])}, {f(e['ci_high'])}]", e["n_runs"]])
    L.append(table(["Lane", "Factor", "Endpoints", "Estimator", "Efficiency", "95% CI", "Runs"], rows))
    L.append("")
    eff = {(e["platform"], e["comparison"], e["estimator"]): e["value"] for e in g["efficiencies"]}
    L.append("Matched x4 (uniform): Stampede3 H100 1->4 = " + f(eff[("Stampede3 H100", "x4", "uniform")])
             + "; rented H100 1->4 (one node) = " + f(eff[("Rented H100 SXM (1 node)", "x4", "uniform")])
             + "; PVC 1->4 tiles = " + f(eff[("Stampede3 PVC (native XCCL)", "x4", "uniform")])
             + "; Lonestar6 3->12 GPUs (1->4 nodes, 3-GPU DDP baseline) = " + f(eff[("Lonestar6 A100", "x4", "uniform")])
             + ". Matched x8: Stampede3 H100 1->8 (crosses to 2 nodes) = " + f(eff[("Stampede3 H100", "x8", "uniform")])
             + "; rented 1->8 on one node = " + f(eff[("Rented H100 SXM (1 node)", "x8", "uniform")])
             + " and on two nodes = " + f(eff[("Rented H100 SXM (2 nodes)", "x8", "uniform")])
             + "; PVC 1->8 tiles = " + f(eff[("Stampede3 PVC (native XCCL)", "x8", "uniform")])
             + "; Lonestar6 3->24 GPUs = " + f(eff[("Lonestar6 A100", "x8", "uniform")]) + ".")
    L.append("")
    L.append("Caveats: the baseline differs by platform (single device without a DDP wrapper on Stampede3 H100 and PVC; a "
             "DeepSpeed engine at world size 1 on the rented H100; a 3-rank DDP node on Lonestar6), so a 'x4' factor does "
             "not cross the same communication boundary everywhere. The rented single-node 8-GPU efficiency is lower than "
             "its own two-node 8-GPU value, which the archive does not explain. The PVC socket-fallback lane is listed for "
             "completeness and is not comparable with native results.")
    L.append("")
    L.append("### 1.4 Reproduction of the certified values")
    L.append("")
    rows = [[c["certificate"], f(c["certified"], 6), f(c["recomputed"], 6), f(c.get("abs_diff"), 9) if c.get("abs_diff") is not None else "-"]
            for c in g["certificate_checks"]]
    L.append(table(["Certificate / analysis", "Certified", "Recomputed here", "|diff|"], rows))
    L.append("")
    xd = [c for c in g["certificate_checks"] if c["certificate"].startswith("p6_cross")][0]
    L.append(f"The cross-deployment certificate ({f(xd['certified'], 4)}) binds the Stampede3 host-staged ladder5gdr runs "
             f"against the rented two-node 8-rank runs; using the ladder6r8 8-rank runs instead gives "
             f"{f(xd['ladder6r8_over_rented2node'], 4)}. The rented TP weak efficiency is withdrawn and is not used; TP and "
             "PP are categorical only.")
    L.append("")
    return L


def support_md(s):
    L = ["## 2. GPU support states", ""]
    L.append("Counts are unique executions (catalog duplicates collapsed by archive and execution path: archive copy, P6 "
             "verification copy, `canonical_` alias, `receipt_` companion record). 'multi-rank' excludes world-size-1 "
             "runs, which exercise no collective. The vocabulary maps native_success -> native, "
             "success_with_required_changes -> native after site configuration change, fallback_success -> fallback "
             "path, unsupported_configuration -> unsupported, failed_* -> failed; a cell with two or more atomic outcomes "
             "is reported as mixed.")
    L.append("")
    rows = []
    for r in s["summary"]:
        st = "; ".join(f"{k} {v}" for k, v in sorted(r["states"].items())) if r["states"] else "-"
        mr = "; ".join(f"{k} {v}" for k, v in sorted((r.get("multi_rank_states") or {}).items())) or "-"
        rows.append([r["framework"], r["platform"], r["aggregate_label"], st, r["total"], mr])
    L.append(table(["Framework", "Platform", "Label", "All executions", "Total", "Multi-rank executions"], rows))
    L.append("")
    L.append("Paper-certified counts (Tables XII and XVI), read from the certificates:")
    L.append("")
    rows = [[c["config_id"], c["platform"], c["framework"], c["outcome_status"], c["count"],
             json.dumps(c.get("atomic_counts"))] for c in s["certificates"]]
    L.append(table(["Certificate", "Platform", "Framework", "Certified state", "Capsules", "Atomic outcomes"], rows))
    L.append("")
    L.append("Configuration changes actually required or recorded:")
    L.append("")
    rows = [[c["platform"], c["framework"], c["change"], c["why"]] for c in s["config_changes"]]
    L.append(table(["Platform", "Framework", "Change", "Why / status"], rows))
    L.append("")
    det = s["detail"]
    l2 = sum(r["count"] for r in det if r.get("campaign") == "ladder2" and r.get("outcome_status") == "native_success"
             and not str(r.get("framework", "")).startswith("collective"))
    l6 = sum(r["count"] for r in det if r.get("config_id") == "h100p_ws_ddp_2node_scale_8")
    pvc_nat = sum(r.get("n_with_ipc_sockets") or 0 for r in det if r.get("platform") == "Stampede3 PVC"
                  and r.get("outcome_status") == "native_success")
    pvc_nat_all = sum(r["count"] for r in det if r.get("platform") == "Stampede3 PVC"
                      and r.get("outcome_status") == "native_success")
    L.append("Caveats:")
    L.append("")
    L.append(f"- {l2} Stampede3 H100 two-node ladder2 executions are labelled native_success, but the archive notes "
             "(AGENTS.md defect 2) say that lane completed over TCP with NCCL_IB_DISABLE=1; the paper changed these "
             "transport labels to unknown. Their 'native' label should not be read as native RDMA.")
    L.append(f"- The {l6} ladder6r8 two-node 8-rank executions are labelled native_success, but legacy manifests omit "
             "NCCL_* settings, so the transport and any host-staging change are not recorded (aggregate_l6r8.py pairs this "
             "lane with the host-staged ladder5gdr lane).")
    L.append(f"- {pvc_nat} of {pvc_nat_all} PVC executions labelled native_success (incl. gates and W-medium) record "
             "CCL_ZE_IPC_EXCHANGE=sockets (and "
             "ZE_FLAT_DEVICE_HIERARCHY=FLAT); whether DDP needs them is not established (the DRMFD setting failed during "
             "measurement only in the TP gate). Under a strict reading these are 'native after site configuration change'.")
    L.append("- FSDP2, Megatron Core (dense and MoE) and JAX ran only on Stampede3 H100 (2 nodes, world size 8), all under "
             "the host-staged change; the record does not show they fail without it (P9 attempt 3401011 failed without "
             "GDR LOC, but that attempt is retained as an invalidated diagnostic, not a capability result). Every other "
             "framework x platform cell outside the tested ones is 'not tested', not unsupported.")
    pre = [r for r in det if r.get("source") == "LS6 P10 preflight capsules"]
    acc = sum(r["count"] for r in det if r.get("source") == "LS6 P10 accepted capsules")
    pre_ok = sum(r["count"] for r in pre if r["outcome_status"] == "native_success")
    pre_bad = [r for r in pre if r["outcome_status"] != "native_success"]
    L.append(f"- Lonestar6 DDP counts include {pre_ok} successful preflight executions in addition to the {acc} accepted "
             f"P10 runs; the {sum(r['count'] for r in pre_bad)} failures are preflight attempts "
             f"({', '.join(sorted({r['outcome_status'] for r in pre_bad}))}; runs "
             f"{'; '.join(x for r in pre_bad for x in r.get('runs', []))}).")
    L.append("- Rented H100 PP failures are from pre-repair and diagnostic archives that preceded the accepted wave.")
    L.append("")
    return L


def energy_md(e):
    L = ["## 3. GPU energy", ""]
    L.append("GPU board power from nvidia-smi only (no CPU, DRAM, NIC, switch or cooling). Only the rank-0 node is "
             "metered; multi-node cluster power is node-0 power x node count (an assumption). PVC has no power data. "
             "J/step = cluster W x median measured step time; mJ/token = J/step / global tokens per step; PPSE_P = "
             "S_P / PIR_P within a weak-scaling ladder (S_P is scaled speedup, not strong-scaling speedup).")
    L.append("")
    rows = []
    for r in e["rows"]:
        if r["row_type"] not in ("ladder_scale", "single_scale"):
            continue
        rows.append([r["ladder"], r["ranks"], r["nodes"], r["n_runs"], f(r["polls_per_gpu_mean"], 1),
                     "measured steps" if r["window"].startswith("measured") else "whole run",
                     pct(r.get("measured_fraction_of_window")), f(r["mean_w_per_sampled_gpu"], 1), f(r["cluster_w"], 1),
                     "yes" if r["power_extrapolated"] else "no", f(r["j_per_step"], 2), f(r["mj_per_token"], 4),
                     f(r.get("S_P")) if r.get("S_P") is not None else "-", f(r.get("PIR_P")) if r.get("PIR_P") is not None else "-",
                     f(r.get("PPSE_P")) if r.get("PPSE_P") is not None else "-"])
    L.append(table(["Ladder / group", "Ranks", "Nodes", "Runs", "Polls/GPU", "Window", "Measured share of window",
                    "W per sampled GPU", "Cluster W", "Extrapolated", "J/step", "mJ/token", "S_P", "PIR_P", "PPSE_P"], rows))
    L.append("")
    L.append("'W per sampled GPU' on 1- and 2-GPU legacy Stampede3 runs averages idle GPUs too (all 4 GPUs of the node are "
             "read); cluster W uses only the active GPUs for those runs. Rented two-node 4- and 8-GPU runs are excluded "
             f"({e['run_counts']['rented_excluded']} runs): node 0 sampled 8 GPUs while only 2 or 4 were active.")
    L.append("")
    L.append("Cross-platform energy per token:")
    L.append("")
    rows = []
    for r in e["rows"]:
        if r["row_type"] != "cross_platform":
            continue
        val = f(r["value"], 3) if r.get("value") is not None else "-"
        ab = f"{f(r['a'], 4)} / {f(r['b'], 4)}" if r.get("a") is not None else "-"
        rows.append([r["comparison"], r["platform"], val, ab, r["comparable"]])
    L.append(table(["Comparison", "Platforms", "Value", "a / b (mJ/token)", "Comparability"], rows))
    L.append("")
    L.append("No energy comparison is matched across platforms: the only measured-window ladders are Lonestar6 (A100, "
             "3-GPU nodes) and the single-scale Stampede3 P6/P9 groups, and the whole-run windows are dominated by "
             "initialization and warmup. The two same-platform window rows show that the window choice alone changes "
             "mJ/token by more than the cross-platform differences being compared.")
    L.append("")
    return L


def cpu_md(c):
    L = ["## 4. CPU (sparse SGD study; Lonestar6 EPYC 7763 and Stampede3 SPR Xeon Max 9480)", ""]
    L.append("Strong scaling, case N = 168 tasks, K = 4 batches (held-out, 4 cohorts, 6 nodes per platform). "
             "S = T1/TP and E = S/P against the serial session of the same case; nodes averaged within cohort, cohorts "
             "weighted equally. Resident = mean of batches 2..K; complete = whole fresh session.")
    L.append("")
    ss = [r for r in c["strong_scaling"] if r["case"] == "N=168,K=4" and r["boundary"] in ("resident", "complete")]
    key = {}
    for r in ss:
        key[(r["platform"], r["backend"], r["P"], r["boundary"])] = r
    rows = []
    for plat in sorted({r["platform"] for r in ss}):
        for be in ("loky", "threading", "dask", "ray"):
            for P in (14, 56, 112):
                a, b = key[(plat, be, P, "resident")], key[(plat, be, P, "complete")]
                rows.append([plat, be, P, f(a["TP_s"]), f(a["efficiency"]), f(b["TP_s"]), f(b["efficiency"])])
    L.append(table(["Platform", "Backend", "P", "Resident TP (s)", "E resident", "Complete TP (s)", "E complete"], rows))
    L.append("")
    L.append("ET slope (dE/dlog2 P over P = 14, 56, 112; N = 168, K = 4):")
    L.append("")
    sl = {(r["platform"], r["backend"], r["boundary"]): r for r in c["et_slopes"] if r["case"] == "N=168,K=4"}
    rows = []
    for plat in sorted({k[0] for k in sl}):
        for be in ("loky", "threading", "dask", "ray"):
            rows.append([plat, be, f(sl[(plat, be, "resident")]["slope_per_log2P"]), f(sl[(plat, be, "complete")]["slope_per_log2P"]),
                         f(sl[(plat, be, "complete")]["slope_per_log2P_incl_P1"])])
    L.append(table(["Platform", "Backend", "Resident", "Complete", "Complete incl. E1 = 1"], rows))
    L.append("")
    L.append("Cross-platform consistency (1 - VR) for N = 168, K = 4, best time over P per backend:")
    L.append("")
    rows = [[r["backend"], r["boundary"], f"{f(r['best_ls6_s'])} @{r['best_ls6_P']}", f"{f(r['best_spr_s'])} @{r['best_spr_P']}",
             f(r["consistency"]), f(r["consistency_speedup_normalized"])]
            for r in c["consistency"] if r["case"] == "N=168,K=4"]
    L.append(table(["Backend", "Boundary", "Best LS6 (s @P)", "Best SPR (s @P)", "1 - VR (raw time)",
                    "1 - VR (speedup-normalized, not NNoPP v1)"], rows))
    lo = min(r["consistency"] for r in c["consistency"])
    hi = max(r["consistency"] for r in c["consistency"])
    L.append("")
    L.append(f"Across all {len({r['case'] for r in c['consistency']})} cases and both boundaries, raw-time consistency ranges {f(lo)} to {f(hi)}; with two platforms "
             "VR cannot exceed 0.5, and the raw-time value mostly reflects the per-core speed difference (serial alone "
             "is below 1).")
    L.append("")
    L.append("Backend availability: " + c["backend_availability_note"])
    L.append("")
    L.append("Calibration cost and break-even (original primary tables; node-seconds; break-even H* = profile cost / "
             "per-trace saving against fixed loky14, per cohort):")
    L.append("")
    cost = {(r["platform"], r["policy"]): r for r in c["calibration_cost"]}
    be = {}
    for r in c["break_even"]:
        be.setdefault((r["platform"], r["policy"]), []).append(r["break_even_traces"])
    rows = []
    for (plat, pol), r in sorted(cost.items()):
        h = [x for x in be.get((plat, pol), []) if x is not None]
        rows.append([plat, pol, r.get("required_sessions", "-"), f(r["profile_node_s"], 1),
                     f"{f(min(h), 1)} to {f(max(h), 1)}" if h else "-"])
    L.append(table(["Platform", "Policy", "Sessions", "Profile node-s", "H* range over 4 cohorts (traces)"], rows))
    L.append("")
    for r in c["crossover"]:
        L.append(f"- {r['platform']}: phase-wave overtakes Cal112/3 after {f(r['crossover_traces'], 0)} four-case traces "
                 f"(extra profile {f(r['profile_difference_node_s'], 1)} node-s / extra saving "
                 f"{f(r['mean_saving_difference_node_s'], 3)} node-s per trace).")
    for r in c["hindsight"]:
        L.append(f"- {r['platform']}: hindsight best constant {r['selected']} (selected with evaluation data; not deployable).")
    L.append("")
    L.append("Focused LS6 dense extension (Covertype HGB, N = 32, K = 3, P = 8):")
    L.append("")
    for r in c["focused"]:
        if r["item"].startswith("dense_source_complete"):
            L.append(f"- Profiled policy vs fixed threading: equal-cohort mean saving {f(r['equal_cohort_mean_saving_node_s'])} "
                     f"node-s per trace (cohort range {f(r['min_cohort_saving_node_s'])} to {f(r['max_cohort_saving_node_s'])}); "
                     f"point break-even {r['point_break_even']}; {r['accepted_sessions']} accepted sessions.")
        elif r["item"].startswith("cohort"):
            L.append(f"- {r['item']}: profile {f(r['incremental_profile_node_s'], 2)} node-s, saving "
                     f"{f(r['saving_per_trace_s'])} s/trace, net at H = 100 {f(r['net_H100_node_s'], 1)} node-s.")
        elif r["item"].startswith("placement"):
            L.append(f"- {r['item']}: 1x16 {f(r['T_1node_16workers_s'], 2)} s vs 2x8 {f(r['T_2nodes_8workers_s'], 2)} s "
                     f"(ratio {f(r['ratio_T1x16_over_T2x8'])}); {r['scope']}.")
        else:
            L.append(f"- {r['item']}: {f(r['excess_s'], 2)} s (first backend {r['first_backend']}; post hoc).")
    L.append("")
    tot = [r for r in c["utilization"] if r["campaign"].startswith("ALL")][0]
    L.append(f"Allocation utilization (original study): accepted-session node-s {f(tot['accepted_session_node_s'], 1)} of "
             f"{f(tot['allocated_node_s'], 0)} allocated ({pct(tot['fraction'])}); failed sessions "
             f"{f(tot['failed_session_node_s'], 1)} node-s; {f(tot['accounted_su'], 4)} SU of a {f(tot['su_cap'], 0)}-SU cap. "
             "Per-campaign values are in cpu_metrics.csv.")
    L.append("")
    L.append("CPU-seconds and memory per backend (N = 168, K = 4; task process CPU delta incl. framework work; not node "
             "utilization):")
    L.append("")
    rows = [[r["platform"], r["backend"], r["P"], f(r["task_cpu_s_per_session"], 1), f(r["max_worker_peak_rss_MiB"], 0),
             f(r["sum_distinct_worker_peak_rss_MiB"], 0)] for r in c["cpu_memory"]]
    L.append(table(["Platform", "Backend", "P", "Task CPU-s per session", "Max worker peak RSS (MiB)",
                    "Sum of worker peak RSS (MiB)"], rows))
    L.append("")
    L.append("Threading rows show n/a for CPU-seconds and summed RSS: the threading backend records an overlapping "
             "process-wide CPU delta per task and one shared process, so neither can be attributed per session.")
    L.append("")
    for r in c["energy_fields"]:
        L.append(f"Energy: {r['count']} revision-stage result.json files carry `energy_status` = '{r['value']}' "
                 f"(energy_j null: {r['energy_j_null']}); no CPU energy, power, PPSE or MBEPR value exists.")
    L.append("")
    return L


def complexity_md(x):
    L = ["## 5. Complexity evidence (facts only, no scores)", ""]
    L.append("'Interventions' counts distinct recorded nondefault configuration changes or registered alternate paths "
             "observed on completed runs of the solution (items marked none/unsupported are context). Launcher line "
             "counts are non-blank, non-comment lines of the archived, instrumented harnesses; they are not minimal "
             "implementations and include BenchGuard instrumentation.")
    L.append("")
    rows = []
    for r in x["rows"]:
        if r["row_type"] != "solution":
            continue
        fm = r["failure_modes"]
        if r["family"] == "CPU":
            fails = f"{fm['failed_session_record_count']} failed session record(s); claims: " + \
                    "; ".join(c.split(":")[0] for c in fm["revision_claims"])
        else:
            fl = fm.get("failures") or {}
            fails = (f"{sum(fl.values())} failed executions" if fl else "no failed executions in the counted set") + \
                    ("; failed attempt 3401011: " + fm["failed_attempt_3401011"] if fm.get("failed_attempt_3401011") else "")
        rows.append([r["family"], r["solution"], r["distinct_interventions"],
                     "; ".join(r["configuration_interventions"]) or "-", fails, r["launcher_code"], r["dependencies"]])
    L.append(table(["Family", "Solution", "Interventions", "What", "Failure modes", "Launcher / code", "Dependencies"], rows))
    L.append("")
    L.append("Full failure-mode lists (with claim texts and statuses) are in complexity_evidence.csv. The CPU claim C02 "
             "(OOM as the cause of the loky worker replacement) is marked unsupported in the claim table and is listed "
             "only as a claim, not as a cause.")
    L.append("")
    return L


GAPS = [
    "No GPU scale is common to all four platforms: Lonestar6 rungs are 3/6/12/24 GPUs; the other three share 1/2/4/8 ranks.",
    "Smallest units differ: single device without DDP (Stampede3 H100, PVC), DeepSpeed engine at world size 1 (rented), "
    "3-rank DDP node (Lonestar6).",
    "The rented H100 wave uses a different implementation (DeepSpeed bf16 engine, gradient clipping, profiler on, "
    "CUDA-event timer); its throughput is not a like-for-like workload comparison.",
    "Lonestar6 per-GPU throughput is far below the H100 values for the same model dimensions; the archive does not explain "
    "the gap.",
    "PVC ranks are tiles; tile-to-card mapping is not recorded for the legacy ladders, so per-card PVC values are not "
    "established. PVC has no power data.",
    "Stampede3 H100 two-node transport is not recorded for ladder6r8, and ladder2 'native' runs used TCP per the archive "
    "notes.",
    "Energy: rank-0-node GPU board power only; multi-node power is extrapolated; Stampede3 measured windows hold 1-2 polls; "
    "whole-run windows are dominated by initialization; no strong-scaling ladder exists, so PPSE uses scaled speedup.",
    "FSDP2, Megatron Core and JAX have outcome evidence only (Stampede3 H100, 2 nodes, world size 8, host-staged); no "
    "throughput, energy or scaling values.",
    "TP and PP are categorical only (rented TP efficiency withdrawn; rented PP schedule drift: planned microbatches differ "
    "from resolved gradient accumulation).",
    "CPU: three worker counts within one node; cohorts are temporal replicates with no reported intervals; no CPU energy; "
    "threading CPU-seconds and summed RSS not attributable; focused extension is LS6-only, dense HGB, one P.",
    "Some revision-stage CPU failure facts are cited from CLAIM_EVIDENCE.csv claim texts rather than recomputed from raw "
    "logs (N01, N05, F01-F04, R5_03, G07).",
    "An RTX 5090 branch (rebuild/pvc/results/rtx5090_seq1024) exists but is outside scope; archive notes say it lacks "
    "per-rank batch and names a different backend.",
]


def main():
    fr = load()
    mj = metrics_json(fr)
    L = ["# NNoPP extended benchmark: metrics dataset", ""]
    L.append(f"Generated {mj['generated_utc']} by `scripts/build_report.py` from the fragments of five scripts. "
             f"{mj['source_file_count']:,} archive files were read (paths and sha256 in metrics.json). Archives were "
             "read-only. Novelty is expert-only and has no data here; usefulness numbers are the CPU calibration "
             "economics in Section 4.")
    L.append("")
    L += gpu_perf_md(fr["gpu_performance"])
    L += support_md(fr["gpu_support_states"])
    L += energy_md(fr["gpu_energy"])
    L += cpu_md(fr["cpu_metrics"])
    L += complexity_md(fr["complexity_evidence"])
    L.append("## 6. Known gaps")
    L.append("")
    L += [f"- {g}" for g in GAPS]
    L.append("")
    with open(os.path.join(ANALYSIS, "METRICS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(x for x in L if x is not None) + "\n")
    print("wrote METRICS.md and metrics.json;", mj["source_file_count"], "sources")


if __name__ == "__main__":
    main()
