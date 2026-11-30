"""DDP W-small (TinyTransformerLM) throughput, per-GPU throughput and weak-scaling efficiency
on four GPU platforms, read directly from the BenchGuard archive (read-only).

Platforms and raw sources (relative to the BenchGuard root):
  Stampede3 H100  LEGACY-H100/ladder6r8/h100p_ws_ddp_{1node_scale_1,2,4; 2node_scale_8}/rNN/
                  summary_metrics.json + run_manifest.json  (10 repeats per scale)
                  alt 8-rank lane: LEGACY-H100/ladder5gdr/h100gdroff_ws_ddp_2node_scale_8 (3 repeats)
  Rented H100     RENTED/runs/{ddp,tp,pp}_{single,multi}_node_scale_K/repeats/repeat_0N/
                  step_metrics.csv + run_manifest.json + resolved_deepspeed_config.json (3 repeats)
                  TP: global tokens per step grow with ranks (weak scaling, baseline = TP at 1 rank).
                  PP: global tokens per step are fixed (strong scaling, baseline = PP at 2 stages, its smallest).
  Stampede3 PVC   LEGACY-PVC/ladder_native/pvc_ddp_single_node_scale_K/rNN/ (3 repeats, native XCCL)
                  LEGACY-PVC/ladder1_gloo/pvc_ddp_single_node_scale_K/rNN/ (socket fallback, 3 repeats)
  Lonestar6 A100  LS6-PT/p10_ls6_scale_bBB_nNN/attempt-NN/finalized-bundle/attempt/runs/<run>/capsule.json,
                  selected by capsule hash from lonestar6/releases/p10_ls6_final_2026-09-15/derived/
                  p10_analysis_inputs.json (5 blocks x 1/2/4/8 nodes, 3 A100 per node)

Two per-run throughput estimators are reported:
  registered  the estimator each study registered: mean of per-step tokens/s for the legacy
              Stampede3 H100, PVC and rented harnesses (the certificates' source field), and
              global tokens per step / median step time for Lonestar6.
  uniform     global tokens per step / median measured step time, for every platform.
Weak efficiency at scale P versus baseline B: mean T(P) / ((P/B) x mean T(B)) (ratio of means,
the paper's Table XI estimator). Lonestar6 additionally gets its registered block estimator
(geometric mean over 5 ladder blocks of median_time(1 node) / median_time(n nodes)).
Bootstrap: 10,000 percentile replicates, seed 20261015, resampling runs within scale groups
(blocks for the Lonestar6 geometric mean). These intervals are this script's, not the paper's.

Usage: python -I gpu_performance.py
"""
from __future__ import annotations

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ANALYSIS, LEGACY_H100, LEGACY_PVC, LS6_PT, RENTED, Sources, bg,  # noqa: E402
                     boot_geomean_paired, boot_ratio_of_means, mean, write_csv, write_fragment)

src = Sources()


def run_record(platform, lane, scale_ranks, nodes, rep, steps_ms, tok_per_step, per_step_tps, extra):
    med = statistics.median(steps_ms)
    r = dict(platform=platform, lane=lane, ranks=scale_ranks, nodes=nodes, repeat=rep,
             measured_steps=len(steps_ms), median_step_ms=med, tokens_per_step=tok_per_step,
             tps_uniform=tok_per_step / (med / 1000.0),
             tps_mean_of_steps=statistics.fmean(per_step_tps) if per_step_tps else None)
    r.update(extra)
    return r


# ------------------------------------------------------------------ Stampede3 H100 / PVC legacy
def legacy_runs(base_rel, ladder, cfg, platform, lane):
    out = []
    d = bg(f"{base_rel}/{ladder}/{cfg}")
    if not src.isdir(d):
        return out
    for rep in src.listdir(d):
        rd = os.path.join(d, rep)
        sp = os.path.join(rd, "summary_metrics.json")
        if not src.exists(sp):
            continue
        s = src.json(sp)
        m = src.json(os.path.join(rd, "run_manifest.json"))
        wl = m["workload"]
        stack = m["stack"]
        out.append(run_record(
            platform, lane, s["world_size"], s["node_count"], rep, s["step_time_ms"], s["tokens_per_step"],
            s["throughput_tokens_per_s"],
            dict(model=wl["model"], layers=wl["num_layers"], hidden=wl["hidden_size"], heads=wl["num_heads"],
                 vocab=wl["vocab_size"], mlp_ratio=wl["mlp_ratio"], per_rank_batch=wl["micro_batch_size"],
                 seq_len=wl["seq_len"], precision=wl["precision"], warmup=wl["warmup_steps"],
                 measured=wl["measured_steps"], torch=stack["torch_version"], dist_backend=stack["dist_backend"],
                 backend_detail=stack["runtime_backend_detail"],
                 env_flat=(m.get("env") or {}).get("ZE_FLAT_DEVICE_HIERARCHY"),
                 env_ipc=(m.get("env") or {}).get("CCL_ZE_IPC_EXCHANGE"),
                 devices_enumerated=(m.get("xpu_inventory") or m.get("cuda_inventory") or {}).get("device_count"),
                 status=m["status"])))
    return out


def stampede3_h100():
    rows = []
    for cfg in ("h100p_ws_ddp_1node_scale_1", "h100p_ws_ddp_1node_scale_2", "h100p_ws_ddp_1node_scale_4",
                "h100p_ws_ddp_2node_scale_8"):
        rows += legacy_runs(LEGACY_H100, "ladder6r8", cfg, "Stampede3 H100", "ladder6r8 (protocol control, n=10)")
    rows += legacy_runs(LEGACY_H100, "ladder5gdr", "h100gdroff_ws_ddp_2node_scale_8", "Stampede3 H100",
                        "ladder5gdr host-staged RDMA (NCCL_IB_HCA==mlx5_0, NCCL_NET_GDR_LEVEL=LOC)")
    return rows


def stampede3_tp_pp():
    """Tensor parallel: ladder1 W-small 1/2/4 GPUs (5 repeats) and the ladder5gdr host-staged 2-node 8-GPU lane
    (3 repeats). Pipeline parallel: ladder6r8 DeepSpeed microbatched pipeline (8 microbatches per step), 2 and 4
    stages on one node (3 repeats); these records hold summary_metrics.json only."""
    tp = []
    for k in (1, 2, 4):
        tp += legacy_runs(LEGACY_H100, "ladder1", f"h100s3_ws_tp_1node_scale_{k}", "Stampede3 H100", "ladder1 TP")
    tp += legacy_runs(LEGACY_H100, "ladder5gdr", "h100gdroff_ws_tp_2node_scale_8", "Stampede3 H100",
                      "ladder5gdr TP host-staged RDMA")
    pp = []
    for st in (2, 4):
        d = bg(f"{LEGACY_H100}/ladder6r8/h100dspp_ws_pp_1node_stages{st}")
        for rep in src.listdir(d):
            sp = os.path.join(d, rep, "summary_metrics.json")
            if not src.exists(sp):
                continue
            s = src.json(sp)
            pp.append(run_record("Stampede3 H100", "ladder6r8 DeepSpeed PP microbatched", s["world_size"], 1, rep,
                                 s["step_time_ms"], s["tokens_per_step"], None,
                                 dict(pipeline_stages=s["pipeline_stages"],
                                      micro_batches_per_step=s["micro_batches_per_step"],
                                      torch=s["torch_version"], deepspeed=s["deepspeed_version"], status="completed")))
    return tp, pp


def pvc():
    rows = []
    for k in (1, 2, 4, 8):
        rows += legacy_runs(LEGACY_PVC, "ladder_native", f"pvc_ddp_single_node_scale_{k}", "Stampede3 PVC",
                            "ladder_native (XCCL)")
    for k in (2, 4, 8):
        rows += legacy_runs(LEGACY_PVC, "ladder1_gloo", f"pvc_ddp_single_node_scale_{k}", "Stampede3 PVC",
                            "ladder1_gloo (socket fallback, host-staged gloo all-reduce)")
    return rows


# ------------------------------------------------------------------ rented H100
def rented(prefix="ddp_"):
    rows = []
    base = bg(RENTED + "/runs")
    for cfg in src.listdir(base):
        if not cfg.startswith(prefix) or "pre_hybrid" in cfg:
            continue
        rp = os.path.join(base, cfg, "repeats")
        for rep in src.listdir(rp):
            d = os.path.join(rp, rep)
            m = src.json(os.path.join(d, "run_manifest.json"))
            st = src.csv(os.path.join(d, "step_metrics.csv"))
            dsp = os.path.join(d, "resolved_deepspeed_config.json")
            ds = src.json(dsp) if src.exists(dsp) else {}
            steps = [float(r["step_time_ms"]) for r in st]
            tps = [float(r["throughput_tokens_per_s"]) for r in st]
            tok = round(statistics.median(t * s / 1000 for t, s in zip(tps, steps)))
            fs = m.get("framework_stack") or {}
            qg = m.get("quality_guardrail") or {}
            nodes = m["node_count"]
            rows.append(run_record(
                "Rented H100 SXM", "multi-node (2 nodes)" if nodes > 1 else "single node", m["device_count"], nodes,
                rep, steps, tok, tps,
                dict(model=qg.get("model_size_label"), per_rank_batch=ds.get("train_micro_batch_size_per_gpu"),
                     seq_len=1024 if tok % 1024 == 0 else None, precision=qg.get("precision_mode"),
                     measured=len(steps), torch=fs.get("framework_version"), dist_backend="nccl (DeepSpeed)",
                     backend_detail=f"deepspeed ZeRO stage {ds.get('zero_optimization', {}).get('stage')}, "
                                    f"bf16 engine={ds.get('bf16', {}).get('enabled')}, "
                                    f"gradient_clipping={ds.get('gradient_clipping')}",
                     status="completed", parallelism=prefix.rstrip("_"))))
    return rows


# ------------------------------------------------------------------ Lonestar6
def lonestar6():
    inputs = src.json(bg("lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json"))
    accepted = {b["capsule_hash"]: b for b in inputs["source_bindings"]}
    pt = bg(LS6_PT)
    rows, seen = [], set()
    for cell in src.listdir(pt):
        if "_scale_" not in cell:
            continue
        for att in src.listdir(os.path.join(pt, cell)):
            runs = os.path.join(pt, cell, att, "finalized-bundle", "attempt", "runs")
            if not src.isdir(runs):
                continue
            for run in src.listdir(runs):
                cp = os.path.join(runs, run, "capsule.json")
                # the n04 cells of blocks 1-5 also hold collector on/off overhead runs; keep the ladder rung only
                if not run.endswith("_scale") or not src.exists(cp):
                    continue
                c = src.json(cp)
                h = c["integrity"]["capsule_hash"]
                if h not in accepted or h in seen:
                    continue
                seen.add(h)
                o, wl, topo = c["observation"], c["workload"], c["topology"]
                model = wl["model"]
                block = int(cell.split("_b")[1].split("_")[0])
                r = run_record(
                    "Lonestar6 A100-PCIE-40GB", "P10 weak-scaling ladder", topo["world_size"], topo["node_count"],
                    f"block{block:02d}", o["step_time_ms"], wl["tokens_per_step"], o["throughput_tokens_per_s"],
                    dict(model=model.get("class"), layers=model["transformer_blocks"]["count"],
                         hidden=model["token_embedding"]["embedding_dim"],
                         heads=model["transformer_blocks"]["self_attention"]["num_heads"],
                         vocab=model["token_embedding"]["num_embeddings"],
                         mlp_ratio=model["transformer_blocks"]["mlp"]["hidden_features"]
                         // model["transformer_blocks"]["mlp"]["input_features"],
                         params=model.get("trainable_parameter_count"), per_rank_batch=wl["per_rank_batch_size"],
                         seq_len=wl["sequence_length"], precision="bf16 autocast (capsule)",
                         warmup=(o.get("measurement_boundary") or {}).get("warmup_steps_excluded"),
                         measured=len(o["step_time_ms"]),
                         torch=(c["software"]["framework"].get("runtime") or {}).get("version"),
                         dist_backend=c["transport"].get("observed_backend"),
                         backend_detail="torch DDP (all rungs, incl. 1 node = 3 ranks)",
                         transport=c["transport"].get("observed_transport"), rank_semantics=topo["rank_semantics"],
                         block=block, status=c["outcome"]["status"]))
                rows.append(r)
    return rows, inputs


def by_scale(rows, key="tps_registered"):
    g = {}
    for r in rows:
        g.setdefault(r["ranks"], []).append(r[key])
    return g


def main():
    s3, rent, pv = stampede3_h100(), rented(), pvc()
    rtp, rpp = rented("tp_"), rented("pp_")
    s3tp, s3pp = stampede3_tp_pp()
    for r in s3tp + s3pp:
        r["tps_registered"] = r["tps_mean_of_steps"] if r["tps_mean_of_steps"] is not None else r["tps_uniform"]
    ls6, ls6_inputs = lonestar6()
    for r in s3 + rent + pv + rtp + rpp:
        r["tps_registered"] = r["tps_mean_of_steps"]
    for r in ls6:
        r["tps_registered"] = r["tps_uniform"]  # tokens_per_step / median step (P10 registered median)

    lanes = {
        "Stampede3 H100": [r for r in s3 if r["lane"].startswith("ladder6r8")],
        "Stampede3 H100 (8-rank host-staged lane)": [r for r in s3 if r["lane"].startswith("ladder5gdr")],
        "Rented H100 SXM (1 node)": [r for r in rent if r["nodes"] == 1],
        "Rented H100 SXM (2 nodes)": [r for r in rent if r["nodes"] == 2],
        "Stampede3 PVC (native XCCL)": [r for r in pv if r["lane"].startswith("ladder_native")],
        "Stampede3 PVC (socket fallback)": [r for r in pv if r["lane"].startswith("ladder1_gloo")],
        "Lonestar6 A100": ls6,
        "Rented H100 SXM TP (1 node)": [r for r in rtp if r["nodes"] == 1],
        "Rented H100 SXM TP (2 nodes)": [r for r in rtp if r["nodes"] == 2],
        "Rented H100 SXM PP (1 node)": [r for r in rpp if r["nodes"] == 1],
        "Rented H100 SXM PP (2 nodes)": [r for r in rpp if r["nodes"] == 2],
        "Stampede3 H100 TP": [r for r in s3tp if r["lane"] == "ladder1 TP"],
        "Stampede3 H100 TP (2 nodes, host-staged)": [r for r in s3tp if r["lane"].startswith("ladder5gdr")],
        "Stampede3 H100 PP (microbatched)": s3pp,
    }
    phys = {"Stampede3 PVC (native XCCL)": "tile", "Stampede3 PVC (socket fallback)": "tile"}

    out = []
    frag = {"scale_points": [], "efficiencies": [], "matched": [], "certificate_checks": [], "workload_identity": []}

    # ---- per-scale throughput
    for lane, rows in lanes.items():
        for P in sorted(by_scale(rows)):
            g = [r for r in rows if r["ranks"] == P]
            for est in ("registered", "uniform"):
                vals = [r["tps_" + est] for r in g]
                m = statistics.fmean(vals)
                unit = phys.get(lane, "GPU card")
                rec = dict(row_type="throughput", platform=lane, ranks=P, nodes=g[0]["nodes"],
                           rank_unit=unit, estimator=est, metric="total_throughput", value=m,
                           unit="tokens/s (global)", min=min(vals), max=max(vals), n_runs=len(vals),
                           median_step_ms_mean=statistics.fmean(r["median_step_ms"] for r in g),
                           tokens_per_step=g[0]["tokens_per_step"])
                out.append(rec)
                out.append(dict(rec, metric="per_rank_throughput", value=m / P, min=min(vals) / P,
                                max=max(vals) / P, unit=f"tokens/s per {unit}"))
                frag["scale_points"].append(dict(lane=lane, ranks=P, nodes=g[0]["nodes"], estimator=est,
                                                 mean_tokens_per_s=m, per_rank=m / P, n=len(vals)))

    # ---- weak efficiency, ratio of means, every lane vs its own smallest scale
    def eff(lane, base_rows, top_rows, est, label, base_desc, top_desc):
        num = [r["tps_" + est] for r in top_rows]
        den = [r["tps_" + est] for r in base_rows]
        k = top_rows[0]["ranks"] / base_rows[0]["ranks"]
        e = statistics.fmean(num) / (k * statistics.fmean(den))
        lo, hi = boot_ratio_of_means(num, den, k)
        strong = " PP " in lane
        lane = lane.replace(" PP ", "").rstrip() if lane.endswith(" PP ") else lane
        rec = dict(row_type="strong_efficiency" if strong else "weak_efficiency", platform=lane, estimator=est,
                   metric="strong_efficiency_ratio_of_means" if strong else "weak_efficiency_ratio_of_means",
                   value=e, unit="ratio", ci_low=lo, ci_high=hi, scale_factor=k, from_ranks=base_rows[0]["ranks"],
                   to_ranks=top_rows[0]["ranks"], from_nodes=base_rows[0]["nodes"], to_nodes=top_rows[0]["nodes"],
                   n_runs=f"{len(den)}+{len(num)}", comparison=label, baseline=base_desc, endpoint=top_desc)
        out.append(rec)
        frag["efficiencies"].append({k2: rec[k2] for k2 in rec if k2 != "row_type"})
        return e

    s3l = lanes["Stampede3 H100"]
    r1 = lanes["Rented H100 SXM (1 node)"]
    r2 = lanes["Rented H100 SXM (2 nodes)"]
    pvn = lanes["Stampede3 PVC (native XCCL)"]
    pvg = lanes["Stampede3 PVC (socket fallback)"]
    hs = lanes["Stampede3 H100 (8-rank host-staged lane)"]
    at = lambda rows, P: [r for r in rows if r["ranks"] == P]  # noqa: E731
    for est in ("registered", "uniform"):
        for P in (2, 4, 8):
            eff("Stampede3 H100", at(s3l, 1), at(s3l, P), est, f"x{P}", "1 H100 (single device, no DDP wrapper)",
                f"{P} H100 on {at(s3l, P)[0]['nodes']} node(s)")
            eff("Stampede3 PVC (native XCCL)", at(pvn, 1), at(pvn, P), est, f"x{P}",
                "1 PVC tile (single device, no DDP wrapper)", f"{P} PVC tiles on 1 node (XCCL)")
            eff("Rented H100 SXM (1 node)", at(r1, 1), at(r1, P), est, f"x{P}", "1 H100 SXM (DeepSpeed, world 1)",
                f"{P} H100 SXM on 1 node")
        for P in (4, 8, 16):
            eff("Rented H100 SXM (2 nodes)", at(r1, 1), at(r2, P), est, f"x{P}", "1 H100 SXM (DeepSpeed, world 1)",
                f"{P} H100 SXM on 2 nodes")
        eff("Stampede3 H100 (8-rank host-staged lane)", at(s3l, 1), at(hs, 8), est, "x8",
            "1 H100 (ladder6r8 single device)", "8 H100 on 2 nodes, ladder5gdr host-staged (different campaign)")
        for P in (2, 4, 8):
            eff("Stampede3 PVC (socket fallback)", at(pvn, 1), at(pvg, P), est, f"x{P}",
                "1 PVC tile (ladder_native single device)", f"{P} PVC tiles, gloo socket fallback")
        for n in (2, 4, 8):
            eff("Lonestar6 A100", at(ls6, 3), at(ls6, 3 * n), est, f"x{n}", "1 node = 3 A100 under DDP (3 ranks)",
                f"{n} nodes = {3 * n} A100")
        t1, t2 = lanes["Rented H100 SXM TP (1 node)"], lanes["Rented H100 SXM TP (2 nodes)"]
        for P in (2, 4, 8):
            eff("Rented H100 SXM TP (1 node)", at(t1, 1), at(t1, P), est, f"x{P}", "1 H100 SXM (TP harness, world 1)",
                f"{P} H100 SXM on 1 node, tensor parallel")
        for P in (4, 8, 16):
            eff("Rented H100 SXM TP (2 nodes)", at(t1, 1), at(t2, P), est, f"x{P}", "1 H100 SXM (TP harness, world 1)",
                f"{P} H100 SXM on 2 nodes, tensor parallel")
        q1, q2 = lanes["Stampede3 H100 TP"], lanes["Stampede3 H100 TP (2 nodes, host-staged)"]
        for P in (2, 4):
            eff("Stampede3 H100 TP", at(q1, 1), at(q1, P), est, f"x{P}", "1 H100 (ladder1 TP harness, world 1)",
                f"{P} H100 on 1 node, tensor parallel")
        eff("Stampede3 H100 TP (2 nodes, host-staged)", at(q1, 1), at(q2, 8), est, "x8",
            "1 H100 (ladder1 TP harness, world 1)", "8 H100 on 2 nodes, ladder5gdr host-staged (different campaign)")
        s3p = lanes["Stampede3 H100 PP (microbatched)"]
        eff("Stampede3 H100 PP (microbatched)", at(s3p, 2), at(s3p, 4), est, "x2",
            "2 H100, 2 stages, 8 microbatches (fixed global batch)", "4 H100, 4 stages, 8 microbatches")
        p1, p2 = lanes["Rented H100 SXM PP (1 node)"], lanes["Rented H100 SXM PP (2 nodes)"]
        for P in (4, 8):
            eff("Rented H100 SXM PP (1 node)", at(p1, 2), at(p1, P), est, f"x{P // 2}",
                "2 H100 SXM, 2 pipeline stages (smallest PP scale; fixed global batch)",
                f"{P} H100 SXM on 1 node, {P} stages")
        for P in (4, 8, 16):
            eff("Rented H100 SXM PP (2 nodes)", at(p1, 2), at(p2, P), est, f"x{P // 2}",
                "2 H100 SXM, 2 pipeline stages (smallest PP scale; fixed global batch)",
                f"{P} H100 SXM on 2 nodes, {P} stages")

    # ---- Lonestar6 registered block estimator (paired geometric mean)
    ls6_blocks = {}
    for r in ls6:
        ls6_blocks.setdefault(r["block"], {})[r["nodes"]] = r["median_step_ms"]
    for n in (2, 4, 8):
        vals = [ls6_blocks[b][1] / ls6_blocks[b][n] for b in sorted(ls6_blocks)]
        gm = math.exp(statistics.fmean(math.log(v) for v in vals))
        lo, hi = boot_geomean_paired(vals)
        rec = dict(row_type="weak_efficiency", platform="Lonestar6 A100", estimator="registered_block_geomean",
                   metric="weak_efficiency_geomean_of_blocks", value=gm, unit="ratio", ci_low=lo, ci_high=hi,
                   scale_factor=n, from_ranks=3, to_ranks=3 * n, from_nodes=1, to_nodes=n, n_runs="5 blocks",
                   comparison=f"x{n}", baseline="1 node = 3 A100 (same block)", endpoint=f"{n} nodes",
                   block_values=vals)
        out.append(rec)
        frag["efficiencies"].append({k: rec[k] for k in rec if k != "row_type"})

    # ---- certificate cross-checks (read the certified value and compare)
    def cert(name):
        return src.json(bg(f"certificates/{name}.json"))
    checks = [
        ("p2_valid_h100_weak_scaling", "Stampede3 H100", "x4"),
        ("p6_rented_h100_ddp_weak_scaling", "Rented H100 SXM (1 node)", "x8"),
        ("p6_pvc_native_ddp_weak_scaling", "Stampede3 PVC (native XCCL)", "x8"),
    ]
    for name, lane, comp in checks:
        c = cert(name)
        mine = [e for e in frag["efficiencies"] if e["platform"] == lane and e["comparison"] == comp
                and e["estimator"] == "registered"][0]
        frag["certificate_checks"].append(dict(certificate=name, certified=c["metric"]["derived_value"],
                                               certified_interval=c["metric"]["interval"],
                                               recomputed=mine["value"],
                                               abs_diff=abs(c["metric"]["derived_value"] - mine["value"])))
    sca = src.json(bg("lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_scaling_analysis.json"))
    for n in ("2", "4", "8"):
        mine = [e for e in frag["efficiencies"] if e["platform"] == "Lonestar6 A100"
                and e["estimator"] == "registered_block_geomean" and e["comparison"] == f"x{n}"][0]
        ref = sca["estimates_by_node_count"][n]
        frag["certificate_checks"].append(dict(certificate=f"p10_scaling_analysis nodes={n}",
                                               certified=ref["geometric_mean"],
                                               certified_interval=ref["two_sided_95_interval"],
                                               recomputed=mine["value"], abs_diff=abs(ref["geometric_mean"] - mine["value"])))
    xd = cert("p6_cross_deployment_wsmall_ddp_throughput_ratio")
    s3_8 = statistics.fmean(r["tps_registered"] for r in at(s3l, 8))
    r2_8 = statistics.fmean(r["tps_registered"] for r in at(r2, 8))
    frag["certificate_checks"].append(dict(
        certificate="p6_cross_deployment_wsmall_ddp_throughput_ratio", certified=xd["metric"]["derived_value"],
        certified_interval=xd["metric"]["interval"],
        certified_raw_samples=xd["metric"]["raw_samples"],
        recomputed_note=("certificate binds 3 Stampede3 runs (values match ladder5gdr host-staged lane) vs "
                         "3 rented 2-node 8-rank runs; recomputed here from those lanes"),
        recomputed=statistics.fmean(r["tps_registered"] for r in at(hs, 8)) / r2_8,
        ladder6r8_over_rented2node=s3_8 / r2_8))

    # ---- matched comparison rows
    def per_rank(rows, P, est="uniform"):
        g = at(rows, P)
        return statistics.fmean(r["tps_" + est] for r in g) / P, len(g)

    matched = []
    for est in ("uniform", "registered"):
        for lane, rows, P, note in (
            ("Stampede3 H100", s3l, 1, "1 card, single device (no DDP wrapper)"),
            ("Rented H100 SXM (1 node)", r1, 1, "1 card, DeepSpeed engine at world size 1"),
            ("Stampede3 PVC (native XCCL)", pvn, 1, "1 tile = half a Max 1550 card, single device (no DDP wrapper)"),
            ("Lonestar6 A100", ls6, 3, "smallest unit is 1 node = 3 A100 under DDP; value = node throughput / 3"),
        ):
            v, n = per_rank(rows, P, est)
            matched.append(dict(row_type="matched", comparison="per_rank_throughput_smallest_unit", platform=lane,
                                estimator=est, ranks=P, value=v, unit="tokens/s per rank", n_runs=n, note=note))
        for lane, rows, P, note in (
            ("Stampede3 H100", s3l, 8, "2 nodes x 4 H100; NCCL transport not recorded (see flags)"),
            ("Stampede3 H100 (8-rank host-staged lane)", hs, 8, "2 nodes x 4 H100, host-staged RDMA (SWRC)"),
            ("Rented H100 SXM (2 nodes)", r2, 8, "2 nodes x 4 H100 SXM, RDMA GDR"),
            ("Rented H100 SXM (1 node)", r1, 8, "1 node x 8 H100 SXM"),
            ("Stampede3 PVC (native XCCL)", pvn, 8, "1 node, 8 tiles (4 cards if 2 tiles/card), XCCL"),
        ):
            v, n = per_rank(rows, P, est)
            matched.append(dict(row_type="matched", comparison="per_rank_throughput_8_ranks", platform=lane,
                                estimator=est, ranks=P, value=v, unit="tokens/s per rank", n_runs=n, note=note))
        for lane, rows, P, note in (
            ("Lonestar6 A100", ls6, 6, "nearest LS6 rungs to 8 ranks (no 8-GPU rung exists): 6 GPUs / 2 nodes"),
            ("Lonestar6 A100", ls6, 12, "nearest LS6 rungs to 8 ranks: 12 GPUs / 4 nodes"),
        ):
            v, n = per_rank(rows, P, est)
            matched.append(dict(row_type="matched", comparison="per_rank_throughput_LS6_nearest_to_8", platform=lane,
                                estimator=est, ranks=P, value=v, unit="tokens/s per rank", n_runs=n, note=note))
    out += matched
    frag["matched"] = matched

    # ---- workload identity
    def ident(lane, rows, extra):
        r0 = rows[0]
        keys = ("model", "layers", "hidden", "heads", "vocab", "mlp_ratio", "params", "per_rank_batch", "seq_len",
                "precision", "warmup", "measured", "torch", "dist_backend", "backend_detail", "env_flat", "env_ipc",
                "devices_enumerated", "transport", "rank_semantics")
        rec = {k: r0.get(k) for k in keys if r0.get(k) is not None}
        distinct = {k: sorted({str(r.get(k)) for r in rows}) for k in ("per_rank_batch", "seq_len", "model", "torch")}
        rec.update(extra)
        rec["distinct_values_across_runs"] = distinct
        frag["workload_identity"].append(dict(lane=lane, **rec))
        for k, v in rec.items():
            out.append(dict(row_type="workload_identity", platform=lane, metric=k, value=v))

    ident("Stampede3 H100", s3l, dict(
        harness="Benchmarking updated/rebuild/h100/h100_anchor_bench.py (identical to pvc_anchor_bench.py except device API)",
        timer="host perf_counter between rank-local device syncs; forward+loss+backward+optimizer; input generation excluded",
        throughput_definition="global_batch*seq_len / step time, per measured step on rank 0; run value = mean of steps",
        rank_unit="card (capsule topology.rank_semantics)",
        flags="P=1 is single device (no DDP wrapper); 8-rank run spans 2 nodes; legacy manifest omits NCCL_* env so "
              "the 2-node transport is not recorded (aggregate_l6r8.py pairs this lane with the host-staged ladder5gdr lane)"))
    ident("Rented H100 SXM (1 node)", r1, dict(
        harness="Benchmarking updated/tools/task207_mature_stack_anchor_bench.py (DeepSpeed engine)",
        timer="CUDA events around forward+loss+engine.backward+engine.step; torch profiler active in measured steps",
        throughput_definition="global_batch*seq_len / step time per measured step; run value = mean of steps",
        rank_unit="card",
        flags="MISMATCH vs Stampede3/PVC/LS6: DeepSpeed bf16 engine (bf16 weights, not autocast), gradient_clipping=1.0, "
              "ZeRO stage 0, allow_tf32, CUDA-event timer, profiler on, PyTorch 2.10.0, model label "
              "tiny_transformer_mature_stack_v1 (same 6/512/8/8192/mlp4 dimensions on the launcher command line), "
              "workload_hash differs from the Stampede3/PVC hash"))
    ident("Stampede3 PVC (native XCCL)", pvn, dict(
        harness="Benchmarking updated/rebuild/pvc/pvc_anchor_bench.py",
        timer="as Stampede3 H100 (xpu synchronize)",
        throughput_definition="as Stampede3 H100",
        rank_unit="tile: ZE_FLAT_DEVICE_HIERARCHY=FLAT enumerates 8 devices per node; capsule rank_semantics=tile",
        flags="rank = tile, not card; 8 ranks = 8 tiles on one node; tile-to-card mapping not recorded in these runs, "
              "so per-card values are not established; P=1 single device"))
    ident("Lonestar6 A100", ls6, dict(
        harness="BenchGuard lonestar6/scripts/p10_ls6_workload.py (same block structure; 27,312,128 parameters checked at run time)",
        timer="host perf_counter between rank-local device syncs; registered estimator = median of 30 measured steps",
        throughput_definition="global tokens per step / median step time",
        rank_unit="card",
        flags="baseline is 1 node = 3 ranks under DDP (not 1 GPU); 5 warmup + 30 measured steps vs 3 + 10 elsewhere; "
              "PyTorch 2.9.1; ladders scale by nodes (3/6/12/24 GPUs) so no rung matches 1, 4 or 8 ranks"))

    write_csv(os.path.join(ANALYSIS, "gpu_performance.csv"), out,
              first=["row_type", "platform", "comparison", "metric", "estimator", "ranks", "nodes", "rank_unit",
                     "value", "unit", "ci_low", "ci_high", "min", "max", "n_runs"])
    frag["runs"] = [{k: v for k, v in r.items()} for r in s3 + rent + pv + ls6]
    write_fragment("gpu_performance", frag, src)
    for c in frag["certificate_checks"]:
        print("check", c["certificate"], c["certified"], "recomputed", c.get("recomputed"))
    for m in matched:
        print("matched", m["comparison"], m["platform"], m["estimator"], round(m["value"]), m["n_runs"])


if __name__ == "__main__":
    main()
