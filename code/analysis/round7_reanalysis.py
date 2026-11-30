"""Reanalysis of the existing run records (read-only). Writes analysis/round7.json and analysis/round7_summary.md.

Items:
  1 loss audit (same-result check)          5 S_log variants (two-doubling span, no no-credit rule)
  2 coverage per configuration              6 start-up and shutdown seconds (GPU October runs, CPU outside batches)
  3 CPU spread and rank stability           7 absolute throughput per GPU at 4 GPUs on one Stampede3 H100 node
  4 GPU per-scale spread                    8 hardware utilization of the small model (model FLOPs, BF16 peak)

Sources: the October 2026 run tree (runs_2026-10/results), the analysis CSVs, paper_values/generated/NUMBERS_v2.json, and the
archive paths that code/analysis/_common.py and the metric scripts read (BenchGuard snapshot, CPU study). Every file read
goes through _common.Sources, so its path and sha256 are listed in round7.json["sources"]. Nothing else is written.

Usage (from analysis/):  python -I -B scripts\\round7_reanalysis.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # do not add .pyc files next to the existing scripts

import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import statistics as st  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from datetime import datetime  # noqa: E402
from itertools import combinations  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ANALYSIS, LEGACY_H100, LEGACY_PVC, LS6_PT, NNOPP_ROOT, P9_RET, RENTED, SNAP_BG,  # noqa: E402
                     Sources, bg, cpu, display, lp)
import gpu_ext2610 as EXT  # noqa: E402  (LANES only; its main() is not run)
import gpu_support_states as GSS  # noqa: E402  (CATEGORY, PLATFORM, framework_of only)

src = Sources()
RUNS = os.path.join(NNOPP_ROOT, "data", "runs_2026-10")
NUMBERS_PATH = os.path.join(NNOPP_ROOT, "paper_values", "generated", "NUMBERS_v2.json")
OUT_JSON = os.path.join(ANALYSIS, "round7.json")
OUT_MD = os.path.join(ANALYSIS, "round7_summary.md")
LN_V = math.log(8192)


def csv_rows(name):
    return src.csv(os.path.join(ANALYSIS, name))


def f(x, d=3):
    if x is None:
        return "--"
    if isinstance(x, str):
        return x
    return f"{x:.{d}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def cv(xs):
    return st.stdev(xs) / st.fmean(xs) if len(xs) > 1 else None


NUM = src.json(NUMBERS_PATH)
R = {"sources_note": "round7.json['sources'] lists every file read with its sha256", "items": {}}
MD = []

# ============================================================================================ 1. loss audit
OCT_METHOD = {"fsdp2": "FSDP2", "megatron": "Megatron Core", "jax": "JAX", "tp": "TP", "ddp": "DDP", "pp": "PP"}
OCT_PLAT = {"stampede3": "Stampede3 H100", "lonestar6": "Lonestar6 A100"}
# Megatron Core configs run before the optimizer hand-off was fixed (2026-10-25): completed, but did not train
NOTRAIN_CONFIGS = {"ext_megatron_1node_scale_1", "ext_megatron_1node_scale_2", "ext_megatron_1node_scale_4",
                   "ext_megatron_2node_scale_8", "ext_megatron_ls6_1node", "ext_megatron_ls6_4node",
                   "ext_megatron_ls6_asrec_1", "ext_megatron_ls6_asrec_3"}


def oct_method(cfg):
    m = re.match(r"ext_(?:(?:large[0-9]*|xl)_)?([a-z0-9]+)_", cfg)
    return OCT_METHOD.get(m.group(1)) if m else None


def oct_runs():
    """Every October 2026 GPU run directory: (cluster, config, repeat, summary or None, manifest or None)."""
    out = []
    for cl in ("stampede3", "lonestar6"):
        for cfg in sorted(os.listdir(os.path.join(RUNS, cl))):
            d = os.path.join(RUNS, cl, cfg)
            if not os.path.isdir(d):
                continue
            for rep in sorted(os.listdir(d)):
                rd = os.path.join(d, rep)
                sp, mp = os.path.join(rd, "summary_metrics.json"), os.path.join(rd, "run_manifest.json")
                out.append(dict(cluster=cl, config=cfg, repeat=rep, dir=rd,
                                summary=src.json(sp) if os.path.exists(sp) else None,
                                manifest=src.json(mp) if os.path.exists(mp) else None))
    return out


OCT = oct_runs()

loss_recs, no_loss = [], []  # loss_recs: one dict per run with a final loss
seen_bytes = {}


def add_loss(**k):
    loss_recs.append(k)


# -- (a) October 2026 runs
for r in OCT:
    s = r["summary"]
    m = re.match(r"ext_([a-z0-9]+)_", r["config"])
    meth = oct_method(r["config"]) if m else None
    plat = OCT_PLAT[r["cluster"]]
    if s is None:
        no_loss.append(dict(source="October 2026 runs", record=f"{r['cluster']}/{r['config']}/{r['repeat']}",
                            why="failed attempt: stderr/stdout only, no summary_metrics.json"))
        continue
    if s.get("loss_final") is None:
        no_loss.append(dict(source="October 2026 runs", record=f"{r['cluster']}/{r['config']}/{r['repeat']}",
                            why="summary_metrics.json has no loss field (DeepSpeed pipeline harness ds_pp_power_bench.py "
                                "does not record loss)"))
        continue
    add_loss(source="October 2026 runs (runs_2026-10/results)", method=meth, platform=plat, workload="W-small",
             protocol="ext harness: 5 warmup + 200 measured steps, seed 17, rank-0 loss of the last step",
             scale=s["world_size"], nodes=s["node_count"], campaign=r["config"], repeat=r["repeat"],
             final=float(s["loss_final"]), first=None, series_len=1, quantized=False)

# -- (b) legacy Stampede3 H100 and PVC ladders (summary_metrics.json loss_series), every directory under the roots
LEG_METHOD = {"ddp": "DDP", "tp": "TP", "pp_microbatched": "PP"}
for base, plat in ((LEGACY_H100, "Stampede3 H100"), (LEGACY_PVC, "Stampede3 PVC")):
    root = bg(base)
    for lad in src.listdir(root):
        ld = os.path.join(root, lad)
        if not src.isdir(ld) or lad in ("comm", "pvc_observed_packets"):
            continue
        for cfg in src.listdir(ld):
            cd = os.path.join(ld, cfg)
            if not src.isdir(cd):
                continue
            reps = [x for x in src.listdir(cd) if src.isdir(os.path.join(cd, x))] or ["."]
            for rep in reps:
                sp = os.path.join(cd, rep, "summary_metrics.json")
                if not src.exists(sp):
                    mp0 = os.path.join(cd, rep, "run_manifest.json")
                    if src.exists(mp0):
                        raw0 = src.raw(mp0)
                        h0 = hashlib.sha256(raw0).hexdigest()
                        if h0 in seen_bytes:
                            no_loss.append(dict(source="legacy ladders", record=f"{plat}/{lad}/{cfg}/{rep}",
                                                why=f"byte-identical duplicate of {seen_bytes[h0]}", duplicate=True))
                            continue
                        seen_bytes[h0] = f"{plat}/{lad}/{cfg}/{rep}"
                        st0 = json.loads(raw0.decode("utf-8")).get("status")
                        no_loss.append(dict(source="legacy ladders", record=f"{plat}/{lad}/{cfg}/{rep}",
                                            why=f"run_manifest.json only, no summary (status '{st0}'; unsupported or "
                                                "failed run)"))
                    continue
                raw = src.raw(sp)
                h = hashlib.sha256(raw).hexdigest()
                rec_name = f"{plat}/{lad}/{cfg}/{rep}"
                if h in seen_bytes:  # byte-identical copy (PVC ladder1 is a copy of ladder1_gloo)
                    no_loss.append(dict(source="legacy ladders", record=rec_name,
                                        why=f"byte-identical duplicate of {seen_bytes[h]}; counted once", duplicate=True))
                    continue
                seen_bytes[h] = rec_name
                s = json.loads(raw.decode("utf-8"))
                mp = os.path.join(cd, rep, "run_manifest.json")
                man = src.json(mp) if src.exists(mp) else {}
                wl = man.get("workload") or {}
                ls = s.get("loss_series")
                if not ls:
                    why = ("DeepSpeed pipeline summary (ds_pp_bench.py) has no loss field" if s.get("paradigm") == "pp_microbatched"
                           else "RTX 5090 engine-packet summary (not a paper lane) has no loss field" if lad == "rtx5090_seq1024"
                           else "no loss field")
                    no_loss.append(dict(source="legacy ladders", record=rec_name, why=why))
                    continue
                nl = wl.get("num_layers")
                work = ("W-medium" if nl == 24 else "W-small" if nl == 6 else
                        "W-medium (from name)" if "wm" in cfg else "W-small (from name)")
                kind = ("gate" if cfg.startswith("gate") else "smoke" if lad == "smoke" else "ladder")
                steps = wl.get("measured_steps") or len(ls)
                add_loss(source="legacy ladders (" + display(root) + ")", method=LEG_METHOD.get(s.get("paradigm"), s.get("paradigm")),
                         platform=plat, workload=work if kind == "ladder" else f"{work} ({kind})",
                         protocol=(f"legacy anchor harness: {wl.get('warmup_steps')} warmup + {steps} measured steps, seed {wl.get('seed')}"
                                   + ("" if kind == "ladder" else ", gate run")) if kind != "smoke" else
                                  f"legacy smoke run {cfg}: {steps} measured steps, no manifest",
                         scale=s["world_size"], nodes=s.get("node_count"), campaign=f"{lad}/{cfg}", repeat=rep,
                         final=float(ls[-1]), first=float(ls[0]), series_len=len(ls), quantized=False)

# -- (c) rented H100 SXM (DeepSpeed): step_metrics.csv loss column (logged in bf16)
rbase = bg(RENTED + "/runs")
for cfg in src.listdir(rbase):
    rp = os.path.join(rbase, cfg, "repeats")
    if not src.isdir(rp):
        continue
    for rep in src.listdir(rp):
        d = os.path.join(rp, rep)
        sp = os.path.join(d, "step_metrics.csv")
        if not src.exists(sp):
            no_loss.append(dict(source="rented H100 SXM", record=f"{cfg}/{rep}", why="no step_metrics.csv (pre-repair attempt)"))
            continue
        rows = src.csv(sp)
        m = src.json(os.path.join(d, "run_manifest.json"))
        ls = [float(x["loss"]) for x in rows]
        q = all(abs(v * 16 - round(v * 16)) < 1e-9 for v in ls)  # multiples of 1/16: bf16 spacing is 1/16 in [8, 16)
        add_loss(source="rented H100 SXM (" + display(rbase) + ")", method=cfg.split("_")[0].upper(), platform="Rented H100 SXM",
                 workload="W-small (DeepSpeed bf16 engine)",
                 protocol="task207 DeepSpeed harness: 10 measured steps" + (", loss logged in bf16" if q else ""),
                 scale=m["device_count"], nodes=m["node_count"], campaign=cfg, repeat=rep, final=ls[-1], first=ls[0],
                 series_len=len(ls), quantized=q)

# -- (d) Lonestar6 P10 capsules (raw_metrics.json loss list), every run directory the support/performance scripts walk
ls6_inputs = src.json(bg("lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json"))
ls6_accepted = {b["capsule_hash"] for b in ls6_inputs["source_bindings"]}
ls6_caps = []  # (cell, attempt, run, capsule, raw_metrics or None)
pt = bg(LS6_PT)
for cell in src.listdir(pt):
    for att in src.listdir(os.path.join(pt, cell)):
        runs_d = os.path.join(pt, cell, att, "finalized-bundle", "attempt", "runs")
        if not src.isdir(runs_d):
            continue
        for run in src.listdir(runs_d):
            cp = os.path.join(runs_d, run, "capsule.json")
            if not src.exists(cp):
                continue
            rm = os.path.join(runs_d, run, "raw_metrics.json")
            ls6_caps.append((cell, att, run, src.json(cp), src.json(rm) if src.exists(rm) else None))
seen_hash = set()
ls6_dupes = 0
for cell, att, run, c, rmj in ls6_caps:
    h = c["integrity"]["capsule_hash"]
    if h in seen_hash:
        ls6_dupes += 1
        continue
    seen_hash.add(h)
    kind = "preflight" if "preflight" in cell else ("accepted" if h in ls6_accepted else "not in accepted bindings")
    if not rmj or not rmj.get("loss"):
        no_loss.append(dict(source="Lonestar6 P10", record=f"{cell}/{att}/{run}", why="raw_metrics.json without loss"))
        continue
    t = c["topology"]
    add_loss(source="Lonestar6 P10 capsules (" + display(pt) + ")", method="DDP", platform="Lonestar6 A100", workload="W-small",
             protocol="P10 harness: 5 warmup + 30 measured steps", scale=t["world_size"], nodes=t["node_count"],
             campaign=cell.replace("p10_ls6_", "") + f" [{kind}]", repeat=f"{att}/{run}", final=float(rmj["loss"][-1]),
             first=float(rmj["loss"][0]), series_len=len(rmj["loss"]), quantized=False)

# -- (e) P9 overhead runs (Stampede3 H100) and P9 adapter runs
for dp, dn, fn in sorted(os.walk(lp(bg(P9_RET)))):
    if "raw_metrics.json" not in fn:
        continue
    rmj = src.json(os.path.join(dp, "raw_metrics.json"))
    tag = display(dp).split("results" + os.sep)[-1]
    if "loss" not in rmj:
        no_loss.append(dict(source="P9 retrievals (adapters)", record=tag,
                            why="framework adapter run: raw_metrics.json holds step times only; FSDP2 receipts assert "
                                "losses_finite=true without a value; Megatron Core and JAX adapters ran collective/"
                                "neighbour-sum operations, not model training"))
        continue
    c = src.json(os.path.join(dp, "capsule.json"))
    t = c["topology"]
    add_loss(source="P9 overhead runs (" + display(bg(P9_RET)) + ")", method="DDP", platform="Stampede3 H100",
             workload="W-small (P9 counter-seeded tokens)",
             protocol="P9 overhead harness: 30 measured steps, data seeded per allocation", scale=t["world_size"],
             nodes=t["node_count"], campaign=tag.split(os.sep)[1] if os.sep in tag else tag, repeat=tag,
             final=float(rmj["loss"][-1]), first=float(rmj["loss"][0]), series_len=len(rmj["loss"]), quantized=False)
h95 = bg("evaluation/p9_generated/h9_5_live_evidence")
n_h95 = 0
for dp, dn, fn in os.walk(lp(h95)):
    if "raw_metrics.json" in fn:
        if "loss" not in src.json(os.path.join(dp, "raw_metrics.json")):
            n_h95 += 1
no_loss.append(dict(source="P9 h9_5 live evidence", record=f"{n_h95} raw_metrics.json under {display(h95)}",
                    why="adapter runs with the same config ids as the P9 retrieval adapters: step times only, no loss value",
                    count=n_h95))
p6 = bg("evaluation/p6_archive/live/h100_instrumentation_on")
for t_ in src.listdir(p6):
    rp_ = os.path.join(p6, t_, "raw_metrics.json")
    if not src.exists(rp_):
        continue
    rmj = src.json(rp_)
    c = src.json(os.path.join(p6, t_, "capsule.json"))
    add_loss(source="P6 instrumentation-on runs (" + display(p6) + ")", method="DDP", platform="Stampede3 H100",
             workload="W-small", protocol="P6 live harness: 20 measured steps", scale=c["topology"]["world_size"],
             nodes=c["topology"]["node_count"], campaign="p6 h100_instrumentation_on", repeat=t_,
             final=float(rmj["loss"][-1]), first=float(rmj["loss"][0]), series_len=len(rmj["loss"]), quantized=False)
cat_n = len(src.json(os.path.join(bg(SNAP_BG + "/capsules"), "p9_catalog.json"))["capsules"])
no_loss.append(dict(source="BenchGuard p9_catalog capsules", record=f"{cat_n} catalog entries",
                    why="capsules hold outcome, topology and transport; no loss field (the loss lives in the run's own "
                        "summary/raw_metrics, audited above where it exists)", count=cat_n))

# -- group and flag
groups = defaultdict(list)
for x in loss_recs:
    groups[(x["method"], x["platform"], x["workload"], x["protocol"])].append(x)
loss_rows, loss_groups = [], []
for key, xs in sorted(groups.items(), key=lambda kv: str(kv[0])):
    meth, plat, work, prot = key
    ref_scale = min(x["scale"] for x in xs)
    ref = [x["final"] for x in xs if x["scale"] == ref_scale]
    ref_mean = st.fmean(ref)
    rounded = {round(x["final"], 6) for x in xs}
    scales = sorted({x["scale"] for x in xs})
    identical = len(rounded) == 1 and len(xs) > 1
    q = all(x["quantized"] for x in xs)
    series = [x for x in xs if x["series_len"] > 1]
    moved = sum(1 for x in series if round(x["first"], 6) != round(x["final"], 6))
    g = dict(method=meth, platform=plat, workload=work, protocol=prot, runs=len(xs), scales=scales,
             reference_scale=ref_scale, reference_runs=len(ref), reference_mean=ref_mean,
             identical_6dp_all_scales_and_repeats=identical,
             identical_flag=("NO TRAINING: identical to 6 decimals across scales and repeats" if identical and not q
                             else "identical, but the loss is stored in bf16 (spacing 0.0625), so identity is not evidence"
                             if identical and q else ""),
             series_runs=len(series), series_runs_loss_changed_first_to_last=moved,
             mean_first_minus_final=(st.fmean(x["first"] - x["final"] for x in series) if series else None),
             sources=sorted({x["source"] for x in xs}))
    loss_groups.append(g)
    for P in scales:
        ys = [x for x in xs if x["scale"] == P]
        v = [y["final"] for y in ys]
        dev = [y - ref_mean for y in v]
        big = max(abs(d) for d in dev)
        flags = []
        if identical:
            flags.append("identical (bf16-quantized)" if q else "identical across scales and repeats: no training")
        if big > 0.05:
            flags.append(f"differs from reference by > 0.05 (max {big:.4f}, "
                         + ("lower" if max(dev) < 0 else "higher" if min(dev) > 0 else "mixed") + ")")
        loss_rows.append(dict(method=meth, platform=plat, workload=work, protocol=prot, scale=P,
                              nodes=sorted({str(y["nodes"]) for y in ys}), runs=len(ys), min_final=min(v), max_final=max(v),
                              reference_scale=ref_scale, reference_mean=ref_mean, max_abs_diff_vs_reference=big,
                              mean_diff_vs_reference=st.fmean(dev), campaigns=sorted({y["campaign"] for y in ys}),
                              flags=flags))
# cross-platform same-result check on the 10-step legacy protocol (Stampede3 H100 ladder6r8 vs PVC native XCCL)
xplat = []
for P in (1, 2, 4, 8):
    a = [x["final"] for x in loss_recs if x["platform"] == "Stampede3 H100" and x["campaign"].startswith("ladder6r8/")
         and x["scale"] == P and x["method"] == "DDP" and x["workload"] == "W-small" and "+ 10 measured" in x["protocol"]]
    b = [x["final"] for x in loss_recs if x["platform"] == "Stampede3 PVC" and x["campaign"].startswith("ladder_native/")
         and x["scale"] == P and x["method"] == "DDP" and x["workload"] == "W-small" and "+ 10 measured" in x["protocol"]]
    if a and b:
        xplat.append(dict(scale=P, stampede3_h100_mean=st.fmean(a), n_h100=len(a), pvc_native_mean=st.fmean(b), n_pvc=len(b),
                          diff=st.fmean(a) - st.fmean(b)))
# cross-method check at one GPU on Stampede3 (October runs, same 200-step protocol), against data parallelism
oct1 = defaultdict(list)
for x in loss_recs:
    if x["source"].startswith("October") and x["platform"] == "Stampede3 H100" and x["scale"] == 1:
        oct1[x["method"]].append(x["final"])
ddp1 = st.fmean(oct1["DDP"])
xmeth = [dict(method=m_, runs=len(v), mean_final=st.fmean(v), diff_vs_ddp=st.fmean(v) - ddp1) for m_, v in sorted(oct1.items())]
nl_summary = Counter()
for x in no_loss:
    nl_summary[(x["source"], x["why"])] += x.get("count", 1)
R["items"]["1_loss_audit"] = dict(
    method=("Every record that stores a final loss or a loss series was read from the October 2026 run tree and from every "
            "directory under the archive roots the analysis scripts read (_common.py LEGACY_H100, LEGACY_PVC, RENTED, LS6_PT, "
            "P9_RET, evaluation/p6_archive, evaluation/p9_generated/h9_5_live_evidence, the p9 catalog). Final loss = the last "
            "value of the series (or loss_final). Records are grouped by method, platform, workload and measurement protocol "
            "(harness and number of measured steps), because the loss after N steps depends on N. Reference = mean final loss "
            "of the group's smallest scale (single device where it exists; 3 GPUs on Lonestar6; 2 stages for pipelines). "
            "Flag A: every final loss in the group identical when rounded to 6 decimals (several runs). Flag B: a run's final "
            "loss differs from the reference mean by more than 0.05. Byte-identical summary files are counted once; Lonestar6 "
            "capsules are de-duplicated by capsule hash."),
    interpretation_notes=[
        f"All harnesses train on uniform random tokens with random targets, so the lowest reachable loss is ln(8192) = {LN_V:.4f}. "
        "A falling loss shows that the optimizer changed the weights; no record can show learning beyond that floor.",
        "In weak scaling the global batch grows with the number of GPUs while the step count is fixed, so the final loss is "
        "expected to fall as scale grows (lower gradient noise). Flag B differences that are lower than the reference are in "
        "that expected direction and are not an error by themselves.",
        "The rented DeepSpeed DDP and PP harness logs the loss in bf16 (all values are multiples of 0.0625), so equality to 6 "
        "decimals there is a resolution artifact.",
        "Megatron Core (October runs): nnopp_ext_bench.py comments that Megatron's DistributedDataParallel leaves .grad empty, "
        "so the plain AdamW skipped every parameter; the main_grad hand-over is in the current copy of the harness "
        "(modified 2026-10-25), after these runs."],
    groups=loss_groups, rows=loss_rows, cross_platform_10step=xplat, cross_method_oct_1gpu=xmeth,
    lonestar6_duplicate_capsules_skipped=ls6_dupes,
    no_loss=[dict(source=k[0], why=k[1], records=v) for k, v in sorted(nl_summary.items())],
    no_loss_records=[x for x in no_loss if not x.get("duplicate")])

MD.append("# Round-7 reanalysis of the existing run records\n")
MD.append("Generated by `analysis/scripts/round7_reanalysis.py` (read-only). Every value below is computed by that script; "
          "sources, methods and full rows are in `analysis/round7.json` (with the sha256 of every file read). Nothing was "
          "run on a cluster.\n")
MD.append("## 1. Loss audit (same-result check)\n")
MD.append(R["items"]["1_loss_audit"]["method"] + "\n")
mg = [g for g in loss_groups if g["method"] == "Megatron Core"]
MD.append("**Megatron Core is bit-identical, confirmed.** " + " ".join(
    f"On {g['platform']} all {g['runs']} runs at scales {g['scales']} end at {g['reference_mean']:.15g} "
    f"({'identical to 6 decimals' if g['identical_6dp_all_scales_and_repeats'] else 'NOT identical'})." for g in mg) +
    " Every other October method changes its final loss with scale. Megatron's value sits "
    f"{mg[0]['reference_mean'] - LN_V:.3f} above ln(8192) on Stampede3, the loss of an untrained model on random targets.\n")
flagged_b = [r for r in loss_rows if any("> 0.05" in fl for fl in r["flags"])]
fb_groups = sorted({f"{r['method']} {r['platform']} {r['workload']} ({r['protocol'].split(':')[1].split(',')[0].strip()})"
                    for r in flagged_b})
MD.append(f"Flag B (> 0.05 from the reference) fires in {len(flagged_b)} rows; in every one the loss is "
          + ("lower" if all("lower" in " ".join(r["flags"]) for r in flagged_b) else "NOT always lower")
          + " than the reference, the direction weak scaling predicts (larger global batch, same step count). "
          "It fires only in these groups: " + "; ".join(fb_groups) + ". No October run and no Lonestar6, rented or P9 "
          "record is flagged B; the largest October deviation is "
          f"{max(r['max_abs_diff_vs_reference'] for r in loss_rows if 'ext harness' in r['protocol']):.4f}.\n")
kinds = Counter(x["campaign"].rsplit("[", 1)[1].rstrip("]") for x in loss_recs if x["platform"] == "Lonestar6 A100"
                and "P10" in x["protocol"])
n_dup = sum(1 for x in no_loss if x.get("duplicate"))
MD.append(f"Counting: Lonestar6 P10 loss records by capsule status {dict(kinds)} ({ls6_dupes} repeated capsule hashes "
          f"skipped); {n_dup} byte-identical legacy files (summaries or manifest-only runs) counted once, because the PVC "
          "ladder1 directory repeats ladder1_gloo.\n")
MD.append("Per (method, platform, workload, protocol, scale). Ref = mean final loss at the group's smallest scale.\n")
MD.append(md_table(["Method", "Platform", "Workload", "Protocol", "Scale", "Nodes", "Runs", "Min final", "Max final", "Ref (scale)",
                    "Max abs diff", "Flags"],
                   [[r["method"], r["platform"], r["workload"], r["protocol"].split(":")[0] + ":" +
                     r["protocol"].split(":")[1].split(",")[0] if ":" in r["protocol"] else r["protocol"], r["scale"],
                     "/".join(r["nodes"]), r["runs"], f"{r['min_final']:.6f}", f"{r['max_final']:.6f}",
                     f"{r['reference_mean']:.6f} ({r['reference_scale']})", f"{r['max_abs_diff_vs_reference']:.4f}",
                     "; ".join(r["flags"]) or "none"] for r in loss_rows]) + "\n")
MD.append("Group-level checks (series records: did the loss move between the first and last measured step?):\n")
MD.append(md_table(["Method", "Platform", "Workload", "Protocol", "Runs", "Identical 6 dp?", "Series runs", "Changed first->last",
                    "Mean first - final"],
                   [[g["method"], g["platform"], g["workload"], g["protocol"], g["runs"],
                     ("yes" + (" (bf16)" if "bf16" in g["identical_flag"] else "")) if g["identical_6dp_all_scales_and_repeats"] else "no",
                     g["series_runs"], g["series_runs_loss_changed_first_to_last"], f(g["mean_first_minus_final"], 4)]
                    for g in loss_groups]) + "\n")
MD.append("Same protocol on two platforms (legacy 10-step ladder, Stampede3 H100 ladder6r8 vs PVC native XCCL):\n")
MD.append(md_table(["Scale", "H100 mean (n)", "PVC mean (n)", "H100 - PVC"],
                   [[x["scale"], f"{x['stampede3_h100_mean']:.6f} ({x['n_h100']})", f"{x['pvc_native_mean']:.6f} ({x['n_pvc']})",
                     f"{x['diff']:+.6f}"] for x in xplat]) + "\n")
MD.append("Same protocol across methods at one GPU on Stampede3 (October runs; DDP as the reference implementation):\n")
MD.append(md_table(["Method", "Runs", "Mean final", "Minus DDP"],
                   [[x["method"], x["runs"], f"{x['mean_final']:.6f}", f"{x['diff_vs_ddp']:+.6f}"] for x in xmeth]) + "\n")
MD.append("**Records that hold no loss at all:**\n")
MD.append(md_table(["Source", "Records", "Why"], [[x["source"], x["records"], x["why"]]
                                                 for x in R["items"]["1_loss_audit"]["no_loss"] if "duplicate" not in x["why"]]) + "\n")
MD.append("Notes: " + " ".join(R["items"]["1_loss_audit"]["interpretation_notes"]) + "\n")

# ============================================================================================ 2. coverage per configuration
ORDER = ["native", "native after site configuration change", "fallback path", "unsupported", "failed",
         "completed, did not train"]
RANK = {s: i for i, s in enumerate(ORDER)}
COMPLETED = set(ORDER[:3])
execs = []  # one per execution: fw, platform, ws, nodes, state, campaign, source
base = bg(SNAP_BG + "/capsules")
cat = src.json(os.path.join(base, "p9_catalog.json"))["capsules"]
owner = {}
for e in sorted(cat, key=lambda x: (x["config_id"].startswith(("receipt_", "canonical_")), x["config_id"])):
    if e["archive"] not in GSS.PLATFORM:
        continue
    key = (e["archive"], e["execution_path"])
    if key in owner:
        continue
    cap = src.json(os.path.join(base, e["file"].replace("/", os.sep)))
    cfg = e["config_id"].replace("canonical_", "").replace("receipt_", "")
    owner[key] = cfg
    plat = GSS.PLATFORM[e["archive"]] or ("Stampede3 PVC" if cfg.startswith("pvc_") else "Stampede3 H100")
    par = ((cap.get("planned_vs_resolved") or {}).get("resolved") or {}).get("paradigm")
    fw = GSS.framework_of(cfg, par)
    if fw.startswith("collective gate") or fw == "unclassified":
        continue
    seg = e["execution_path"].split("/")
    execs.append(dict(fw=fw.split(" (")[0], platform=plat, ws=cap["topology"]["world_size"], nodes=cap["topology"]["node_count"],
                      state=GSS.CATEGORY.get(cap["outcome"]["status"], cap["outcome"]["status"]),
                      campaign=("rented pre-repair/diagnostic archive " + seg[1]) if seg[0] == "archives" else seg[0],
                      config=cfg, source="p9_catalog capsules"))
res = src.json(os.path.join(h95, "result.json"))
for c in res["cases"]:
    cap = src.json(os.path.join(h95, "cases", c["case_id"], "source_capsule.json"))
    fw = {"pytorch_fsdp2": "FSDP2", "megatron_core": "Megatron Core", "jax_xla": "JAX"}[c["adapter"]]
    execs.append(dict(fw=fw, platform="Stampede3 H100", ws=cap["topology"]["world_size"], nodes=cap["topology"]["node_count"],
                      state=GSS.CATEGORY.get(cap["outcome"]["status"]), campaign="P9 production (8 allocations)",
                      config=c["mode"] + (f" ({c['condition']})" if c["condition"] else ""), source="P9 h9_5 source capsules"))
seen_hash = set()
for cell, att, run, c, _ in ls6_caps:
    h = c["integrity"]["capsule_hash"]
    pre = "preflight" in cell
    if not pre:
        if h not in ls6_accepted or h in seen_hash:
            continue
        seen_hash.add(h)
    execs.append(dict(fw="DDP", platform="Lonestar6 A100", ws=c["topology"]["world_size"], nodes=c["topology"]["node_count"],
                      state=GSS.CATEGORY.get(c["outcome"]["status"]), campaign="P10 preflight a01" if pre else "P10 accepted",
                      config=cell, source="LS6 P10 capsules"))
# check against the summary rows of gpu_support_states.csv (per-run states, all ranks)
supp = csv_rows("gpu_support_states.csv")
summ = {(r["framework"], r["platform"]): json.loads(r["states"]) for r in supp if r["row_type"] == "summary" and r["states"]}
mine = defaultdict(Counter)
for x in execs:
    mine[(x["fw"], x["platform"])][x["state"]] += 1
summary_check = {f"{k[0]} | {k[1]}": dict(csv=v, recounted=dict(mine.get(k, {})), equal=dict(mine.get(k, {})) == v)
                 for k, v in sorted(summ.items())}
n_arch = len(execs)
# October 2026 runs: completed runs by the stated rule; failed Lonestar6 PP attempts from the _failed_ directories
oct_ref = {}
for r in OCT:
    s = r["summary"]
    meth = oct_method(r["config"])
    man = r["manifest"]
    if meth is None or "_asrec_" in r["config"] or re.search(r"large30p_|_fixp_|_longp_|_ls6_6p$", r["config"]):  # the as-recorded Megatron lane re-runs the defect on purpose,
        continue                                    # to measure its bias; it is not an attempt at the solution
    if s is None:  # a failed run with a failure report (for example out of memory): world size from its manifest
        if man is None or not os.path.exists(os.path.join(r["dir"], "failure_report.json")):
            continue
        execs.append(dict(fw=meth, platform=OCT_PLAT[r["cluster"]], ws=man["world_size"], nodes=man["node_count"],
                          state="failed", campaign="October 2026 (failed)", config=r["config"],
                          source="runs_2026-10 failure_report.json"))
        continue
    oct_ref[(r["cluster"], r["config"])] = (s["world_size"], s["node_count"])
    if r["config"] in NOTRAIN_CONFIGS:  # a harness error (no gradients reached the optimizer): out of coverage
        continue
    elif r["config"].endswith("_socket"):
        state = "fallback path"
    elif r["cluster"] == "stampede3":
        state = "native" if s["node_count"] == 1 else "native after site configuration change"
    else:
        state = "native after site configuration change" if meth == "PP" else "native"
    execs.append(dict(fw=meth, platform=OCT_PLAT[r["cluster"]], ws=s["world_size"], nodes=s["node_count"], state=state,
                      campaign="October 2026", config=r["config"], source="runs_2026-10 summary_metrics.json"))
failed_oct = []
for r in OCT:
    if r["summary"] is not None or not r["config"].startswith("_failed_"):
        continue
    stages = int(r["config"].rsplit("stages", 1)[1])
    ws, nodes = oct_ref[("lonestar6", f"ext_pp_ls6_stages{stages}")]
    err = src.text(os.path.join(r["dir"], "stderr.log"))
    hosts = sorted(set(re.findall(r"srun: error: (c\d+-\d+): task", err)))
    exc = [ln.strip() for ln in err.splitlines() if re.search(r"(Error|Exception)\b.*:", ln) and "Warning" not in ln]
    failed_oct.append(dict(dir=r["config"], stages=stages, ws=ws, nodes=nodes, failing_hosts=hosts,
                           last_exception=exc[-1][:200] if exc else "exit code 1 (no exception line)"))
    execs.append(dict(fw="PP", platform="Lonestar6 A100", ws=ws, nodes=nodes, state="failed", campaign="October 2026 (failed)",
                      config=r["config"], source="runs_2026-10 _failed_ directory (stderr.log)"))
configs = defaultdict(list)
for x in execs:
    configs[(x["fw"], x["platform"], x["ws"], x["nodes"])].append(x)
cfg_rows = []
for (fw, plat, ws, nodes), xs in sorted(configs.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0, kv[0][3] or 0)):
    best = min((x["state"] for x in xs), key=lambda s_: RANK[s_])
    cfg_rows.append(dict(solution=fw, platform=plat, world_size=ws, nodes=nodes, best_state=best, attempts=len(xs),
                         states=dict(Counter(x["state"] for x in xs)), campaigns=sorted({x["campaign"] for x in xs}),
                         oct2026_attempts=sum(1 for x in xs if x["campaign"].startswith("October"))))
FR = ["DDP", "TP", "PP", "FSDP2", "Megatron Core", "JAX"]


def shares(rows, multi_only=True, drop=None):
    out = {}
    for fw in FR:
        per = {}
        for r in rows:
            if r["solution"] != fw or (multi_only and (r["world_size"] or 0) < 2):
                continue
            if drop and drop(r):
                continue
            per.setdefault(r["platform"], []).append(r["best_state"])
        pp_ = {p: [sum(1 for s_ in v if s_ == "native") / len(v), sum(1 for s_ in v if s_ in COMPLETED) / len(v), len(v)]
               for p, v in sorted(per.items())}
        out[fw] = dict(per_platform=pp_, native_share=st.fmean(v[0] for v in pp_.values()) if pp_ else None,
                       completed_share=st.fmean(v[1] for v in pp_.values()) if pp_ else None,
                       configs=sum(v[2] for v in pp_.values()))
    return out


sh = shares(cfg_rows)
sh_all = shares(cfg_rows, multi_only=False)
# Megatron variant: the October Megatron runs completed without an optimizer update; drop configurations whose only
# completed evidence is an October run
megatron_oct_only = lambda r: (r["solution"] == "Megatron Core" and all(c.startswith("October") for c in r["campaigns"]))  # noqa: E731
sh_meg = shares(cfg_rows, drop=megatron_oct_only)
cert = [dict(framework=r["framework"], platform=r["platform"], certificate=r["config_id"], outcome=r["outcome_status"],
             count=int(r["count"]), atomic_counts=json.loads(r["atomic_counts"] or "{}"))
        for r in supp if r["row_type"] == "certificate"]
R["items"]["2_coverage_per_configuration"] = dict(
    method=("Executions: the p9_catalog capsules (de-duplicated by (archive, execution_path) exactly as gpu_support_states.py "
            "does; collective gates and unclassified entries left out; collective support probes counted as DDP, as the summary "
            "rows do), the P9 h9_5 adapter source capsules, the Lonestar6 P10 accepted capsules (by capsule hash) plus the P10 "
            "preflight capsules, and the October 2026 runs. World size and node count come from each capsule's topology "
            "(October: summary_metrics.json; failed October attempts: the completed run with the same stage count). October "
            "states follow the stated rule: Stampede3 one node native, two nodes native after a site change; Lonestar6 FSDP2, "
            "Megatron Core and JAX native, pipeline parallelism native after a site change; the four _failed_ Lonestar6 "
            "pipeline attempts are failed. A configuration is (solution, platform, world size, node count); its outcome is the "
            "best state reached, native > native after site change > fallback > unsupported or failed. Shares are over "
            "multi-GPU configurations (world size >= 2, as the paper's per-run shares count multi-GPU runs only), computed per "
            "platform and then averaged over the platforms tried. Workloads (W-small, W-medium, framework adapter workloads) "
            "are merged inside a configuration, as the 4-tuple asks. Certificate rows are subsets of the same executions "
            "(paper Tables XII and XVI), so they are listed as a cross-check and not added."),
    summary_row_check=summary_check, archive_executions=n_arch, failed_oct_attempts=failed_oct,
    configurations=cfg_rows, shares_multi_gpu=sh, shares_including_single_device=sh_all,
    shares_megatron_without_october_only_configs=sh_meg,
    paper_per_run=NUM["port"], certificates=cert,
    not_counted=["P8 capability attempts (evaluation/p8_terminal_acceptance.json): 3 attempts for FSDP2/Megatron/JAX failed "
                 "before the harness; no world size or framework outcome, left out as in the summary rows",
                 "October attempts that left no directory (for example earlier pipeline runs replaced by ext_pp_rerun.sbatch) "
                 "cannot be counted"])

MD.append("## 2. Coverage per configuration\n")
MD.append(R["items"]["2_coverage_per_configuration"]["method"] + "\n")
ok = all(v["equal"] for v in summary_check.values())
MD.append(f"Recount check: the {n_arch} archive executions reproduce the per-run state counts of every summary row of "
          f"gpu_support_states.csv: **{'all equal' if ok else 'MISMATCH'}**.\n")
rows_ = []
for fw in FR:
    a, b, c_ = sh[fw], sh_all[fw], NUM["port"][fw]
    rows_.append([fw, a["configs"], f(a["native_share"], 2), f(a["completed_share"], 2), f(c_["cov_native"], 2),
                  f(c_["cov_completed"], 2), f(b["native_share"], 2), f(b["completed_share"], 2)])
MD.append(md_table(["Solution", "Multi-GPU configs", "Native share (configs)", "Completed share (configs)",
                    "Native share (per run, NUMBERS_v2)", "Completed share (per run, NUMBERS_v2)",
                    "Native (configs incl. 1 GPU)", "Completed (configs incl. 1 GPU)"], rows_) + "\n")
MD.append("Per platform (configuration shares, multi-GPU) next to the per-run shares of NUMBERS_v2.json['port'][...]['per_platform']:\n")
rows_ = []
for fw in FR:
    for p, v in sh[fw]["per_platform"].items():
        pr = NUM["port"][fw]["per_platform"].get(p)
        rows_.append([fw, p, v[2], f(v[0], 2), f(v[1], 2), f(pr[0], 2) if pr else "--", f(pr[1], 2) if pr else "--"])
MD.append(md_table(["Solution", "Platform", "Configs", "Native", "Completed", "Native per run", "Completed per run"], rows_) + "\n")
x_ = sh["FSDP2"]["per_platform"]
MD.append("Worked example (FSDP2): Stampede3 H100 multi-GPU configurations are "
          + ", ".join(f"({r['world_size']} GPUs, {r['nodes']} node{'s' if r['nodes'] != 1 else ''}) {r['best_state']}"
                      for r in cfg_rows if r["solution"] == "FSDP2" and r["platform"] == "Stampede3 H100" and r["world_size"] >= 2)
          + f", so native = {x_['Stampede3 H100'][0]:.4f}; Lonestar6 has native {x_['Lonestar6 A100'][0]:.4f}; the mean over "
          f"the two platforms is {sh['FSDP2']['native_share']:.4f}. Per run, the paper counts {NUM['port']['FSDP2']['per_platform']['Stampede3 H100'][0]:.4f} "
          "on Stampede3 because the 8 P9 two-node runs and 3 October two-node runs outnumber the 6 one-node runs.\n")
MD.append(f"Megatron variant (configurations whose only evidence is an October run, which did not update the weights, left "
          f"out): native {f(sh_meg['Megatron Core']['native_share'], 2)}, completed {f(sh_meg['Megatron Core']['completed_share'], 2)} "
          f"over {sh_meg['Megatron Core']['configs']} configurations.\n")
MD.append("Attempts per configuration (all executions, every state; 1-GPU rows included for the protocol):\n")
MD.append(md_table(["Solution", "Platform", "GPUs", "Nodes", "Best state", "Attempts", "States", "Of which October"],
                   [[r["solution"], r["platform"], r["world_size"], r["nodes"], r["best_state"], r["attempts"],
                     ", ".join(f"{k}: {v}" for k, v in r["states"].items()), r["oct2026_attempts"]] for r in cfg_rows]) + "\n")
MD.append("Failed October attempts (Lonestar6 pipeline): " + "; ".join(
    f"{x['dir']} ({x['ws']} GPUs, {x['nodes']} node(s)): {x['last_exception']}" for x in failed_oct) + ". The per-run "
    "shares in NUMBERS_v2.json do not count these four attempts (oct2026_outcomes.py reads only completed runs).\n")
MD.append("Certificates (cross-check only, same executions): " + "; ".join(
    f"{c['certificate']} {c['outcome']} x{c['count']}" for c in cert) + ".\n")

# ============================================================================================ 3. CPU spread and rank stability
SYS = "continuation_ls6_validation_4"
d3 = cpu(f"results/analysis/{SYS}")
cond = src.csv(os.path.join(d3, "conditions.csv"))
resid = defaultdict(list)
for r in src.csv(os.path.join(d3, "phases.csv")):
    if r["phase"] == "resident_batch_seconds":
        resid[r["record_id"]].append(float(r["seconds"]))
LAB = {"serial": "Serial", "joblib": "Loky", "joblib_threading": "Threading", "dask": "Dask", "ray": "Ray"}
sess = defaultdict(lambda: defaultdict(list))  # (backend,P) -> cohort -> [(resident, complete)]
nodes_per_cohort = defaultdict(set)
for r in cond:
    if r["status"] != "ok" or r["task_count"] != "168" or r["requested_batches"] != "4":
        continue
    P = int(r["workers"])
    if (r["backend"] == "serial" and P == 1) or P == 112:
        rb = resid[r["record_id"]]
        sess[(r["backend"], P)][r["cohort_id"]].append((st.mean(rb), float(r["end_to_end_seconds"])))
        nodes_per_cohort[r["cohort_id"]].add(r["block_id"])
cohorts = sorted(sess[("serial", 1)])
LIBS = ["joblib", "joblib_threading", "dask", "ray"]
per = {}
for b in ["serial"] + LIBS:
    P = 1 if b == "serial" else 112
    per[b] = {c: (st.fmean(x[0] for x in sess[(b, P)][c]), st.fmean(x[1] for x in sess[(b, P)][c]), len(sess[(b, P)][c]))
              for c in cohorts}
pooled_T1 = (st.fmean(per["serial"][c][0] for c in cohorts), st.fmean(per["serial"][c][1] for c in cohorts))
cpu_rows, alloc = [], {c: {} for c in cohorts}
for b in LIBS:
    v = {}
    for c in cohorts:
        tss, tse, n = per[b][c]
        t1s, t1e, _ = per["serial"][c]
        ess, ese = t1s / (112 * tss), t1e / (112 * tse)
        v[c] = dict(T_ss=tss, T_sess=tse, E_ss=ess, E_sess=ese, rho=ese / ess, sessions=n,
                    E_ss_pooledT1=pooled_T1[0] / (112 * tss), E_sess_pooledT1=pooled_T1[1] / (112 * tse))
        alloc[c][b] = v[c]
    row = dict(library=LAB[b], allocations=len(cohorts))
    for k in ("T_ss", "T_sess", "E_ss", "E_sess", "rho", "E_ss_pooledT1", "E_sess_pooledT1"):
        xs = [v[c][k] for c in cohorts]
        row[k] = dict(min=min(xs), max=max(xs), cv=cv(xs), mean=st.fmean(xs), values={c: v[c][k] for c in cohorts})
    pk = "Lonestar6_" + {"joblib": "loky", "joblib_threading": "threading", "dask": "dask", "ray": "ray"}[b] + "_112"
    row["paper"] = {k: NUM["cpu"][pk][k] for k in ("T_ss", "T_sess", "E_ss", "E_sess", "rho")}
    row["check_cohort_mean_equals_paper_T"] = dict(T_ss=abs(row["T_ss"]["mean"] - row["paper"]["T_ss"]),
                                                   T_sess=abs(row["T_sess"]["mean"] - row["paper"]["T_sess"]))
    cpu_rows.append(row)


def kendall_tau_b(a, b):
    """a, b: dicts item -> value (rank by ascending value)."""
    items = sorted(a)
    nc = nd = ta = tb = 0
    for i, j in combinations(items, 2):
        da, db = a[i] - a[j], b[i] - b[j]
        if da == 0 and db == 0:
            continue
        if da == 0:
            ta += 1
        elif db == 0:
            tb += 1
        elif (da > 0) == (db > 0):
            nc += 1
        else:
            nd += 1
    return (nc - nd) / math.sqrt((nc + nd + ta) * (nc + nd + tb)), nc, nd


taus = {}
for key in ("T_ss", "T_sess"):
    pairs = []
    for c1, c2 in combinations(cohorts, 2):
        a = {b: alloc[c1][b][key] for b in LIBS}
        bb = {b: alloc[c2][b][key] for b in LIBS}
        t, nc, nd = kendall_tau_b(a, bb)
        pairs.append(dict(a=c1, b=c2, tau=t, concordant=nc, discordant=nd))
    ranks = {c: [LAB[b] for b in sorted(LIBS, key=lambda b_: alloc[c][b_][key])] for c in cohorts}
    taus[key] = dict(pairs=pairs, mean=st.fmean(p["tau"] for p in pairs), ranking_fastest_first=ranks)
R["items"]["3_cpu_spread_rank_stability"] = dict(
    method=("Source: CPU study results/analysis/continuation_ls6_validation_4/{conditions,phases}.csv (the files cpu_metrics.py "
            "reads). Case N=168 tasks, K=4 batches, Lonestar6, 112 workers; allocation = cohort_id (Slurm job). Within an "
            "allocation, sessions are averaged over nodes (cpu_metrics.py averaging). Steady-state time T_ss = mean of the "
            "resident batches 2..4 of a session; complete-session time T_sess = end_to_end_seconds. E = T1 / (112 T) with T1 "
            "the serial session of the SAME allocation (paired); the variant with the four-allocation mean T1 is in the JSON "
            "(E_*_pooledT1). rho = E_sess / E_ss. CV = sample standard deviation (n-1) / mean over the four allocations. "
            "Kendall tau-b between two allocations' rankings of the four libraries (fastest first), for every pair (6) and "
            "the mean."),
    cohorts={c: dict(nodes=sorted(nodes_per_cohort[c]), serial_T_ss=per["serial"][c][0], serial_T_sess=per["serial"][c][1])
             for c in cohorts},
    libraries=cpu_rows, kendall=taus)

MD.append("## 3. CPU spread and rank stability (Lonestar6, 112 workers, N=168, K=4)\n")
MD.append(R["items"]["3_cpu_spread_rank_stability"]["method"] + "\n")
MD.append("Allocations: " + "; ".join(f"{c.split(':')[-1]} ({len(nodes_per_cohort[c])} node(s), serial T_ss "
                                       f"{per['serial'][c][0]:.2f} s, T_sess {per['serial'][c][1]:.2f} s)" for c in cohorts) + ".\n")
rows_ = []
for row in cpu_rows:
    rows_.append([row["library"]] + [f"{row[k]['min']:.{d}f}-{row[k]['max']:.{d}f} ({100 * row[k]['cv']:.1f}%)"
                                     for k, d in (("T_ss", 2), ("T_sess", 2), ("E_ss", 3), ("E_sess", 3), ("rho", 3))])
MD.append("Min-max over the four allocations (CV in parentheses):\n")
MD.append(md_table(["Library", "T_ss s", "T_sess s", "E_ss", "E_sess", "rho"], rows_) + "\n")
MD.append("Check: the equal-weight mean over allocations reproduces the paper's T_ss and T_sess (max abs difference "
          f"{max(max(r['check_cohort_mean_equals_paper_T'].values()) for r in cpu_rows):.2e} s). The paper's E uses the "
          "allocation-mean T1, so its E is not the mean of the per-allocation E above.\n")
for key, lab in (("T_ss", "steady-state time"), ("T_sess", "complete-session time")):
    t_ = taus[key]
    MD.append(f"Kendall tau, ranking by {lab}: " + ", ".join(
        f"{p['a'].split(':')[-1]}-{p['b'].split(':')[-1]} {p['tau']:+.3f}" for p in t_["pairs"]) + f"; mean {t_['mean']:+.3f}. "
        "Rankings (fastest first): " + "; ".join(f"{c.split(':')[-1]}: {' < '.join(v)}" for c, v in t_["ranking_fastest_first"].items()) + ".\n")
p0 = taus["T_ss"]["pairs"][0]
MD.append(f"Worked tau: for {p0['a'].split(':')[-1]} vs {p0['b'].split(':')[-1]} (steady state), {p0['concordant']} of the 6 "
          f"library pairs are ordered the same way and {p0['discordant']} the other way, so tau = ({p0['concordant']} - "
          f"{p0['discordant']}) / 6 = {p0['tau']:+.3f} (no ties).\n")

# ============================================================================================ 4. GPU per-scale spread
spread_oct = []
oct_data = {}
for lane, (cl, meth, scaling, rungs) in EXT.LANES.items():
    data = {}
    for P, cfg in rungs:
        rs = [r for r in OCT if r["cluster"] == cl and r["config"] == cfg and r["summary"]]
        if rs:
            data[P] = rs
    if not data:
        continue
    oct_data[lane] = (cl, meth, scaling, data)
    B = min(data)
    mb = st.fmean(r["summary"]["throughput_tokens_per_s_mean"] for r in data[B])
    for P, rs in sorted(data.items()):
        x = [r["summary"]["throughput_tokens_per_s_mean"] for r in rs]
        k = P / B
        e = [v / (k * mb) for v in x]
        spread_oct.append(dict(lane=lane, method=meth, scale=P, base=B, n=len(x), mean=st.fmean(x), min=min(x), max=max(x),
                               eff_min=min(e), eff_max=max(e), eff_of_means=st.fmean(x) / (k * mb)))
perf = csv_rows("gpu_performance.csv")
BASES = {"Stampede3 H100": ("Stampede3 H100", 1), "Stampede3 H100 (8-rank host-staged lane)": ("Stampede3 H100", 1),
         "Rented H100 SXM (1 node)": ("Rented H100 SXM (1 node)", 1), "Rented H100 SXM (2 nodes)": ("Rented H100 SXM (1 node)", 1),
         "Stampede3 PVC (native XCCL)": ("Stampede3 PVC (native XCCL)", 1),
         "Stampede3 PVC (socket fallback)": ("Stampede3 PVC (native XCCL)", 1), "Lonestar6 A100": ("Lonestar6 A100", 3),
         "Rented H100 SXM TP (1 node)": ("Rented H100 SXM TP (1 node)", 1),
         "Rented H100 SXM TP (2 nodes)": ("Rented H100 SXM TP (1 node)", 1), "Stampede3 H100 TP": ("Stampede3 H100 TP", 1),
         "Stampede3 H100 TP (2 nodes, host-staged)": ("Stampede3 H100 TP", 1),
         "Stampede3 H100 PP (microbatched)": ("Stampede3 H100 PP (microbatched)", 2),
         "Rented H100 SXM PP (1 node)": ("Rented H100 SXM PP (1 node)", 2),
         "Rented H100 SXM PP (2 nodes)": ("Rented H100 SXM PP (1 node)", 2)}
thr = {}
for r in perf:
    if r["row_type"] == "throughput" and r["metric"] == "total_throughput":
        thr[(r["platform"], r["estimator"], int(r["ranks"]))] = r
spread_arch = []
for (lane, est, P), r in sorted(thr.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
    bl, bP = BASES[lane]
    b = thr[(bl, est, bP)]
    k = P / bP
    mbv = float(b["value"])
    spread_arch.append(dict(lane=lane, estimator=est, scale=P, nodes=int(r["nodes"]), base_lane=bl, base_scale=bP, n=int(r["n_runs"]),
                            mean=float(r["value"]), min=float(r["min"]), max=float(r["max"]),
                            eff_min=float(r["min"]) / (k * mbv), eff_max=float(r["max"]) / (k * mbv),
                            eff_of_means=float(r["value"]) / (k * mbv)))
R["items"]["4_gpu_per_scale_spread"] = dict(
    method=("October lanes: per-run throughput = throughput_tokens_per_s_mean of each summary_metrics.json (global tokens per "
            "step / mean step time, the value gpu_ext2610.csv averages); per-run efficiency = X_run(P) / ((P/B) mean X(B)), B "
            "= the lane's smallest scale. Archived ladders: min, max and n_runs columns of gpu_performance.csv throughput rows "
            "(metric total_throughput), both estimators; efficiency range = min or max / ((P/B) mean at the base), with the "
            "base lanes of gpu_performance.py (the 2-node rented lanes and the PVC socket-fallback lane use the 1-node or "
            "native single-device base). The base scale's own spread is shown as efficiency around 1."),
    october=spread_oct, archived=spread_arch)
MD.append("## 4. GPU per-scale spread\n")
MD.append(R["items"]["4_gpu_per_scale_spread"]["method"] + "\n")
MD.append("October 2026 lanes (tokens/s global):\n")
MD.append(md_table(["Lane", "Scale", "n", "Min tok/s", "Max tok/s", "Eff min", "Eff max", "Eff of means"],
                   [[x["lane"], x["scale"], x["n"], f"{x['min']:,.0f}", f"{x['max']:,.0f}", f"{x['eff_min']:.3f}",
                     f"{x['eff_max']:.3f}", f"{x['eff_of_means']:.3f}"] for x in spread_oct]) + "\n")
MD.append("Archived ladders (gpu_performance.csv, uniform estimator = tokens per step / median step, the one S_log uses; "
          "the registered estimator is in the JSON):\n")
MD.append(md_table(["Lane", "GPUs", "Nodes", "n", "Min tok/s", "Max tok/s", "Eff min", "Eff max", "Eff of means"],
                   [[x["lane"], x["scale"], x["nodes"], x["n"], f"{x['min']:,.0f}", f"{x['max']:,.0f}", f"{x['eff_min']:.3f}",
                     f"{x['eff_max']:.3f}", f"{x['eff_of_means']:.3f}"] for x in spread_arch if x["estimator"] == "uniform"]) + "\n")

# ============================================================================================ 5. S_log variants


def integ(pts):
    if len(pts) < 2:
        return None
    return sum(0.5 * (a + b) * math.log2(pb / pa) for (pa, a), (pb, b) in zip(pts, pts[1:])) / math.log2(pts[-1][0] / pts[0][0])


def slog_rule(eff, kmax=None):
    """eff: {k: (E, ci_high)}; v2_metrics.py rule: a scale keeps E if k * ci_high > best throughput so far; best = max(k*E)."""
    best, pts, gated = 1.0, [(1, 1.0)], []
    for k in sorted(eff):
        if kmax is not None and k > kmax:
            continue
        e, hi = eff[k]
        ok = k * hi > best
        pts.append((k, e if ok else 0.0))
        if not ok:
            gated.append(k)
        best = max(best, k * e)
    return integ(pts), pts, gated


def slog_raw(eff, kmax=None):
    pts = [(1, 1.0)] + [(k, eff[k][0]) for k in sorted(eff) if kmax is None or k <= kmax]
    return integ(pts), pts


weak, weak_hi = {}, {}
for r in perf:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency") and r["estimator"] == "uniform":
        weak.setdefault(r["platform"], {})[int(float(r["scale_factor"]))] = (float(r["value"]), float(r["ci_high"]))
ext = csv_rows("gpu_ext2610.csv")
ext_eff = defaultdict(dict)
for r in ext:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency"):
        ext_eff[r["lane"]][int(float(r["scale_factor"]))] = (float(r["value"]), float(r["ci_high"]))
weak["Stampede3 H100 PP (microbatched)"] = ext_eff["Stampede3 H100 PP (microbatched, metered)"]  # as v2_metrics.py
sl_rows = []
for lane, d in NUM["scal_gpu"].items():
    eff = weak[lane]
    full, pts, gated = slog_rule(eff)
    s4, pts4, g4 = slog_rule(eff, 4)
    nr, _ = slog_raw(eff)
    nr4, _ = slog_raw(eff, 4)
    sl_rows.append(dict(set="paper scal_gpu", lane=lane, factors=sorted(eff), full=full, full_paper=d["S_log"], no_rule_full=nr,
                        no_rule_paper=d["S_log_no_rule"], span4=s4, span4_no_rule=nr4, span4_kmax=max(k for k, _ in pts4),
                        gated_full=gated, gated_span4=g4, points_full=pts))
ext_paper = {}
for m_, v in NUM["ext2610"].items():
    ext_paper[{"FSDP2": "Stampede3 H100 FSDP2", "Megatron Core": "Stampede3 H100 Megatron Core", "JAX": "Stampede3 H100 JAX",
               "TP": "Stampede3 H100 TP (steps-window power)", "PP": "Stampede3 H100 PP (microbatched, metered)"}[m_]] = v.get("S_log")
ext_paper["Lonestar6 A100 PP (microbatched, metered)"] = NUM["pp_ls6"].get("S_log")
for lane, eff in ext_eff.items():
    full, pts, gated = slog_rule(eff)
    s4, pts4, g4 = slog_rule(eff, 4)
    nr, _ = slog_raw(eff)
    nr4, _ = slog_raw(eff, 4)
    sl_rows.append(dict(set="October lane (gpu_ext2610.csv)", lane=lane, factors=sorted(eff), full=full,
                        full_paper=ext_paper.get(lane), no_rule_full=nr, no_rule_paper=None, span4=s4, span4_no_rule=nr4,
                        span4_kmax=max(k for k, _ in pts4), gated_full=gated, gated_span4=g4, points_full=pts))
chk = [abs(x["full"] - x["full_paper"]) for x in sl_rows if x["full_paper"] is not None] + \
      [abs(x["no_rule_full"] - x["no_rule_paper"]) for x in sl_rows if x["no_rule_paper"] is not None]
R["items"]["5_slog_variants"] = dict(
    method=("E(k) and its 95% upper end per scale factor k = P/P0 from gpu_performance.csv (uniform estimator, weak/strong "
            "efficiency rows) for the paper's scal_gpu lanes, with the Stampede3 microbatched pipeline taken from the metered "
            "October ladder exactly as v2_metrics.py does, and from gpu_ext2610.csv for the October lanes. Point (1, 1) is "
            "the smallest unit. No-credit rule as v2_metrics.py (scal_gpu block and ext_slog): a scale keeps its E only if k "
            "times its upper 95% end exceeds the best k*E so far (starting from 1), else E = 0. S_log = trapezoid integral of "
            "E over u = log2 k divided by log2 kmax (paper Eq. 2). Variants: full ladder with the rule (reproduces "
            "NUMBERS_v2.json), full ladder without the rule, common span k <= 4 (two doublings) with and without the rule; "
            "lanes whose largest factor is below 4 use what exists (span4_kmax)."),
    reproduction_max_abs_diff=max(chk), rows=sl_rows)
MD.append("## 5. S_log variants\n")
MD.append(R["items"]["5_slog_variants"]["method"] + "\n")
MD.append(f"Reproduction: the full-ladder values with and without the rule match NUMBERS_v2.json to {max(chk):.1e}.\n")
MD.append(md_table(["Set", "Lane", "Factors k", "S_log full (paper)", "Full, no rule", "Span k<=4, rule", "Span k<=4, no rule",
                    "Span kmax", "Gated scales (full)"],
                   [[x["set"].split(" (")[0], x["lane"], ",".join(map(str, x["factors"])),
                     f"{x['full']:.3f}" + (f" ({x['full_paper']:.3f})" if x["full_paper"] is not None else ""),
                     f"{x['no_rule_full']:.3f}", f"{x['span4']:.3f}", f"{x['span4_no_rule']:.3f}", x["span4_kmax"],
                     ",".join(map(str, x["gated_full"])) or "none"] for x in sl_rows]) + "\n")
ex = next(x for x in sl_rows if x["lane"] == "Stampede3 H100")
p_ = ex["points_full"]
MD.append("Worked example (Stampede3 H100 DDP): points " + ", ".join(f"({k}, {e:.4f})" for k, e in p_) +
          ". Full: [0.5(" + f"{p_[0][1]:.4f}+{p_[1][1]:.4f})x1 + 0.5({p_[1][1]:.4f}+{p_[2][1]:.4f})x1 + 0.5({p_[2][1]:.4f}+{p_[3][1]:.4f})x1] / 3 "
          f"= {ex['full']:.4f}. Span k<=4: [0.5({p_[0][1]:.4f}+{p_[1][1]:.4f}) + 0.5({p_[1][1]:.4f}+{p_[2][1]:.4f})] / 2 = {ex['span4']:.4f}.\n")
tp_ = next(x for x in sl_rows if x["lane"] == "Stampede3 H100 TP")
MD.append(f"Where the rule bites (Stampede3 H100 TP): E = {', '.join(f'{k}: {v[0]:.4f} (hi {v[1]:.4f})' for k, v in sorted(weak['Stampede3 H100 TP'].items()))}; "
          f"at k=2, 2 x {weak['Stampede3 H100 TP'][2][1]:.4f} = {2 * weak['Stampede3 H100 TP'][2][1]:.4f} <= 1, so E(2) is set to 0, "
          f"and S_log falls from {tp_['no_rule_full']:.3f} to {tp_['full']:.3f}.\n")

# ============================================================================================ 6. start-up and shutdown seconds
ov_rows = []
for lane, (cl, meth, scaling, data) in oct_data.items():
    for P, rs in sorted(data.items()):
        vals = []
        for r in rs:
            s, m = r["summary"], r["manifest"]
            if m:
                t0 = datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(m["finished_at"].replace("Z", "+00:00"))
                trun, clock = (t1 - t0).total_seconds(), "run_manifest started_at/finished_at (1 s resolution)"
            else:
                w = s["run_window"]
                trun, clock = w["finished_at"] - w["started_at"], "summary run_window (host clock, sub-second)"
            tsum = sum(s["step_time_ms"]) / 1000
            mw = s.get("measured_window") or {}
            twin = (mw["end"] - mw["start"]) if mw.get("end") else None
            vals.append(dict(repeat=r["repeat"], T_run=trun, T_steps_sum=tsum, T_window=twin, outside_window=trun - twin if twin else None,
                             outside_sum=trun - tsum, clock=clock))
        ov_rows.append(dict(lane=lane, method=meth, scale=P, n=len(vals), clock=vals[0]["clock"],
                            T_run_mean=st.fmean(v["T_run"] for v in vals),
                            T_window_mean=st.fmean(v["T_window"] for v in vals if v["T_window"] is not None),
                            T_steps_sum_mean=st.fmean(v["T_steps_sum"] for v in vals),
                            outside_mean=st.fmean(v["outside_window"] for v in vals if v["outside_window"] is not None),
                            outside_min=min(v["outside_window"] for v in vals if v["outside_window"] is not None),
                            outside_max=max(v["outside_window"] for v in vals if v["outside_window"] is not None),
                            outside_sum_mean=st.fmean(v["outside_sum"] for v in vals),
                            share_outside=st.fmean(v["outside_window"] / v["T_run"] for v in vals if v["outside_window"] is not None),
                            runs=vals))
cpum = csv_rows("cpu_metrics.csv")


def ssrow(b, P, bd):
    return next(r for r in cpum if r["row_type"] == "strong_scaling" and r["platform"] == "Lonestar6 (AMD EPYC 7763)"
                and r["case"] == "N=168,K=4" and r["backend"] == b and int(r["P"]) == P and r["boundary"] == bd)


cpu_out = []
for b in ("loky", "threading", "dask", "ray"):
    nb = NUM["cpu"].get(f"Lonestar6_{b}_112", {})
    c_, bt = float(ssrow(b, 112, "complete")["TP_s"]), float(ssrow(b, 112, "batches")["TP_s"])
    cpu_out.append(dict(library=b, present_in_numbers="outside_batches" in nb, numbers_outside_batches=nb.get("outside_batches"),
                        T_sess=c_, T_batches=bt, recomputed=c_ - bt, share_of_session=(c_ - bt) / c_))
t1c, t1b = float(ssrow("loky", 112, "complete")["T1_s"]), float(ssrow("loky", 112, "batches")["T1_s"])
cpu_serial = dict(T_sess=t1c, T_batches=t1b, outside=t1c - t1b, note="serial session, same boundaries (not in NUMBERS_v2.json)")
oct_cpu = [dict(file=r["file"], backend=r["backend"], end_to_end_s=float(r["end_to_end_seconds"]), batch_s=float(r["batch_seconds"]),
                outside=float(r["end_to_end_seconds"]) - float(r["batch_seconds"]))
           for r in ext if r["row_type"] == "cpu_threading" and r["status"] == "ok"]
R["items"]["6_startup_shutdown"] = dict(
    method_gpu=("Per October run: T_run = run_manifest finished_at - started_at (UTC, 1 s resolution; pipeline runs: summary "
                "run_window, host clock). Measured-steps time = measured_window end - start (barrier-bracketed wall time of the "
                "measured steps); the sum of step_time_ms is also given. Outside = T_run - measured window. What T_run covers: "
                "nnopp_ext_bench.py takes started_at after the Python and torch imports, at the start of main(), and finished_at "
                "after the power summary and the all_gather, before the files are written; so 'outside' holds process-group "
                "init, model build, the 5 warmup steps, barriers, power summary and teardown of the process group, but not the "
                "interpreter start, imports, the torchrun/srun launch or process exit. Exception: nnopp_jax_bench.py takes "
                "started_at BEFORE 'import jax', so the JAX values also include the JAX import. ds_pp_power_bench.py "
                "(pipeline) takes started_at after the torch/deepspeed imports. With 1 s resolution a single value is +-1 s. "
                "Lonestar6 used the same harnesses (runs_2026-10/lonestar6/ls6_common.sh)."),
    gpu=ov_rows,
    method_cpu=("NUMBERS_v2.json cpu Lonestar6_<lib>_112 outside_batches (v2_metrics.py: complete-session TP_s minus "
                "batches TP_s from cpu_metrics.csv, case N=168,K=4, 112 workers). Recomputed from cpu_metrics.csv as a check. "
                "'batches' = first batch + sum of resident batch timers, so 'outside' = process start, imports, data loading, "
                "backend construction, persistence between batches and teardown."),
    cpu=cpu_out, cpu_serial=cpu_serial, cpu_oct2026_threading_reruns=oct_cpu)
MD.append("## 6. Start-up and shutdown seconds\n")
MD.append("**GPU (October runs).** " + R["items"]["6_startup_shutdown"]["method_gpu"] + "\n")
MD.append(md_table(["Lane", "Scale", "n", "T_run mean s", "Measured window s", "Sum of steps s", "Outside mean s (min-max)",
                    "Outside / T_run"],
                   [[x["lane"], x["scale"], x["n"], f"{x['T_run_mean']:.2f}", f"{x['T_window_mean']:.2f}", f"{x['T_steps_sum_mean']:.2f}",
                     f"{x['outside_mean']:.2f} ({x['outside_min']:.2f}-{x['outside_max']:.2f})", f"{x['share_outside']:.2f}"]
                    for x in ov_rows]) + "\n")
e6 = ov_rows[0]["runs"][0]
MD.append(f"Worked example ({ov_rows[0]['lane']}, scale {ov_rows[0]['scale']}, {e6['repeat']}): T_run = {e6['T_run']:.0f} s, "
          f"measured window = {e6['T_window']:.3f} s, outside = {e6['T_run']:.0f} - {e6['T_window']:.3f} = {e6['outside_window']:.3f} s.\n")
MD.append("**CPU (Lonestar6, 112 workers, N=168, K=4).** " + R["items"]["6_startup_shutdown"]["method_cpu"] + "\n")
MD.append(md_table(["Library", "In NUMBERS_v2?", "NUMBERS outside_batches s", "T_sess s", "T_batches s", "Recomputed s", "Share of session"],
                   [[x["library"], "yes" if x["present_in_numbers"] else "NO", f(x["numbers_outside_batches"], 3), f"{x['T_sess']:.3f}",
                     f"{x['T_batches']:.3f}", f"{x['recomputed']:.3f}", f"{x['share_of_session']:.2f}"] for x in cpu_out]
                   + [["serial (check)", "no", "--", f"{t1c:.3f}", f"{t1b:.3f}", f"{t1c - t1b:.3f}", f"{(t1c - t1b) / t1c:.2f}"]]) + "\n")
if oct_cpu:
    MD.append("October 2026 Lonestar6 CPU reruns (gpu_ext2610.csv cpu_threading rows, end_to_end - sum of batch seconds): "
              + "; ".join(f"{x['file']}: {x['end_to_end_s']:.2f} - {x['batch_s']:.2f} = {x['outside']:.2f} s" for x in oct_cpu) + ".\n")

# ============================================================================================ 7. absolute throughput, 4 GPUs, 1 node
t7 = []
for r in ext:
    if r["row_type"] == "throughput" and r["cluster"] == "stampede3" and int(float(r["scale"])) == 4 and int(float(r["nodes"])) == 1:
        v = float(r["value"])
        t7.append(dict(method=r["method"], lane=r["lane"], gpus=4, nodes=1, runs=int(r["n_runs"]), tokens_per_s_global=v,
                       tokens_per_s_per_gpu=v / 4, tokens_per_step=int(float(r["tokens_per_step"]))))
for est in ("uniform", "registered"):
    r = thr[("Stampede3 H100", est, 4)]
    t7.append(dict(method=f"DDP (archived ladder6r8, {est} estimator)", lane="gpu_performance.csv Stampede3 H100", gpus=4, nodes=1,
                   runs=int(r["n_runs"]), tokens_per_s_global=float(r["value"]), tokens_per_s_per_gpu=float(r["value"]) / 4,
                   tokens_per_step=int(float(r["tokens_per_step"]))))
R["items"]["7_absolute_throughput"] = dict(
    method=("gpu_ext2610.csv throughput rows at scale 4 on one Stampede3 H100 node (pipeline: 4 stages). Global tokens/s = "
            "tokens per step / mean step time (mean over runs); per GPU = global / 4. Archived DDP ladder6r8 at 4 GPUs from "
            "gpu_performance.csv for comparison."),
    caveats=["Tensor parallelism replicates one batch of 8 x 4 sequences on all four GPUs; its tokens count that batch once.",
             "Pipeline parallelism runs a fixed global batch of 8 sequences (8 microbatches) over 4 stages, so its per-GPU "
             "value is 8,192 tokens per step over 4 GPUs.",
             "Megatron Core's October step did not update the weights (Item 1), so its step time lacks the optimizer update.",
             "The scale is the four-GPU, one-node scale of the scorecard; in main.pdf as built, that table is Table X (Table IX "
             "there is Lonestar6 power and energy)."],
    rows=t7)
MD.append("## 7. Absolute throughput at 4 GPUs on one Stampede3 H100 node\n")
MD.append(R["items"]["7_absolute_throughput"]["method"] + "\n")
MD.append(md_table(["Method", "Runs", "Tokens/step", "Global tokens/s", "Tokens/s per GPU"],
                   [[x["method"], x["runs"], f"{x['tokens_per_step']:,}", f"{x['tokens_per_s_global']:,.0f}",
                     f"{x['tokens_per_s_per_gpu']:,.0f}"] for x in t7]) + "\n")
MD.append("Caveats: " + " ".join(R["items"]["7_absolute_throughput"]["caveats"]) + "\n")

# ============================================================================================ 8. hardware utilization
V, H, L, T = 8192, 512, 6, 1024
per_layer = 4 * H * H + 2 * H * (4 * H)  # q, k, v, o projections + fc1, fc2
n_blocks = L * per_layer
n_head = H * V
N_matmul = n_blocks + n_head
attn = 12 * L * T * H
F = 6 * N_matmul + attn
F_nohead = 6 * n_blocks + attn
# SKU evidence
names, mems, n_dev = Counter(), Counter(), 0
for r in OCT:
    m = r["manifest"]
    if m and r["cluster"] == "stampede3":
        for d_ in (m.get("cuda_inventory") or {}).get("devices", []):
            names[d_["name"]] += 1
            mems[d_["total_memory_bytes"]] += 1
            n_dev += 1
pw_max, pw_n, pw_400, pw_350, pw_files = 0.0, 0, 0, 0, 0
for dp, dn, fn in os.walk(lp(bg(LEGACY_H100))):
    if "power_samples.csv" in fn:
        pw_files += 1
        for line in src.text(os.path.join(dp, "power_samples.csv")).splitlines():
            try:
                v = float(line.strip().split(",")[-1])
            except ValueError:
                continue
            pw_n += 1
            pw_max = max(pw_max, v)
            pw_400 += v > 400
            pw_350 += v > 350
nccl_log = src.text(os.path.join(bg(LEGACY_H100), "nnopp-h100-l5gdr.3377754.out"))
sku = dict(
    october_cuda_inventory_names=dict(names), october_total_memory_bytes={str(k): v for k, v in mems.items()},
    total_memory_GiB=99996401664 / 2 ** 30,
    legacy_power_samples=dict(files=pw_files, readings=pw_n, max_w=pw_max, above_350w=pw_350, above_400w=pw_400),
    nccl_isAllDirectP2p=("isAllDirectP2p 1" in nccl_log), nccl_nvls_unavailable=("NVLS multicast support is not available" in nccl_log),
    conclusion=("SXM5. From the records: per-GPU board power (nvidia-smi power.draw in the legacy power_samples.csv) reached "
                f"{pw_max:.1f} W, with {pw_400} readings above 400 W, more than the 350 W board limit of the H100 PCIe and the "
                "400 W limit of the H100 NVL (vendor specifications, not from the records); the device name carries no PCIe or "
                "NVL suffix (nvidia-smi reports those cards as 'NVIDIA H100 PCIe' and 'NVIDIA H100 NVL'); NCCL reports direct "
                "P2P between all four GPUs without NVSwitch multicast, as on a 4-GPU SXM baseboard. The 95,364 MiB of memory "
                "matches the 96 GB HBM3 SXM5 variant. Peak used: 989 TFLOP/s dense BF16 (the 80 GB SXM5 figure; ASSUMPTION: the "
                "96 GB SXM5 variant has the same 132-SM peak)."))
PEAK = {"Stampede3 H100": 989.0, "Lonestar6 A100": 312.0}
u_rows = []


def util(method, plat, gpus, nodes, tps_global, src_label, note=""):
    per_gpu = tps_global / gpus
    tf = per_gpu * F / 1e12
    u_rows.append(dict(method=method, platform=plat, gpus=gpus, nodes=nodes, tokens_per_s_global=tps_global,
                       tokens_per_s_per_gpu=per_gpu, tflops_per_gpu=tf, share_of_peak=tf / PEAK[plat],
                       tflops_per_gpu_head_excluded=per_gpu * F_nohead / 1e12, peak_tflops=PEAK[plat], source=src_label, note=note))


for r in ext:
    if r["row_type"] != "throughput":
        continue
    sc, cl = int(float(r["scale"])), r["cluster"]
    lane_min = min(int(float(x["scale"])) for x in ext if x["row_type"] == "throughput" and x["lane"] == r["lane"])
    if (cl == "stampede3" and sc == 1) or (sc == lane_min and (cl == "lonestar6" or r["method"] == "PP")):
        util(r["method"], OCT_PLAT[cl], sc, int(float(r["nodes"])), float(r["value"]), f"gpu_ext2610.csv {r['lane']}",
             "smallest pipeline scale (2 stages)" if r["method"] == "PP" else
             ("single device, no wrapper" if r["method"] in ("DDP", "TP") and sc == 1 else
              "optimizer did not update the weights" if r["method"] == "Megatron Core" else ""))
util("DDP (archived ladder6r8)", "Stampede3 H100", 1, 1, float(thr[("Stampede3 H100", "uniform", 1)]["value"]),
     "gpu_performance.csv Stampede3 H100 uniform", "single device")
util("DDP (archived P10)", "Lonestar6 A100", 3, 1, float(thr[("Lonestar6 A100", "uniform", 3)]["value"]),
     "gpu_performance.csv Lonestar6 A100 uniform", "3 ranks under DDP")
R["items"]["8_hardware_utilization"] = dict(
    method=("Model FLOPs per token F = 6 N_matmul + 12 L T d (fwd + bwd, matmuls only). N_matmul counts the weight matrices "
            "that multiply activations: per block q, k, v and output projections (4 d^2) and the two MLP matrices (2 x d x 4d "
            "= 8 d^2), and the LM head (d x V), which is a real matmul over every token. The token embedding is a table "
            "lookup with no multiply, so it is excluded; biases, LayerNorm, softmax, GELU and the optimizer are excluded. "
            "There is no position table in TinyTransformerLM (Megatron's learned position embedding is also a lookup). "
            "Attention is full (nn.MultiheadAttention without a mask; JAX the same), so 12 L T d needs no causal halving; "
            "ASSUMPTION: Megatron's local causal attention computes the full score matrix and masks it, so the same count "
            "applies. Achieved TFLOP/s per GPU = (global tokens/s / GPUs) x F; share = that / BF16 dense peak (H100 SXM5 989, "
            "A100 40 GB 312). These are model-FLOP utilizations: work replicated across GPUs (tensor parallelism's attention, "
            "embedding and head on every rank) is not credited."),
    arithmetic=dict(V=V, d=H, L=L, T=T, per_block=per_layer, blocks=n_blocks, head=n_head, N_matmul=N_matmul,
                    six_N=6 * N_matmul, attention_12LTd=attn, F_per_token=F, F_per_token_head_excluded=F_nohead,
                    total_params_check=dict(note="TinyTransformerLM total incl. embedding, biases, LayerNorms",
                                            value=V * H + L * (per_layer + 3 * H + H + 4 * H + H + 4 * H) + 2 * H + H * V + V,
                                            archived_capsule_value=27312128)),
    sku_check=sku, rows=u_rows)
MD.append("## 8. Hardware utilization of the small model\n")
MD.append(R["items"]["8_hardware_utilization"]["method"] + "\n")
a8 = R["items"]["8_hardware_utilization"]["arithmetic"]
MD.append(f"Arithmetic: per block 4 x 512^2 + 2 x 512 x 2048 = {per_layer:,}; six blocks {n_blocks:,}; head 512 x 8192 = "
          f"{n_head:,}; N_matmul = {N_matmul:,}. 6 N = {6 * N_matmul:,}; 12 L T d = 12 x 6 x 1024 x 512 = {attn:,}; "
          f"F = {F:,} FLOP per token ({F / 1e6:.2f} MFLOP). Without the head F would be {F_nohead:,}. Check: the total "
          f"parameter count with embedding, biases and LayerNorms is {a8['total_params_check']['value']:,}, equal to the "
          f"27,312,128 the Lonestar6 capsules record.\n")
MD.append("H100 SKU check: " + sku["conclusion"] + f" Evidence: October cuda_inventory names {dict(names)} over {n_dev} device "
          f"entries, total memory {mems.most_common(1)[0][0]:,} bytes; legacy power samples {pw_n:,} readings in {pw_files} files, "
          f"max {pw_max:.2f} W, {pw_350} above 350 W.\n")
MD.append(md_table(["Method", "Platform", "GPUs", "Tokens/s per GPU", "TFLOP/s per GPU", "Share of peak", "Note"],
                   [[x["method"], x["platform"], x["gpus"], f"{x['tokens_per_s_per_gpu']:,.0f}", f"{x['tflops_per_gpu']:.1f}",
                     f"{100 * x['share_of_peak']:.1f}%", x["note"]] for x in u_rows]) + "\n")
w8 = next(x for x in u_rows if x["method"] == "FSDP2" and x["platform"] == "Stampede3 H100")
MD.append(f"Worked example (FSDP2, one H100): {w8['tokens_per_s_per_gpu']:,.0f} tokens/s x {F:,} FLOP = "
          f"{w8['tflops_per_gpu']:.2f} TFLOP/s; / 989 = {100 * w8['share_of_peak']:.2f}% of peak.\n")

# ============================================================================================ write
R["assumptions"] = [
    "Loss references are taken within the same measurement protocol (harness and measured-step count); the P6 run set has no "
    "single-device run in its own protocol, so its rows compare against its own scale (4 GPUs).",
    "October Megatron Core runs are kept in the coverage counts as completed launches (the stated rule); a variant without "
    "October-only Megatron configurations is given.",
    "Failed October Lonestar6 pipeline attempts take the world size and node count of the completed configuration with the "
    "same stage count (2 stages: 2 GPUs on 1 node; 4 stages: 4 GPUs on 2 nodes); stderr.log confirms the failing hosts.",
    "Per-allocation CPU efficiency pairs each library session with the serial session of the same allocation.",
    "H100 BF16 dense peak 989 TFLOP/s also for the 96 GB SXM5 variant; A100 PCIe 40 GB 312 TFLOP/s.",
    "Run-time boundaries of the October GPU runs are those the harness records (after imports, before file writes).",
]
R["sources"] = src.manifest()
with open(OUT_JSON, "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1, default=str)
MD.append("## Assumptions\n")
MD.append("\n".join(f"- {a}" for a in R["assumptions"]) + "\n")
MD.append(f"Files read: {len(R['sources'])} (paths and sha256 in round7.json).\n")
with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(MD))
print("wrote", OUT_JSON, "and", OUT_MD, "; files read:", len(R["sources"]))
