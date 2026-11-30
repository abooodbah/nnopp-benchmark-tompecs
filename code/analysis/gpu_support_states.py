"""Framework x platform x support state for the GPU solutions, counted from the archive (read-only).

Sources (relative to the BenchGuard root):
  1. review_bundle_2026-09-21/snapshot/BenchGuard/capsules/p9_catalog.json (readable copy; the ROOT\\capsules
     catalogs are ACL-denied) and the capsule files it lists (outcome.status, topology, transport,
     software.nondefault_environment). Duplicate catalog entries for the same execution (archive copy, P6
     verification copy, 'canonical_' alias) are collapsed by (archive, execution_path).
  2. evaluation/p9_generated/h9_5_live_evidence/result.json and cases/*/source_capsule.json (FSDP2, Megatron Core
     dense and MoE, JAX; Table XIII).
  3. Lonestar6 accepted capsules (lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json
     source_bindings) and the preflight attempts under LS6-PT/p10_ls6_preflight_a01.
  4. certificates/p6_coverage_*.json, p6_h100_support_*.json, p6_pvc_*.json (paper Tables XII and XVI counts).
  5. evaluation/p8_terminal_acceptance.json (P8 FSDP2/Megatron/JAX capability attempts).

State mapping to the requested vocabulary:
  native_success -> native; success_with_required_changes -> native after site configuration change;
  fallback_success -> fallback path; unsupported_configuration -> unsupported;
  failed_initialization / failed_first_collective / failed_during_measurement -> failed;
  a group holding two or more distinct atomic outcomes -> mixed (aggregate label only).

Usage: python -I gpu_support_states.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ANALYSIS, LS6_PT, SNAP_BG, Sources, bg, write_csv, write_fragment  # noqa: E402

src = Sources()
CATEGORY = {
    "native_success": "native",
    "success_with_required_changes": "native after site configuration change",
    "fallback_success": "fallback path",
    "unsupported_configuration": "unsupported",
    "failed_initialization": "failed",
    "failed_first_collective": "failed",
    "failed_during_measurement": "failed",
}
DECISIVE_PREFIX = ("NCCL_", "ZE_", "CCL_ZE", "CCL_ATL", "JAX_", "XLA_")
NOT_DECISIVE = ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE")
PLATFORM = {"stampede3-h100": "Stampede3 H100", "rented-h100": "Rented H100 SXM", "stampede3-pvc": "Stampede3 PVC",
            "live": None}


def framework_of(cfg: str, paradigm):
    c = cfg.lower()
    if c.startswith("gate") or c.startswith("gate_"):
        return "collective gate (no model)"
    if "dspp" in c or "_pp" in c or c.startswith("pp_"):
        return "PP"
    if "_tp" in c or c.startswith("tp_"):
        return "TP"
    if "ddp" in c or paradigm == "ddp" or c.startswith(("pvc_composite", "pvc_flat", "h100_boundary", "h100_instr",
                                                         "h100_replay", "receipt_h100")):
        return "DDP"
    if c.startswith("h100_support"):
        return "DDP (collective support probe; paradigm field null)"
    return "unclassified"


def decisive_env(caps):
    keys = Counter()
    for k in caps:
        env = dict((k.get("software") or {}).get("nondefault_environment") or {})
        env.update((k.get("transport") or {}).get("deciding_environment") or {})
        for a, b in env.items():
            if a.startswith(DECISIVE_PREFIX) and a not in NOT_DECISIVE:
                keys[f"{a}={b}"] += 1
    return keys


def from_catalog():
    base = bg(SNAP_BG + "/capsules")
    cat = src.json(os.path.join(base, "p9_catalog.json"))["capsules"]
    groups = defaultdict(dict)
    conflicts = []
    owner = {}
    # one execution may appear under several catalog entries (archive copy, P6 verification copy,
    # 'canonical_' alias, 'receipt_' companion record of the same live run); count it once, under its
    # plain config id, and keep the status of the plain (non-receipt) capsule
    for e in sorted(cat, key=lambda x: (x["config_id"].startswith(("receipt_", "canonical_")), x["config_id"])):
        if e["archive"] not in PLATFORM:
            continue
        key = (e["archive"], e["execution_path"])
        cap = src.json(os.path.join(base, e["file"].replace("/", os.sep)))
        status = cap["outcome"]["status"]
        cfg = e["config_id"].replace("canonical_", "").replace("receipt_", "")
        seg = e["execution_path"].split("/")
        camp = ("rented pre-repair/diagnostic archive " + seg[1]) if seg[0] == "archives" else seg[0]
        cfg = (cfg, camp)
        if key in owner:
            prev = groups[owner[key]][key][0]
            if prev != status:
                conflicts.append(dict(key=key, kept=prev, other=status, other_config=e["config_id"]))
            continue
        owner[key] = cfg
        groups[cfg][key] = (status, cap, e["archive"])
    rows = []
    for (cfg, campaign), members in groups.items():
        caps = [v[1] for v in members.values()]
        archive = list(members.values())[0][2]
        plat = PLATFORM[archive]
        if plat is None:
            plat = "Stampede3 PVC" if cfg.startswith("pvc_") else "Stampede3 H100"
        par = ((caps[0].get("planned_vs_resolved") or {}).get("resolved") or {}).get("paradigm")
        wl = (caps[0].get("workload") or {}).get("model") or {}
        workload = "W-medium" if (wl.get("num_layers") == 24 or "_wm_" in cfg) else "W-small"
        outcomes = Counter(v[0] for v in members.values())
        world = Counter(k["topology"]["world_size"] for k in caps)
        transports = Counter(str((k.get("transport") or {}).get("observed_transport")) for k in caps)
        env = decisive_env(caps)
        for st, n in outcomes.items():
            rows.append(dict(
                source="p9_catalog capsules", platform=plat, framework=framework_of(cfg, par), campaign=campaign,
                config_id=cfg, workload=workload, outcome_status=st, state=CATEGORY.get(st, st), count=n,
                world_sizes=dict(world), single_rank_count=sum(1 for k in caps if k["topology"]["world_size"] == 1
                                                               and k["outcome"]["status"] == st),
                observed_transport=dict(transports), rank_semantics=sorted({str(k["topology"].get("rank_semantics")) for k in caps}),
                decisive_env=dict(env), group_mixed=len(outcomes) > 1,
                n_with_ipc_sockets=sum(1 for k in caps if k["outcome"]["status"] == st and
                                       decisive_env([k]).get("CCL_ZE_IPC_EXCHANGE=sockets"))))
    return rows, conflicts, len(cat)


def p9_adapters():
    d = bg("evaluation/p9_generated/h9_5_live_evidence")
    res = src.json(os.path.join(d, "result.json"))
    rows = []
    agg = defaultdict(list)
    for c in res["cases"]:
        cap = src.json(os.path.join(d, "cases", c["case_id"], "source_capsule.json"))
        fw = {"pytorch_fsdp2": "FSDP2", "megatron_core": "Megatron Core", "jax_xla": "JAX"}[c["adapter"]]
        agg[(fw, c["mode"], c["condition"])].append(cap)
    for (fw, mode, cond), caps in agg.items():
        outcomes = Counter(k["outcome"]["status"] for k in caps)
        env = decisive_env(caps)
        for st, n in outcomes.items():
            rows.append(dict(
                source="P9 h9_5 live evidence source capsules", platform="Stampede3 H100", framework=fw,
                campaign="P9 production (8 allocations)", config_id=f"{mode}" + (f" ({cond})" if cond else ""),
                workload="framework adapter workload (P9 live protocol)", outcome_status=st,
                state=CATEGORY.get(st, st), count=n,
                world_sizes=dict(Counter(k["topology"]["world_size"] for k in caps)),
                nodes=dict(Counter(k["topology"]["node_count"] for k in caps)),
                observed_transport=dict(Counter(str(k["transport"].get("observed_transport")) for k in caps)),
                decisive_env=dict(env), group_mixed=len(outcomes) > 1,
                required_environment=res["required_environment"], requested_transport=res["requested_transport"]))
    return rows, res


def lonestar6():
    inputs = src.json(bg("lonestar6/releases/p10_ls6_final_2026-09-15/derived/p10_analysis_inputs.json"))
    accepted = {b["capsule_hash"] for b in inputs["source_bindings"]}
    pt = bg(LS6_PT)
    acc, pre = [], []
    seen = set()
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
                if "preflight" in cell:
                    pre.append((f"{cell}/{att}/{run}", c))
                elif h in accepted and h not in seen:
                    seen.add(h)
                    acc.append(c)
    rows = []
    for st, n in Counter(c["outcome"]["status"] for c in acc).items():
        rows.append(dict(source="LS6 P10 accepted capsules", platform="Lonestar6 A100", framework="DDP",
                         campaign="P10 (scaling, overhead, transport)", config_id="p10 accepted runs", workload="W-small",
                         outcome_status=st, state=CATEGORY.get(st, st), count=n,
                         observed_transport=dict(Counter(str(c["transport"].get("observed_transport")) for c in acc)),
                         decisive_env=dict(decisive_env(acc)), group_mixed=False))
    for st, n in Counter(c["outcome"]["status"] for _, c in pre).items():
        rows.append(dict(source="LS6 P10 preflight capsules", platform="Lonestar6 A100", framework="DDP",
                         campaign="P10 preflight a01", config_id="preflight", workload="W-small", outcome_status=st,
                         state=CATEGORY.get(st, st), count=n,
                         observed_transport=dict(Counter(str(c["transport"].get("observed_transport")) for _, c in pre)),
                         decisive_env=dict(decisive_env([c for _, c in pre])),
                         runs=[p for p, c in pre if c["outcome"]["status"] == st], group_mixed=False))
    return rows, len(inputs["source_bindings"])


def certificates():
    rows = []
    names = ["p6_coverage_rented_h100_ddp_native", "p6_coverage_rented_h100_tp_native", "p6_coverage_rented_h100_pp_native",
             "p6_coverage_stampede_h100_ddp_native", "p6_coverage_stampede_h100_tp_native",
             "p6_coverage_stampede_h100_pp_unsupported", "p6_coverage_stampede_pvc_ddp_native",
             "p6_coverage_stampede_pvc_ddp_fallback", "p6_coverage_stampede_pvc_tp_xccl_unsupported",
             "p6_coverage_stampede_pvc_pp_xccl_unsupported", "p6_pvc_drmfd_log_derived_outcome",
             "p6_pvc_tar_native_xccl_support_state", "p6_h100_support_default_multirail",
             "p6_h100_support_isolated_ndr_gdr", "p6_h100_support_tcp_fallback", "p6_h100_support_isolated_ndr_hoststaged"]
    for n in names:
        c = src.json(bg(f"certificates/{n}.json"))
        bc = c["support_state"].get("by_capsule") or {}
        cnt = Counter(bc.values())
        plat = ("Rented H100 SXM" if "rented" in n else "Stampede3 PVC" if "pvc" in n else "Stampede3 H100")
        fw = "TP" if "_tp_" in n else "PP" if "_pp_" in n else "DDP" if "_ddp_" in n else \
            "TP/PP (native XCCL)" if "tar_native" in n else "TP (DRMFD gate)" if "drmfd" in n else "DDP (collective support matrix)"
        rows.append(dict(source=f"certificate {n}", platform=plat, framework=fw, campaign="paper Table XII/XVI",
                         config_id=n, outcome_status=c["metric"]["derived_value"],
                         state="mixed" if c["metric"]["derived_value"] == "mixed" else CATEGORY.get(c["metric"]["derived_value"]),
                         count=sum(cnt.values()), atomic_counts=dict(cnt),
                         permitted_transport=(c["contract"].get("permitted_interpretation") or {}).get("transport")))
    return rows


def p8():
    t = src.json(bg("evaluation/p8_terminal_acceptance.json"))
    fa = t["final_attempt"]
    return [dict(source="evaluation/p8_terminal_acceptance.json", platform="Stampede3 H100",
                 framework="FSDP2 / Megatron Core / JAX (P8 capability)", campaign="P8 capability attempts",
                 config_id=fa["group"], outcome_status=f"terminal {fa['terminal_state']} (mode {t['mode']})",
                 state="failed (pre-harness; no framework outcome observed)", count=fa["attempt_ordinal"],
                 scientific_sample_count=fa["scientific_sample_count"],
                 note="attempt_ordinal of the final, exhausted attempt; operational SU "
                      f"{t['accounting']['operational_total_su']}")]


def summarize(rows):
    """framework x platform aggregate over the per-execution sources (catalog, P9, LS6)."""
    agg = defaultdict(Counter)
    multi = defaultdict(Counter)
    for r in rows:
        if r["source"].startswith("certificate") or r["source"].startswith("evaluation/p8"):
            continue
        if r["framework"].startswith("collective gate") or r["framework"] == "unclassified":
            continue
        fw = r["framework"].split(" (")[0]
        agg[(fw, r["platform"])][r["state"]] += r["count"]
        multi[(fw, r["platform"])][r["state"]] += r["count"] - (r.get("single_rank_count") or 0)
    out = []
    for (fw, plat), c in sorted(agg.items()):
        m = {k: v for k, v in multi[(fw, plat)].items() if v}
        out.append(dict(row_type="summary", framework=fw, platform=plat, states=dict(c),
                        total=sum(c.values()), multi_rank_states=m, multi_rank_total=sum(m.values()),
                        aggregate_label="mixed" if len(c) > 1 else next(iter(c))))
    return out


def main():
    cat_rows, conflicts, n_cat = from_catalog()
    p9_rows, p9res = p9_adapters()
    ls6_rows, n_ls6 = lonestar6()
    cert_rows = certificates()
    p8_rows = p8()
    detail = [dict(r, row_type="detail") for r in cat_rows + p9_rows + ls6_rows]
    certs = [dict(r, row_type="certificate") for r in cert_rows]
    p8r = [dict(r, row_type="detail") for r in p8_rows]
    summary = summarize(detail)
    not_tested = []
    plats = ["Stampede3 H100", "Rented H100 SXM", "Stampede3 PVC", "Lonestar6 A100"]
    have = {(s["framework"], s["platform"]) for s in summary}
    for fw in ("DDP", "TP", "PP", "FSDP2", "Megatron Core", "JAX"):
        for p in plats:
            if (fw, p) not in have:
                not_tested.append(dict(row_type="summary", framework=fw, platform=p, states={}, total=0,
                                       aggregate_label="not tested (no execution in the archive)"))
    config_changes = [
        dict(row_type="config_change", platform="Stampede3 H100", framework="DDP, FSDP2, Megatron Core, JAX (2 nodes)",
             change="NCCL_IB_HCA==mlx5_0 (leading '=' is part of the value) and NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA on the NDR rail)",
             evidence="P9 result.json required_environment " + str(p9res["required_environment"]) +
                      "; ladder5gdr and live replay capsules; certificate p6_h100_support_isolated_ndr_hoststaged",
             why="default multi-rail and isolated-NDR-with-GDR both fail at first collective or during measurement"),
        dict(row_type="config_change", platform="Stampede3 H100", framework="DDP (2 nodes, ladder2)",
             change="NCCL_IB_DISABLE=1 / NCCL_SOCKET_IFNAME (TCP socket path)", evidence="ladder2b_h100.sbatch; P6 tcp_fallback",
             why="registered fallback; completes but about 3.8x slower than host-staged RDMA at W-small (certificate p6_h100_rdma_over_tcp_wsmall_throughput_ratio)"),
        dict(row_type="config_change", platform="Stampede3 PVC", framework="DDP, TP (1 node)",
             change="ZE_FLAT_DEVICE_HIERARCHY=FLAT and CCL_ZE_IPC_EXCHANGE=sockets (recorded on every native ladder run)",
             evidence="run_manifest env of ladder_native runs", why="recorded as native_success although nondefault; the archive "
             "does not establish whether DDP fails without them (DRMFD IPC exchange failed during measurement for the TP gate)"),
        dict(row_type="config_change", platform="Stampede3 PVC", framework="DDP fallback",
             change="gloo backend with host-staged gradient all-reduce (manual_ddp_gloo_host_staged)",
             evidence="ladder1_gloo run_manifest", why="registered fallback"),
        dict(row_type="config_change", platform="Rented H100 SXM", framework="DDP, TP, PP",
             change="none required (portability_check required_nondefault_changes empty); site launch env carries 8-rail NCCL tuning",
             evidence="RENTED runs/*/portability_check.json", why=""),
        dict(row_type="config_change", platform="Lonestar6 A100", framework="DDP",
             change="none required; NCCL_IB_DISABLE toggled only for the socket transport study", evidence="LS6 capsules",
             why=""),
    ]
    rows = summary + not_tested + config_changes + detail + p8r + certs
    write_csv(os.path.join(ANALYSIS, "gpu_support_states.csv"), rows,
              first=["row_type", "framework", "platform", "aggregate_label", "states", "total", "state",
                     "outcome_status", "count", "campaign", "config_id", "workload", "source", "change", "evidence", "why"])
    write_fragment("gpu_support_states", dict(summary=summary + not_tested, config_changes=config_changes,
                                              detail=detail + p8r, certificates=certs,
                                              catalog_entries=n_cat, catalog_conflicts=conflicts,
                                              ls6_accepted_bindings=n_ls6), src)
    for s in summary:
        print(s["framework"], "|", s["platform"], "|", s["states"])
    print("conflicts", conflicts)


if __name__ == "__main__":
    main()
