"""CPU-study metrics for NNoPP, read directly from the CPU-validity study archive (read-only).

Root: data/earlier_campaigns/raw/cpu_study (ORIG)
Sources:
  ORIG/results/analysis/continuation_{ls6,stampede3}_validation_4/{conditions,phases,tasks}.csv
  ORIG/configs/budget_ledger.json and session JSONs under ORIG/results/<campaign>/ (allocation utilization)
  ORIG/revision_r1/revision/evidence_tables/original_primary/{policy_profile_costs,shared_profile_costs,net_scenarios,
      retrospective_constant_reference}.csv (calibration cost, savings, break-even)
  ORIG/revision_r1/revision/focused_ls6_20260930/FOCUSED_NUMBERS.json (focused LS6 dense extension)

Strong scaling (NNoPP eq. 6): S_P = T_1 / T_P, E_P = S_P / P with T_1 the serial session of the same case.
Averaging: mean over nodes within a cohort (cohort_id = Slurm job), then equal weight per
cohort. Boundaries: resident = mean of batches 2..K (K >= 2); batches = first batch + sum of resident batch map
timers; complete = end_to_end_seconds (fresh process launch to exit). ET slope = OLS slope of E on log2(P) over
{14,56,112}, also per worker, and with E_1 = 1 included.
Consistency (NNoPP eq. 3-4): best time per backend over P on each platform, perf = 1/T_best,
VR = 1 - mean(perf)/max(perf), consistency = 1 - VR; plus a speedup-normalized variant (perf = T1_platform/T_best),
which is not part of NNoPP v1.
Break-even H* = profile node-seconds / per-trace saving versus the fixed loky14 policy, per cohort
(net_scenarios.csv rows level=cohort, baseline=fixed, horizon 1); crossover of phase-wave over Cal112/3 =
(profile_phase - profile_fresh) / (mean saving_phase - mean saving_fresh), equal-cohort means.

Usage: python -I cpu_metrics.py
"""
from __future__ import annotations

import glob
import os
import statistics as st
import sys
from collections import defaultdict
from math import log2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ANALYSIS, CPU_ROOT, Sources, cpu, write_csv, write_fragment  # noqa: E402

src = Sources()
SYSTEMS = {"ls6": "continuation_ls6_validation_4", "stampede3": "continuation_stampede3_validation_4"}
PLAT = {"ls6": "Lonestar6 (AMD EPYC 7763)", "stampede3": "Stampede3 SPR (Xeon Max 9480)"}
BACKENDS = ["joblib", "joblib_threading", "dask", "ray"]
LABEL = {"serial": "serial", "joblib": "loky", "joblib_threading": "threading", "dask": "dask", "ray": "ray"}
WORKERS = [14, 56, 112]
CASES = [(168, 4), (56, 4), (224, 3), (112, 3), (168, 1), (56, 1)]
POLICY = {"fresh": "Cal112/3", "steady": "Resident", "calibration_best": "CalBest", "phase": "phase-wave",
          "whole_wave": "whole-wave", "affine": "affine", "phase_linear": "phase-linear", "fixed": "fixed loky14"}


def load(system):
    d = cpu(f"results/analysis/{SYSTEMS[system]}")
    cond = src.csv(os.path.join(d, "conditions.csv"))
    resid = defaultdict(list)
    for r in src.csv(os.path.join(d, "phases.csv")):
        if r["phase"] == "resident_batch_seconds":
            resid[r["record_id"]].append(float(r["seconds"]))
    out = []
    for r in cond:
        if r["status"] != "ok":
            continue
        rb = resid.get(r["record_id"], [])
        first = float(r["first_batch_seconds"])
        out.append(dict(system=system, cohort=r["cohort_id"], backend=r["backend"], P=int(r["workers"]),
                        N=int(r["task_count"]), K=int(r["requested_batches"]), complete=float(r["end_to_end_seconds"]),
                        resident=st.mean(rb) if rb else None, batches=first + sum(rb)))
    return out, len(cond)


def cohort_mean(vals):
    by = defaultdict(list)
    for c, v in vals:
        if v is not None:
            by[c].append(v)
    if not by:
        return None, 0, 0
    return st.mean(st.mean(v) for v in by.values()), len(by), sum(len(v) for v in by.values())


def slope(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def table(sessions, system, N, K, metric):
    sel = [s for s in sessions if s["system"] == system and s["N"] == N and s["K"] == K]
    t = {}
    for be in ["serial"] + BACKENDS:
        for P in ([1] if be == "serial" else WORKERS):
            t[(be, P)] = cohort_mean([(s["cohort"], s[metric]) for s in sel if s["backend"] == be and s["P"] == P])
    return t


def strong_scaling(sessions, rows, frag):
    for N, K in CASES:
        for system in SYSTEMS:
            for metric in (["resident", "batches", "complete"] if K > 1 else ["batches", "complete"]):
                t = table(sessions, system, N, K, metric)
                T1, nc1, ns1 = t[("serial", 1)]
                for be in BACKENDS:
                    Es = []
                    for P in WORKERS:
                        TP, c, n = t[(be, P)]
                        S = T1 / TP
                        Es.append(S / P)
                        rec = dict(row_type="strong_scaling", platform=PLAT[system], case=f"N={N},K={K}", boundary=metric,
                                   backend=LABEL[be], P=P, T1_s=T1, TP_s=TP, speedup=S, efficiency=S / P, cohorts=c,
                                   sessions=n)
                        rows.append(rec)
                        frag["strong_scaling"].append(rec)
                    rec = dict(row_type="et_slope", platform=PLAT[system], case=f"N={N},K={K}", boundary=metric,
                               backend=LABEL[be], slope_per_log2P=slope([log2(p) for p in WORKERS], Es),
                               slope_per_worker=slope(WORKERS, Es),
                               slope_per_log2P_incl_P1=slope([0] + [log2(p) for p in WORKERS], [1.0] + Es))
                    rows.append(rec)
                    frag["et_slopes"].append(rec)


def consistency(sessions, rows, frag):
    for N, K in CASES:
        for metric in (["resident", "complete"] if K > 1 else ["complete"]):
            tabs = {s: table(sessions, s, N, K, metric) for s in SYSTEMS}
            for be in ["serial"] + BACKENDS:
                best = {}
                for s in SYSTEMS:
                    cands = [(tabs[s][(be, P)][0], P) for P in ([1] if be == "serial" else WORKERS)
                             if tabs[s][(be, P)][0] is not None]
                    best[s] = min(cands)
                perf = [1 / best[s][0] for s in SYSTEMS]
                VR = 1 - st.mean(perf) / max(perf)
                spd = [tabs[s][("serial", 1)][0] / best[s][0] for s in SYSTEMS]
                VRs = 1 - st.mean(spd) / max(spd)
                rec = dict(row_type="consistency", case=f"N={N},K={K}", boundary=metric, backend=LABEL[be],
                           best_ls6_s=best["ls6"][0], best_ls6_P=best["ls6"][1], best_spr_s=best["stampede3"][0],
                           best_spr_P=best["stampede3"][1], VR=VR, consistency=1 - VR,
                           speedup_ls6=spd[0], speedup_spr=spd[1], consistency_speedup_normalized=1 - VRs)
                rows.append(rec)
                frag["consistency"].append(rec)


def resources(rows, frag, N=168, K=4):
    for system in SYSTEMS:
        tasks = src.csv(cpu(f"results/analysis/{SYSTEMS[system]}/tasks.csv"))
        sess = defaultdict(lambda: {"cpu": 0.0, "peak": {}, "cohort": None, "scope": set(), "shared_nonempty": 0})
        for r in tasks:
            if r["status"] != "ok" or not r["unit_id"].startswith(f"n{N}_k{K}_"):
                continue
            s = sess[(r["backend"], int(r["workers"]), r["record_id"])]
            s["cohort"] = r["cohort_id"]
            s["scope"].add(r["cpu_measurement_scope"])
            if r["process_cpu_seconds"]:
                s["cpu"] += float(r["process_cpu_seconds"])
            if r["shared_process_cpu_seconds"]:
                s["shared_nonempty"] += 1
            if r["process_lifetime_peak_rss_bytes"]:
                w = r["worker_id"] or r["pid"]
                s["peak"][w] = max(s["peak"].get(w, 0), int(r["process_lifetime_peak_rss_bytes"]))
        agg = defaultdict(lambda: defaultdict(list))
        scopes = defaultdict(set)
        for (be, P, _), s in sess.items():
            pk = list(s["peak"].values())
            agg[(be, P)][s["cohort"]].append((s["cpu"], max(pk) / 2 ** 20, sum(pk) / 2 ** 20, len(pk)))
            scopes[(be, P)] |= s["scope"]
        for (be, P), coh in sorted(agg.items()):
            vals = [tuple(st.mean(v[i] for v in lst) for i in range(4)) for lst in coh.values()]
            m = [st.mean(v[i] for v in vals) for i in range(4)]
            threading = be == "joblib_threading"
            rec = dict(row_type="cpu_memory", platform=PLAT[system], case=f"N={N},K={K}", backend=LABEL.get(be, be), P=P,
                       task_cpu_s_per_session=None if threading else m[0],
                       max_worker_peak_rss_MiB=m[1],
                       sum_distinct_worker_peak_rss_MiB=None if threading else m[2], distinct_workers=m[3],
                       cpu_scope="; ".join(sorted(scopes[(be, P)])),
                       note=("threads share one process: process_cpu_seconds is empty and shared_process_cpu_seconds is "
                             "an overlapping process-wide delta per task, so per-session CPU-seconds and summed RSS are "
                             "not established; max RSS is the one shared process") if threading else
                       "task process CPU delta incl. framework/background work; not node utilization")
            rows.append(rec)
            frag["cpu_memory"].append(rec)


def utilization(rows, frag):
    ledger = src.json(cpu("configs/budget_ledger.json"))
    tot = defaultdict(float)
    for j in ledger["jobs"]:
        if "job_id" not in j:
            continue
        camp = j["campaign"]
        ok_n = ok_s = bad_n = bad_s = 0
        for f in glob.glob(os.path.join(CPU_ROOT, "results", camp, "**", "*.json"), recursive=True):
            if "_batches" in f:
                continue
            try:
                r = src.json(f)
            except Exception:
                continue
            if not isinstance(r, dict) or "supervisor" not in r:
                continue
            s = (r.get("supervisor") or {}).get("process_lifecycle_seconds")
            if s is None:
                continue
            if r.get("status") == "ok":
                ok_n += 1
                ok_s += s
            else:
                bad_n += 1
                bad_s += s
        alloc = j["elapsed_seconds"] * j["nodes"]
        system = j.get("system", "stampede3")
        rec = dict(row_type="utilization", campaign=camp, platform=PLAT.get(system, system), state=j["state"],
                   nodes=j["nodes"], allocated_node_s=alloc, accepted_session_node_s=ok_s, accepted_sessions=ok_n,
                   failed_sessions=bad_n, failed_session_node_s=bad_s, fraction=ok_s / alloc if alloc else None,
                   accounted_su=j["accounted_su"])
        rows.append(rec)
        frag["utilization"].append(rec)
        for k, v in (("alloc", alloc), ("ok", ok_s), ("bad", bad_s), ("su", j["accounted_su"])):
            tot[k] += v
    rec = dict(row_type="utilization", campaign="ALL original-study jobs", allocated_node_s=tot["alloc"],
               accepted_session_node_s=tot["ok"], failed_session_node_s=tot["bad"], fraction=tot["ok"] / tot["alloc"],
               accounted_su=tot["su"], su_cap=ledger.get("hard_cap_su"))
    rows.append(rec)
    frag["utilization"].append(rec)


def economics(rows, frag):
    base = cpu("revision_r1/revision/evidence_tables/original_primary")
    prof = src.csv(os.path.join(base, "policy_profile_costs.csv"))
    shared = src.csv(os.path.join(base, "shared_profile_costs.csv"))
    net = src.csv(os.path.join(base, "net_scenarios.csv"))
    retro = src.csv(os.path.join(base, "retrospective_constant_reference.csv"))
    for p in prof:
        rec = dict(row_type="calibration_cost", platform=PLAT[p["system"]], policy=POLICY.get(p["policy"], p["policy"]),
                   policy_file_name=p["policy"], required_sessions=int(p["required_session_count"]),
                   profile_node_s=float(p["profile_node_seconds"]), cost_scope=p["cost_scope"])
        rows.append(rec)
        frag["calibration_cost"].append(rec)
    for s in shared:
        rec = dict(row_type="calibration_cost", platform=PLAT[s["system"]], policy="shared acquisition (union)",
                   profile_node_s=float(s["shared_profile_node_seconds"]),
                   calibration_receipt_node_s=float(s["calibration_receipt_node_seconds"]),
                   unassigned_node_s=float(s["unassigned_receipt_node_seconds"]))
        rows.append(rec)
        frag["calibration_cost"].append(rec)
    sav = defaultdict(dict)
    profile = {}
    for r in net:
        if r["level"] == "cohort" and r["baseline"] == "fixed" and r["horizon_traces"] == "1":
            sav[(r["system"], r["policy"])][r["cohort_id"]] = float(r["operating_saving_per_trace_node_seconds"])
            profile[(r["system"], r["policy"])] = float(r["profile_node_seconds"])
    for (system, pol), coh in sorted(sav.items()):
        if pol == "fixed":
            continue
        for c, s in sorted(coh.items()):
            H = profile[(system, pol)] / s if s > 0 else None
            rec = dict(row_type="break_even", platform=PLAT[system], policy=POLICY.get(pol, pol), cohort=c,
                       saving_per_trace_node_s=s, profile_node_s=profile[(system, pol)], break_even_traces=H)
            rows.append(rec)
            frag["break_even"].append(rec)
    for r in net:
        if r["level"] == "cohort" and r["baseline"] == "fixed" and r["policy"] in ("fresh", "phase"):
            frag["net_by_horizon"].append(dict(platform=PLAT[r["system"]], policy=POLICY[r["policy"]], cohort=r["cohort_id"],
                                               H=int(r["horizon_traces"]), net_node_s=float(r["net_node_seconds_vs_fixed"])))
    for system in SYSTEMS:
        sp = st.mean(sav[(system, "phase")].values())
        sf = st.mean(sav[(system, "fresh")].values())
        rec = dict(row_type="crossover", platform=PLAT[system], comparison="phase-wave vs Cal112/3",
                   profile_difference_node_s=profile[(system, "phase")] - profile[(system, "fresh")],
                   mean_saving_difference_node_s=sp - sf,
                   crossover_traces=(profile[(system, "phase")] - profile[(system, "fresh")]) / (sp - sf))
        rows.append(rec)
        frag["crossover"].append(rec)
    for r in retro:
        rec = dict(row_type="hindsight_constant", platform=PLAT[r["system"]], selected=r["selected_constant_candidate"],
                   constant_minus_phase_s=float(r["constant_minus_phase_seconds"]),
                   note="retrospective best constant chosen with evaluation data; not deployable")
        rows.append(rec)
        frag["hindsight"].append(rec)


def focused(rows, frag):
    f = src.json(cpu("revision_r1/revision/focused_ls6_20260930/FOCUSED_NUMBERS.json"))
    pol = f["summary"]["dense_source_complete"]
    rec = dict(row_type="focused", item="dense_source_complete (profiled policy, froze loky) vs fixed threading",
               platform="Lonestar6 (AMD EPYC 7763)", case="dense Covertype HGB N=32 K=3 P=8",
               equal_cohort_mean_saving_node_s=float(pol["equal_cohort_mean_saving_node_s"]),
               min_cohort_saving_node_s=float(pol["min_cohort_saving_node_s"]),
               max_cohort_saving_node_s=float(pol["max_cohort_saving_node_s"]),
               complete_cohorts=int(pol["complete_cohorts"]), point_break_even=pol["point_break_even"],
               accepted_sessions=f["accepted_sessions"])
    rows.append(rec)
    frag["focused"].append(rec)
    for k, e in sorted(f["economics"].items()):
        if e["policy"] != "dense_source_complete":
            continue
        rec = dict(row_type="focused", item=f"cohort {e['cohort']}", platform="Lonestar6 (AMD EPYC 7763)",
                   incremental_profile_node_s=float(e["incremental_profile_node_s"]),
                   saving_per_trace_s=float(e["projected_node_saving_per_trace"]),
                   net_H100_node_s=float(e["net_projected_node_s_H100"]), break_even=e["break_even"])
        rows.append(rec)
        frag["focused"].append(rec)
    for p in f["placement"]:
        rec = dict(row_type="focused", item=f"placement {p['backend']}", platform="Lonestar6 (AMD EPYC 7763)",
                   T_1node_16workers_s=p["T_1node_16workers_s"], T_2nodes_8workers_s=p["T_2nodes_8workers_each_s"],
                   ratio_T1x16_over_T2x8=p["ratio_T1p16_over_T2p8"], scope=p["scope"])
        rows.append(rec)
        frag["focused"].append(rec)
    for p in f["post_hoc_run_position"]:
        rec = dict(row_type="focused", item=f"first-session worker-preparation excess {p['cohort']}",
                   platform="Lonestar6 (AMD EPYC 7763)", excess_s=p["excess_s"], first_backend=p["first_backend"],
                   note="post hoc")
        rows.append(rec)
        frag["focused"].append(rec)


def energy_fields(rows, frag):
    """Sustainability check: does any later run record energy? (result.json energy_status / energy_j)."""
    c = defaultdict(int)
    for f in glob.glob(os.path.join(CPU_ROOT, "revision_r1", "**", "result.json"), recursive=True):
        try:
            d = src.json(f)
        except Exception:
            continue
        if isinstance(d, dict) and "energy_status" in d:
            c[(str(d.get("energy_status")), d.get("energy_j") is None)] += 1
    for (status, null), n in sorted(c.items()):
        rec = dict(row_type="energy_field", item="revision result.json energy_status", value=status,
                   energy_j_null=null, count=n)
        rows.append(rec)
        frag["energy_fields"].append(rec)


def main():
    sessions, ncond = [], {}
    for s in SYSTEMS:
        x, n = load(s)
        sessions += x
        ncond[s] = n
    rows = []
    frag = defaultdict(list)
    strong_scaling(sessions, rows, frag)
    consistency(sessions, rows, frag)
    resources(rows, frag)
    utilization(rows, frag)
    economics(rows, frag)
    focused(rows, frag)
    energy_fields(rows, frag)
    frag = dict(frag)
    frag["session_counts"] = {s: dict(conditions_rows=ncond[s],
                                      ok_sessions=sum(1 for x in sessions if x["system"] == s)) for s in SYSTEMS}
    frag["backend_availability_note"] = (
        "All four backends (loky, threading, dask, ray) and serial have strong-scaling data on both platforms in "
        "validation_4. The earlier inventory prose listed CPU-seconds only for loky and ray; dask values exist for both "
        "platforms, while threading CPU-seconds cannot be summed because the threading backend records only an "
        "overlapping process-wide CPU delta per task (cpu_measurement_scope).")
    write_csv(os.path.join(ANALYSIS, "cpu_metrics.csv"), rows,
              first=["row_type", "platform", "case", "boundary", "backend", "P", "T1_s", "TP_s", "speedup", "efficiency"])
    write_fragment("cpu_metrics", frag, src)
    for r in rows:
        if r["row_type"] == "strong_scaling" and r["case"] == "N=168,K=4" and r["P"] == 112:
            print(r["platform"][:10], r["boundary"], r["backend"], round(r["efficiency"], 3))
    for r in frag["crossover"]:
        print(r)
    print(frag["utilization"][-1])


if __name__ == "__main__":
    main()
