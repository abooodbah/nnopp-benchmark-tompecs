"""Allocation utilization and per-backend CPU/memory observations from the CPU-validity study (read-only).

1. Allocation utilization per original campaign: allocated node-s (budget_ledger elapsed_seconds x nodes)
   vs sum of session supervisor.process_lifecycle_seconds for session JSONs under results/<campaign>/
   (accepted = status 'ok'; failed sessions summed separately).
2. CPU/memory diagnostics for one case (default N=168, K=4) from validation_4 tasks.csv:
   - task process CPU s summed per session (scope: 'task process CPU delta including framework/background
     work'; threads share one process, so the threading value is a shared-process delta and not comparable),
   - peak RSS: max and sum over distinct worker ids of process_lifetime_peak_rss_bytes.
   These are NOT node utilization or energy efficiency.

Usage: python -I cpu_resource_inventory.py [ORIGINAL_ROOT]
"""
import csv
import gzip
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "raw" / "cpu_study"


def utilization():
    ledger = json.load(open(ROOT / "configs" / "budget_ledger.json"))
    print("campaign, system, state, nodes, elapsed_s, allocated_node_s, accounted_su, "
          "ok_sessions, ok_session_node_s, failed_sessions, failed_node_s, ok_fraction_of_allocated")
    tot = defaultdict(float)
    for j in ledger["jobs"]:
        if "job_id" not in j:
            continue
        camp = j["campaign"]
        d = ROOT / "results" / camp
        ok_n = ok_s = bad_n = bad_s = 0
        for f in glob.glob(str(d / "**" / "*.json"), recursive=True):
            if "_batches" in f:
                continue
            try:
                r = json.load(open(f))
            except Exception:
                continue
            if not isinstance(r, dict) or "supervisor" not in r:
                continue
            s = (r.get("supervisor") or {}).get("process_lifecycle_seconds")
            if s is None:
                continue
            if r.get("status") == "ok":
                ok_n += 1; ok_s += s
            else:
                bad_n += 1; bad_s += s
        alloc = j["elapsed_seconds"] * j["nodes"]
        sysname = j.get("system", "stampede3")
        frac = ok_s / alloc if alloc else float("nan")
        print(f"{camp}, {sysname}, {j['state']}, {j['nodes']}, {j['elapsed_seconds']}, {alloc}, "
              f"{j['accounted_su']:.4f}, {ok_n}, {ok_s:.1f}, {bad_n}, {bad_s:.1f}, {frac:.3f}")
        kind = camp.split("_")[0]
        for k, v in (("alloc", alloc), ("ok", ok_s), ("su", j["accounted_su"]), ("bad", bad_s)):
            tot[(sysname, kind, k)] += v
            tot[("all", "all", k)] += v
    print("\nTotals by system/kind: allocated node-s, accepted-session node-s, failed-session node-s, SU")
    keys = sorted({(a, b) for a, b, _ in tot})
    for a, b in keys:
        al, ok, bad, su = (tot[(a, b, k)] for k in ("alloc", "ok", "bad", "su"))
        print(f"{a:9s} {b:22s} alloc={al:9.0f} ok={ok:9.1f} failed={bad:7.1f} "
              f"ok/alloc={ok/al if al else float('nan'):.3f} SU={su:.4f}")


def cpu_memory(N=168, K=4):
    print(f"\nCPU/memory diagnostics, N={N} K={K} (equal-cohort mean of node means)")
    print("system, backend, P, task_cpu_s_per_session, max_worker_peak_rss_MB, "
          "sum_distinct_worker_peak_rss_MB, distinct_workers")
    for system in ("ls6", "stampede3"):
        path = ROOT / "results" / "analysis" / f"continuation_{system}_validation_4" / "tasks.csv"
        sess = defaultdict(lambda: {"cpu": 0.0, "peak": {}, "cohort": None})
        fh = open(path, encoding="utf-8") if path.exists() else gzip.open(str(path) + ".gz", "rt", encoding="utf-8")
        for r in csv.DictReader(fh):
            if r["status"] != "ok":
                continue
            uid = r["unit_id"]
            if not uid.startswith(f"n{N}_k{K}_"):
                continue
            key = (r["backend"], int(r["workers"]), r["record_id"])
            s = sess[key]
            s["cohort"] = r["cohort_id"]
            if r["process_cpu_seconds"]:
                s["cpu"] += float(r["process_cpu_seconds"])
            if r["process_lifetime_peak_rss_bytes"]:
                w = r["worker_id"] or r["pid"]
                s["peak"][w] = max(s["peak"].get(w, 0), int(r["process_lifetime_peak_rss_bytes"]))
        agg = defaultdict(lambda: defaultdict(list))
        for (be, P, _), s in sess.items():
            pk = list(s["peak"].values())
            agg[(be, P)][s["cohort"]].append((s["cpu"], max(pk) / 2**20, sum(pk) / 2**20, len(pk)))
        for (be, P), coh in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
            vals = [tuple(st.mean(v[i] for v in lst) for i in range(4)) for lst in coh.values()]
            m = [st.mean(v[i] for v in vals) for i in range(4)]
            print(f"{system}, {be}, {P}, {m[0]:.1f}, {m[1]:.0f}, {m[2]:.0f}, {m[3]:.0f}")


if __name__ == "__main__":
    utilization()
    cpu_memory()
