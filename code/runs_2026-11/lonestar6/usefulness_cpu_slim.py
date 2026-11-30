"""Compact extract of the usefulness CPU result JSONs (run on Lonestar6, login node; reads only).

argv: results_dir out_json. Keeps status, config, start and finish stamps, every timing scalar and per-batch timing,
driver peak RSS and the first 3,000 characters of any error. Drops per-task records, ready lists and memory samples,
which make the larger files several MB each. The full files stay on /scratch.
"""
import glob
import json
import os
import sys

src, out_path = sys.argv[1:3]
out = {}
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    if f.endswith("cpu_results_slim.json"):
        continue
    try:
        j = json.load(open(f))
    except ValueError as e:
        out[os.path.basename(f)[:-5]] = {"status": "unreadable", "error": str(e)}
        continue
    out[os.path.basename(f)[:-5]] = {
        "status": j.get("status"), "config": j.get("config"), "started_utc": j.get("started_utc"),
        "finished_utc": j.get("finished_utc"), "timings": j.get("timings"), "supervisor": j.get("supervisor"),
        "batches": [dict({k: v for k, v in b.items() if k not in ("sidecar", "tasks")}, n_tasks=len(b.get("tasks") or []))
                    for b in j.get("batches", [])],
        "driver_peak_rss_bytes": (j.get("driver_memory") or {}).get("sampled_peak_rss_bytes"),
        "host": (j.get("runtime") or {}).get("hostname"),
        "package_versions": (j.get("runtime") or {}).get("package_versions"),
        "error": (j.get("error") or j.get("teardown_error") or "")[:3000] or None,
        "source_sha256": j.get("source_sha256"), "full_file_bytes": os.path.getsize(f)}
json.dump(out, open(out_path, "w"), indent=1)
print(len(out), "runs")
