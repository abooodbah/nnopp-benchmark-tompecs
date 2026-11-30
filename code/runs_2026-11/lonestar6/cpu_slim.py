"""Compact extract of the TOMPECS CPU result JSONs (run on Lonestar6). Keeps config, status, timestamps, every
scalar and per-batch timing; drops the per-task records of each batch, the per-process ready lists, driver memory samples and dataset hashes, which make
each file about 6 MB. The full files are archived unchanged under /work."""
import glob
import json
import os
import sys

src = sys.argv[1]
out = {}
for f in sorted(glob.glob(os.path.join(src, "n168_k4_*_112_r*.json"))):
    j = json.load(open(f))
    out[os.path.basename(f)[:-5]] = {
        "status": j.get("status"), "config": j.get("config"), "started_utc": j.get("started_utc"),
        "finished_utc": j.get("finished_utc"), "timings": j.get("timings"),
        "batches": [dict({k: v for k, v in b.items() if k not in ("sidecar", "tasks")}, n_tasks=len(b.get("tasks") or []))
                    for b in j.get("batches", [])],
        "driver_peak_rss_bytes": (j.get("driver_memory") or {}).get("sampled_peak_rss_bytes"),
        "source_sha256": j.get("source_sha256"), "config_sha256": j.get("config_sha256"),
        "full_file_bytes": os.path.getsize(f)}
json.dump(out, open(os.path.join(src, "cpu_results_slim.json"), "w"), indent=1)
print(len(out), "runs")
