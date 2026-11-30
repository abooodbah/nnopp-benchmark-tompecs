# Read-only: list the throughput and session rows of data/derived/gpu_ext2610.csv.
# Run: python -I dump_gpu_ext.py > dump_gpu_ext.txt
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
rows = list(csv.DictReader((BASE / "derived" / "gpu_ext2610.csv").open(encoding="utf-8")))
print("row_index | lane | scale | nodes | n_runs | value | tokens_per_step | measured_steps | ci_low_thr | ci_high_thr | file")
for i, r in enumerate(rows):
    if r["row_type"] == "throughput":
        print(f"{i + 2} | {r['lane']} | {r['scale']} | {r['nodes']} | {r['n_runs']} | {float(r['value']):.1f} | "
              f"{r['tokens_per_step']} | {r['measured_steps']} | {r['ci_low_thr']} | {r['ci_high_thr']} | {r['file']}")
print()
print("session rows: row_index | lane | scale | T_sess_s | E_sess")
for i, r in enumerate(rows):
    if r["row_type"] == "session":
        print(f"{i + 2} | {r['lane']} | {r['scale']} | {r['T_sess_s']} | {r['E_sess']}")
print()
print("weak/strong efficiency rows: row_index | row_type | lane | from | to | value | ci_low | ci_high | run_min | run_max")
for i, r in enumerate(rows):
    if r["row_type"] in ("weak_efficiency", "strong_efficiency"):
        print(f"{i + 2} | {r['row_type']} | {r['lane']} | {r['from_scale']} | {r['to_scale']} | {r['value']} | {r['ci_low']} | {r['ci_high']} | {r['run_min']} | {r['run_max']}")
