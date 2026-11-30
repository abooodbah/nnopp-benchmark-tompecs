# Read-only: why the W-large three-GPU values moved between October, 11-19 and 11-22.
# Compares the one-GPU base and the three-GPU throughput of each method across the three campaigns.
# Run: python -I check_moved.py > check_moved.txt
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
T = {2: 4.303, 4: 2.776, 5: 2.571}


def ci(v, p=0):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    h = T[n - 1] * sd / math.sqrt(n)
    return f"{m:.{p}f} [{m - h:.{p}f}, {m + h:.{p}f}] (CV {sd / m:.3f}, n={n})"


ext = list(csv.DictReader((BASE / "derived" / "gpu_ext2610.csv").open(encoding="utf-8")))
octv = lambda row: float(ext[row - 2]["value"])
OCT = {  # gpu_ext2610.csv rows (header = row 1): one GPU, three GPUs default, three GPUs direct
    "ddp": (115, 117, 198), "fsdp2": (126, 128, 209), "megatron": (137, 139, 220), "tp": (148, 150, 231)}
g19 = {r["run_id"]: r for r in csv.DictReader((AT / "gpu_runs_2026-11-19.csv").open(encoding="utf-8"))}
u22 = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
R6 = [f"r0{i}" for i in range(1, 7)]
print("tokens/s: October (gpu_ext2610.csv row, mean of 3 runs) | 11-19 (gpu_runs_2026-11-19.csv) | 11-22 (usefulness_method_2026-11-22.json)")
for m, (r1, rd, rs) in OCT.items():
    one19 = [float(g19[f"p2_large_{m}_1g_default_{r}"]["tok_s"]) for r in R6]
    sys19 = [float(g19[f"p3_large_{m}_3g_SYS_{r}"]["tok_s"]) for r in R6]
    dfl19 = [float(g19[f"p4_large_{m}_3g_default_{r}"]["tok_s"]) for r in R6 if f"p4_large_{m}_3g_default_{r}" in g19]
    t22 = u22["gpu"][m]["tok_s_per_candidate"]
    print(f"{m}:")
    print(f"  one GPU:           Oct {octv(r1):.0f} (row {r1}) | 11-19 {ci(one19)} | 11-22 {ci(t22['1g_default']['values'])}")
    print(f"  3 GPUs default:    Oct {octv(rd):.0f} (row {rd}) | 11-19 {ci(dfl19)} | 11-22 {ci(t22['3g_default']['values'])}")
    print(f"  3 GPUs direct:     Oct {octv(rs):.0f} (row {rs}) | 11-19 {ci(sys19)} | 11-22 {ci(t22['3g_SYS']['values'])}")
    sop = [float(g19[f"p2_large_{m}_1g_default_{r}"]["share_of_peak"]) for r in R6]
    print(f"  share of peak, one GPU, 11-19: {ci(sop, 3)}")
print()
print("October own-base E3 (gpu_ext2610.csv weak_efficiency rows; value, run_min, run_max):")
for lab, row in (("DDP default", 118), ("FSDP2 default", 129), ("Megatron Core default", 140), ("TP default", 151),
                 ("DDP direct", 199), ("FSDP2 direct", 210), ("Megatron Core direct", 221), ("TP direct", 232)):
    x = ext[row - 2]
    assert x["row_type"] == "weak_efficiency" and x["to_scale"] == "3", (row, x["row_type"], x["to_scale"])
    print(f"  {lab} (row {row}): {float(x['value']):.4f}, runs {float(x['run_min']):.4f} to {float(x['run_max']):.4f}")
print()
k = sorted(u22["gpu"]["fsdp2"].keys())
print(f"11-22 gpu summary keys for fsdp2: {k}")
print(f"11-22 gpu run row keys: {sorted(u22['runs']['gpu'][0].keys())}")
print("energy field present in 11-22 GPU records: "
      f"{any('energ' in kk.lower() or 'j_per' in kk.lower() or 'joule' in kk.lower() for kk in list(u22['runs']['gpu'][0].keys()) + k)}")
