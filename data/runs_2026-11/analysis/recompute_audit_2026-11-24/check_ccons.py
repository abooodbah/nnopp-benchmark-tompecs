# Read-only: C_cons at x4 = mean / max of the four platforms' weak efficiencies (v2_metrics.py line 350),
# with the archived Stampede3 H100 value (paper) and with the October value used by the scorecard.
# Run: python -I check_ccons.py > check_ccons.txt
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
r = list(csv.DictReader((BASE / "derived" / "gpu_performance.csv").open(encoding="utf-8")))
pick = {207: "Stampede3 H100", 209: "Rented H100 SXM (1 node)", 208: "Stampede3 PVC (native XCCL)", 221: "Lonestar6 A100"}
v = {}
for row, plat in pick.items():
    x = r[row - 2]
    assert x["platform"] == plat and x["row_type"] == "weak_efficiency", (row, x["platform"])
    v[plat] = float(x["value"])
    print(f"gpu_performance.csv row {row}: {plat} {x['from_ranks']} -> {x['to_ranks']} = {v[plat]:.4f}")
cons = lambda a: (sum(a) / len(a)) / max(a)
print(f"C_cons x4 with archived Stampede3 H100 {v['Stampede3 H100']:.4f}: {cons(list(v.values())):.4f} (NUMBERS_v2 cons_gpu.x4 0.9502)")
oct_ddp = 0.8676317842971732  # NUMBERS_v2.json line 1096 E_ss, gpu_ext2610.csv row 83
w = dict(v)
w["Stampede3 H100"] = oct_ddp
print(f"C_cons x4 with October Stampede3 H100 {oct_ddp:.4f}: {cons(list(w.values())):.4f}")
