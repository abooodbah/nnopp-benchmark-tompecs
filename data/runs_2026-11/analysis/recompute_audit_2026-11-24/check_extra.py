# Read-only follow-up checks of the recomputation.
# Run: python -I check_extra.py > check_extra.txt
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
T = {2: 4.303, 4: 2.776, 5: 2.571}


def ci(v):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    h = T[n - 1] * sd / math.sqrt(n)
    return f"{m:.3f} [{m - h:.3f}, {m + h:.3f}]"


print("=== 1. 11-19 JSON summary keys for W-large (E3, retention, energy ratio) ===")
d = json.loads((AT / "results_tompecs_2026-11-19.json").read_text(encoding="utf-8"))
for m in ("ddp", "fsdp2", "megatron", "tp"):
    e = d["gpu"]["W-large"][m]
    out = []
    for k in ("E3_SYS", "E3_default", "rho3_SYS", "energy_ratio3_SYS"):
        if k in e and isinstance(e[k], dict) and "mean" in e[k]:
            out.append(f"{k} {e[k]['mean']:.4f} [{e[k].get('lo', float('nan')):.4f}, {e[k].get('hi', float('nan')):.4f}]")
    print(f"{m}: " + "; ".join(out))

print()
print("=== 2. 11-22 W-large E3 on 3 GPUs, own one-GPU base, paired by position in the values lists (n=3, t=4.303) ===")
u = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
runs = u["runs"]["gpu"]
print(f"gpu run row keys: {sorted(runs[0])}")
for m in ("ddp", "fsdp2", "megatron", "tp"):
    t = u["gpu"][m]["tok_s_per_candidate"]
    one = t["1g_default"]["values"]
    for cand in ("3g_SYS", "3g_default", "2g_SYS", "2g_default"):
        if cand in t:
            n = 3 if cand.startswith("3") else 2
            e = [a / (n * b) for a, b in zip(t[cand]["values"], one)]
            print(f"{m} {cand}: E{n} {ci(e)}")
    # check the pairing by round from the run rows
    rr = [r for r in runs if r.get("method") == m and r.get("phase") == "reuse"]
    if rr:
        print(f"  {m} reuse rows: " + ", ".join(f"{r.get('candidate', r.get('run_id'))} {r.get('round')} {r.get('tok_s'):.0f}" for r in rr[:8]))

print()
print("=== 3. Tex 618: steady-state efficiency at 112 workers over the 0.75 ceiling (analysis/cpu_metrics.csv) ===")
cm = list(csv.DictReader((BASE / "derived" / "cpu_metrics.csv").open(encoding="utf-8")))
for r in cm:
    if r["row_type"] == "strong_scaling" and r["case"] == "N=168,K=4" and r["boundary"] == "resident" and r["P"] == "112":
        print(f"{r['platform']} {r['backend']}: E_ss {float(r['efficiency']):.4f}; over 0.75 {float(r['efficiency']) / 0.75:.3f}")

print()
print("=== 4. Tex 586: retention rho = (T1_sess / T1_ss) x (T_ss / T_sess), Lonestar6, 112 workers ===")
print("Paper values from tab_cpu_perf (T1_ss 236.85, T1_sess 952.44); 11-19 values from cpu_runs_2026-11-19.csv means.")
k = 952.44 / 236.85
paper = {"loky": (4.12, 23.22), "threading": (4.71, 26.66), "dask": (4.60, 28.16), "ray": (4.27, 35.80)}
c19 = {"loky": (4.123, 27.10), "threading": (4.729, 29.86), "dask": (4.592, 32.58), "ray": (4.268, 41.09)}
for b in paper:
    print(f"{b}: paper rho {k * paper[b][0] / paper[b][1]:.3f}; with the 11-19 T_ss and T_sess and the paper's serial times {k * c19[b][0] / c19[b][1]:.3f}")

print()
print("=== 5. Dask complete session on Table V workload, extrapolated with the 11-23 default/benchmark ratio (not measured) ===")
print(f"28.16 x 27.15 / 31.05 = {28.16 * 27.15 / 31.05:.2f} s (threading 26.66, Loky 23.22, Ray 35.80 in tab_cpu_perf)")
