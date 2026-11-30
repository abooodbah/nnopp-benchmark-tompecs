# Read-only figures for two candidate usefulness definitions, A and B.
# A: U_m(P, W) = T_ref(W) / (P T_m(P, W)) or X_m(P, W) / (P X_ref(W)), one reference run, one stated configuration.
# B: max(0, 1 - (C + R_selected) / R_default).
# Reads computed_values.json and computed_values_cpu_defaults.json (this folder), usefulness_method_2026-11-22.json
# and analysis/gpu_ext2610.csv. Writes computed_values_reconsideration.txt and .json beside this script.
# Run: python -I compute_reconsideration.py
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
BASE = HERE.parents[2]
V1 = json.loads((HERE / "computed_values.json").read_text(encoding="utf-8"))
V2 = json.loads((HERE / "computed_values_cpu_defaults.json").read_text(encoding="utf-8"))
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
gext = list(csv.DictReader((BASE / "derived" / "gpu_ext2610.csv").open(encoding="utf-8")))
thr = {(r["lane"], int(r["scale"])): float(r["value"]) for r in gext if r["row_type"] == "throughput"}
OUT, LINES = {}, []
GM = [("ddp", "DDP"), ("fsdp2", "FSDP2"), ("megatron", "Megatron Core"), ("tp", "TP")]
LIBS = [("joblib", "Loky"), ("joblib_threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")]
LS6, SPR = "Lonestar6 (AMD EPYC 7763)", "Stampede3 SPR (Xeon Max 9480)"


def say(s=""):
    LINES.append(s)


def ci(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    h = 4.303 * sd / math.sqrt(n)
    return dict(mean=m, lo=m - h, hi=m + h)


def fm(d):
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


# ==== A on CPU: value at each worker count (strong scaling, case N=168, K=4, main campaign)
say("=== A on CPU, main campaign (analysis/cpu_metrics.csv through computed_values.json), case N=168, K=4 ===")
say("reference: the serial run of the same case on the same platform; configuration: the harness setting the paper reports")
OUT["A_cpu"] = {}
for plat, short in ((LS6, "Lonestar6"), (SPR, "Stampede3")):
    for name in ("Loky", "Threading", "Dask", "Ray"):
        row = {}
        for P in (14, 56, 112):
            c = V1["cpu_main"][f"{plat}|{name}|{P}"]
            row[P] = dict(session=c["complete"]["U_common"], steady=c["resident"]["U_common"],
                          E_sess_file=c["complete"]["E_file"])
        OUT["A_cpu"][f"{short}|{name}"] = row
        say(f"{short} {name}: complete session at 14, 56, 112 workers: "
            + ", ".join(f"{row[P]['session']:.3f}" for P in (14, 56, 112))
            + "; steady state: " + ", ".join(f"{row[P]['steady']:.3f}" for P in (14, 56, 112))
            + f"; stored E_sess at 112: {row[112]['E_sess_file']:.3f}")

# ==== A on GPU, W-small, Stampede3 H100: value at each GPU count (weak scaling, steady state)
say()
say("=== A on GPU, W-small, Stampede3 H100, October runs (analysis/gpu_ext2610.csv), steady-state tokens/s ===")
ref = thr[("Stampede3 H100 DDP (whole-run timing)", 1)]
say(f"reference: one-GPU PyTorch DDP, {ref:.0f} tokens/s")
S3 = [("DDP", "Stampede3 H100 DDP (whole-run timing)"), ("FSDP2", "Stampede3 H100 FSDP2"),
      ("Megatron Core", "Stampede3 H100 Megatron Core (fixed)"), ("JAX", "Stampede3 H100 JAX"),
      ("TP", "Stampede3 H100 TP (steps-window power)"), ("Pipeline parallelism", "Stampede3 H100 PP (microbatched, metered)")]
OUT["A_wsmall_s3"] = {"reference_tok_s": ref}
for m, lane in S3:
    row = {P: thr[(lane, P)] / (P * ref) for P in (1, 2, 4, 8) if (lane, P) in thr}
    own = {P: thr[(lane, P)] / (P * thr[(lane, 1)]) for P in (2, 4, 8) if (lane, P) in thr and (lane, 1) in thr}
    OUT["A_wsmall_s3"][m] = dict(U=row, E_own=own)
    say(f"{m}: U at " + ", ".join(f"{P} GPUs {v:.3f}" for P, v in row.items())
        + ("; own-reference efficiency at " + ", ".join(f"{P} {v:.3f}" for P, v in own.items()) if own else "; no one-stage run"))

# ==== A on GPU, W-large, Lonestar6 A100
say()
say("=== A on GPU, W-large, Lonestar6 A100, 11-22 runs (whole job, node-s); reference: one-GPU DDP of the same job ===")
G = use["gpu"]
q = G["ddp"]["job_node_s_per_candidate"]["1g_default"]["values"]
OUT["A_wlarge"] = {}
for g, name in GM:
    J = {c: v["values"] for c, v in G[g]["job_node_s_per_candidate"].items()}
    o = {"1": ci([a / b for a, b in zip(q, J["1g_default"])])}
    for n in (2, 3):
        for s in ("SYS", "default"):
            o[f"{n}_{s}"] = ci([a / (n * b) for a, b in zip(q, J[f"{n}g_{s}"])])
    OUT["A_wlarge"][g] = o
    say(f"{name}: 1 GPU {fm(o['1'])}; 2 GPUs direct copies {fm(o['2_SYS'])}, default {fm(o['2_default'])}; "
        f"3 GPUs direct copies {fm(o['3_SYS'])}, default {fm(o['3_default'])}")
say("October runs, steady-state tokens/s, reference one-GPU DDP "
    f"{thr[('Lonestar6 A100 W-large DDP', 1)]:.0f} tokens/s:")
refL = thr[("Lonestar6 A100 W-large DDP", 1)]
for m in ("DDP", "FSDP2", "Megatron Core", "TP"):
    parts = []
    for P in (1, 3, 6):
        for tag, lab in ((" (P2P)", "direct"), ("", "default")):
            k = (f"Lonestar6 A100 W-large {m}{tag}", P)
            if k in thr and not (P == 1 and tag):
                parts.append(f"{P} GPUs {lab if P > 1 else 'one device'} {thr[k] / (P * refL):.3f}")
    OUT["A_wlarge"][f"oct|{m}"] = parts
    say(f"{m}: " + ", ".join(parts))

# ==== values above 1
mx = sorted(((v["U"], k) for k, v in V1["archived"].items()), reverse=True)[:3]
say()
say("largest A values in all data: " + "; ".join(f"{u:.3f} ({k})" for u, k in mx))
top = max(u for k, v in OUT["A_wsmall_s3"].items() if isinstance(v, dict) for P, u in v["U"].items()
          if not (k == "DDP" and P == 1))
say(f"largest A value on the scorecard's GPU platform (Stampede3 H100, any scale, the reference run itself left out): {top:.3f}")
ja = thr[("Stampede3 H100 JAX", 4)]
say(f"JAX at 4 GPUs with the October reference {ja / (4 * ref):.3f}; with the archived single-device reference "
    f"{V1['oct']['wsmall_s3']['JAX']['U_archived_ref']:.3f}")
say("complete-session form at 4 Stampede3 H100 GPUs (1 s resolution): " + ", ".join(
    f"{m} {V1['oct']['wsmall_s3'][k]['U_sess']:.3f}" for m, k in (("DDP", "DDP"), ("TP", "TP"), ("FSDP2", "FSDP2"), ("JAX", "JAX"), ("Megatron Core", "Megatron Core"))))
OUT["A_max"] = dict(all_data=mx[0][0], where=mx[0][1], stampede3=top)

# ==== B: dependence on what was tested
say()
say("=== B: the same three-GPU runs with two measured testing costs ===")
say("C2 = the two calibration runs at three GPUs (default, direct copies). C5 = all five calibration runs of the")
say("11-22 job for that method (1 GPU, 2 GPUs x 2 settings, 3 GPUs x 2 settings). R_selected and R_default are unchanged.")
OUT["B_C"] = {}
for g, name in GM:
    o = V1["gpu_large"][g]["3g"]
    C2, C5 = o["C"], G[g]["C"]
    Rd, Rs = o["R_default"]["mean"], o["R_sel"]["mean"]
    p2, p5 = max(0.0, 1 - (C2 + Rs) / Rd), max(0.0, 1 - (C5 + Rs) / Rd)
    OUT["B_C"][g] = dict(C2=C2, C5=C5, payoff_C2=p2, payoff_C5=p5)
    say(f"{name} 3 GPUs: C2 {C2:.1f}, payoff {p2:.3f}; C5 {C5:.1f}, payoff {p5:.3f}")
say("CPU, Lonestar6, 112 slots: testing cost of the two-setting calibration (11-23) and of the worker-count calibration (11-22):")
for (b, name), k in zip(LIBS, ("joblib", "joblib_threading", "dask", "ray")):
    c2 = V2["cpu"][b]["end_to_end"]["C"]
    c4 = V1["cpu_reading1"][k]["C"]
    OUT["B_C"][b] = dict(C_two_settings=c2, C_worker_counts=c4)
    say(f"{name}: {c2:.1f} and {c4:.1f} node-s; payoff before the cap {V2['cpu'][b]['end_to_end']['noteC_unclamped']['mean']:.3f} "
        f"(11-23, two settings) and {V1['cpu_reading1'][k]['D5_unclamped']['mean']:.3f} (11-22, worker counts as candidates)")
say("B by scale, W-large: 2 GPUs " + ", ".join(f"{n} {V1['gpu_large'][g]['2g']['D5']['mean']:.3f}" for g, n in GM)
    + "; 3 GPUs " + ", ".join(f"{n} {V1['gpu_large'][g]['3g']['D5']['mean']:.3f}" for g, n in GM))

(HERE / "computed_values_reconsideration.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values_reconsideration.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
