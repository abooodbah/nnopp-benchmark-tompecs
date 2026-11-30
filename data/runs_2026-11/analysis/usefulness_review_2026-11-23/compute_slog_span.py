# Read-only check of the S_log column of the scorecard.
# Recomputes S_log from the per-scale efficiencies in analysis/gpu_performance.csv, analysis/gpu_ext2610.csv and
# analysis/cpu_metrics.csv with the rule of code/paper/v2_metrics.py (SLOG_RULE = "no_credit"; on GPU ladders a
# scale keeps its credit when the upper end of its 95% interval adds throughput over the best smaller scale), over
# the full ladder and over shorter, matched spans. Compares the full-ladder values with paper_values/generated/NUMBERS_v2.json.
# Writes computed_values_slog_span.txt and .json beside this script. Nothing else is written.
# Run: python -I compute_slog_span.py
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
perf = list(csv.DictReader((BASE / "derived" / "gpu_performance.csv").open(encoding="utf-8")))
ext = list(csv.DictReader((BASE / "derived" / "gpu_ext2610.csv").open(encoding="utf-8")))
cpu = list(csv.DictReader((BASE / "derived" / "cpu_metrics.csv").open(encoding="utf-8")))
N = json.loads((BASE.parent / "paper_values" / "generated" / "NUMBERS_v2.json").read_text(encoding="utf-8"))
OUT, LINES = {}, []


def say(s=""):
    LINES.append(s)


# per-scale efficiency (value, upper end of the 95% interval) keyed by lane and scale factor, with rank and node counts
EFF, META = {}, {}
for r in perf:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency") and r["estimator"] == "uniform":
        k = int(float(r["scale_factor"]))
        EFF.setdefault(("perf", r["platform"]), {})[k] = (float(r["value"]), float(r["ci_high"]))
        META.setdefault(("perf", r["platform"]), {})[k] = (r["from_ranks"], r["to_ranks"], r["from_nodes"], r["to_nodes"])
for r in ext:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency"):
        k = int(float(r["scale_factor"]))
        EFF.setdefault(("ext", r["lane"]), {})[k] = (float(r["value"]), float(r["ci_high"]))
# the scorecard's Stampede3 pipeline lane is the metered October ladder (v2_metrics.py lines 205 to 213)
PP_S3 = ("ext", "Stampede3 H100 PP (microbatched, metered)")


def slog(lane, kmax=None):
    """S_log from the smallest unit (factor 1, E = 1) to factor kmax, no-credit rule on the interval's upper end."""
    eff = {k: v for k, v in EFF[lane].items() if kmax is None or k <= kmax}
    best, pts = 1.0, [(1, 1.0)]
    for k in sorted(eff):
        e, hi = eff[k]
        pts.append((k, e if k * hi > best else 0.0))
        best = max(best, k * e)
    area = sum(0.5 * (a + b) * math.log2(pb / pa) for (pa, a), (pb, b) in zip(pts, pts[1:]))
    return area / math.log2(pts[-1][0]), [p for p, _ in pts], [p for p, e in pts if e == 0.0]


def show(label, lane, kmax=None):
    s, ks, zero = slog(lane, kmax)
    OUT.setdefault("slog", {})[f"{label}|{lane[1]}|{kmax}"] = dict(S_log=s, factors=ks, no_credit=zero)
    return s, ks, zero


def line(label, lane, kmax=None, note=""):
    s, ks, zero = show(label, lane, kmax)
    say(f"  {label}: {lane[1]}, factors {ks}{' (two points only)' if len(ks) == 2 and ks[-1] > 2 else ''}"
        f"{', no credit at ' + str(zero) if zero else ''}: S_log {s:.3f}{note}")
    return s


# ==== 1. reproduce the values behind the scorecard cells
say("=== 1. Full-ladder S_log recomputed, beside paper_v2/generated/NUMBERS_v2.json ===")
chk = [("perf", "Stampede3 H100"), ("perf", "Rented H100 SXM (1 node)"), ("perf", "Rented H100 SXM (2 nodes)"),
       ("perf", "Stampede3 PVC (native XCCL)"), ("perf", "Lonestar6 A100"), ("perf", "Rented H100 SXM TP (1 node)"),
       ("perf", "Rented H100 SXM TP (2 nodes)"), ("perf", "Stampede3 H100 TP")]
for lane in chk:
    s, ks, zero = show("full", lane)
    ref = N["scal_gpu"][lane[1]]["S_log"]
    m = META[lane]
    span = "; ".join(f"x{k}: {m[k][0]} to {m[k][1]} units, {m[k][3]} node(s)" for k in sorted(m))
    say(f"  {lane[1]}: {s:.4f} (file {ref:.4f}, diff {s - ref:+.1e}); {span}; no credit at {zero}")
for lab, lane, ref in (("FSDP2", ("ext", "Stampede3 H100 FSDP2"), N["ext2610"]["FSDP2"]["S_log"]),
                       ("JAX", ("ext", "Stampede3 H100 JAX"), N["ext2610"]["JAX"]["S_log"]),
                       ("Megatron Core (fixed)", ("ext", "Stampede3 H100 Megatron Core (fixed)"), N["gpu_cells"]["Megatron Core"]["S_log"]),
                       ("Megatron Core (as first run)", ("ext", "Stampede3 H100 Megatron Core"), N["ext2610"]["Megatron Core"]["S_log"]),
                       ("TP, October lane", ("ext", "Stampede3 H100 TP (steps-window power)"), N["ext2610"]["TP"]["S_log"]),
                       ("PP Stampede3", PP_S3, N["ext2610"]["PP"]["S_log"]),
                       ("PP Lonestar6", ("ext", "Lonestar6 A100 PP (microbatched, metered)"), N["pp_ls6"]["S_log"])):
    s, ks, zero = show("full", lane)
    say(f"  {lab}: {lane[1]}, factors {ks}: {s:.4f} (file {ref:.4f}, diff {s - ref:+.1e}); no credit at {zero}")
say("  scorecard cells in NUMBERS_v2.json (gpu_cells S_log): "
    + "; ".join(f"{k} {v['S_log']}" for k, v in N["gpu_cells"].items()))

# ==== 2. Stampede3 H100, one node
say()
say("=== 2. Stampede3 H100 on one node: 1 to 4 GPUs (2 doublings); pipeline 2 to 4 stages (1 doubling) ===")
A = {}
A["DDP"] = line("DDP, archived ladder (10 runs per scale)", ("perf", "Stampede3 H100"), 4)
A["DDP_oct"] = line("DDP, October runs (the runs behind the row's other cells)", ("ext", "Stampede3 H100 DDP (whole-run timing)"), 4)
A["FSDP2"] = line("FSDP2", ("ext", "Stampede3 H100 FSDP2"), 4)
A["Megatron Core"] = line("Megatron Core (fixed)", ("ext", "Stampede3 H100 Megatron Core (fixed)"), 4)
A["JAX"] = line("JAX", ("ext", "Stampede3 H100 JAX"), 4)
A["TP"] = line("TP, archived lane (the scorecard's)", ("perf", "Stampede3 H100 TP"), 4)
A["TP_oct"] = line("TP, October lane", ("ext", "Stampede3 H100 TP (steps-window power)"), 4)
A["PP"] = line("PP, metered October ladder (the scorecard's)", PP_S3, 2, " (factor 2 = 2 to 4 stages)")
A["PP_arch"] = line("PP, archived unmetered ladder", ("perf", "Stampede3 H100 PP (microbatched)"), 2)
OUT["one_node"] = A
say("the same six over 1 to 8 GPUs (two nodes), where measured:")
B8 = {"DDP": line("DDP, archived", ("perf", "Stampede3 H100"), 8), "FSDP2": line("FSDP2", ("ext", "Stampede3 H100 FSDP2"), 8),
      "Megatron Core": line("Megatron Core (as first run; the fixed runs stop at 4)", ("ext", "Stampede3 H100 Megatron Core"), 8),
      "JAX": line("JAX", ("ext", "Stampede3 H100 JAX"), 8), "PP": line("PP, 2 to 8 stages", PP_S3, 4)}
OUT["two_nodes"] = B8
cur = {"DDP": N["scal_gpu"]["Stampede3 H100"]["S_log"], "FSDP2": N["gpu_cells"]["FSDP2"]["S_log"],
       "Megatron Core": N["gpu_cells"]["Megatron Core"]["S_log"], "JAX": N["gpu_cells"]["JAX"]["S_log"],
       "TP": N["scal_gpu"]["Stampede3 H100 TP"]["S_log"], "PP": N["ext2610"]["PP"]["S_log"]}
order = lambda d: ", ".join(f"{k} {d[k]:.3f}" for k in sorted(d, key=lambda k: -d[k]))
say("order on Stampede3, values now behind the scorecard (mixed spans): " + order(cur))
say("order on Stampede3, one node (1 to 4; PP 2 to 4): " + order({k: A[k] for k in cur}))
say("gaps, mixed spans against one node: Megatron Core minus JAX "
    f"{cur['Megatron Core'] - cur['JAX']:.3f} / {A['Megatron Core'] - A['JAX']:.3f}; Megatron Core minus FSDP2 "
    f"{cur['Megatron Core'] - cur['FSDP2']:.3f} / {A['Megatron Core'] - A['FSDP2']:.3f}; DDP minus FSDP2 "
    f"{cur['DDP'] - cur['FSDP2']:.4f} / {A['DDP'] - A['FSDP2']:.4f}; over 1 to 8 with the first Megatron Core runs: "
    f"Megatron Core minus JAX {B8['Megatron Core'] - B8['JAX']:.3f}")

# ==== 3. matched number of doublings across platforms
say()
say("=== 3. Same number of doublings on every platform (each platform's smallest unit = factor 1) ===")
X = {"DDP": {}, "TP": {}, "PP": {}, "DDP8": {}, "TP8": {}}
say("data parallelism, 2 doublings (factor 1 to 4):")
for lane in (("perf", "Stampede3 H100"), ("perf", "Rented H100 SXM (1 node)"), ("perf", "Rented H100 SXM (2 nodes)"),
             ("perf", "Stampede3 PVC (native XCCL)"), ("perf", "Lonestar6 A100")):
    X["DDP"][lane[1]] = line("DDP", lane, 4)
say("data parallelism, 3 doublings (factor 1 to 8):")
for lane in (("perf", "Stampede3 H100"), ("perf", "Rented H100 SXM (1 node)"), ("perf", "Rented H100 SXM (2 nodes)"),
             ("perf", "Stampede3 PVC (native XCCL)"), ("perf", "Lonestar6 A100")):
    X["DDP8"][lane[1]] = line("DDP", lane, 8)
say("tensor parallelism, 2 doublings:")
for lane in (("perf", "Stampede3 H100 TP"), ("perf", "Rented H100 SXM TP (1 node)"), ("perf", "Rented H100 SXM TP (2 nodes)")):
    X["TP"][lane[1]] = line("TP", lane, 4)
say("tensor parallelism, 3 doublings (DeepSpeed H100 only; Stampede3 stops at 4 on one node):")
for lane in (("perf", "Rented H100 SXM TP (1 node)"), ("perf", "Rented H100 SXM TP (2 nodes)")):
    X["TP8"][lane[1]] = line("TP", lane, 8)
say("pipeline parallelism with eight microbatches, 1 doubling (2 to 4 stages):")
X["PP"]["Stampede3"] = line("PP", PP_S3, 2)
X["PP"]["Lonestar6"] = line("PP", ("ext", "Lonestar6 A100 PP (microbatched, metered)"), 2)
OUT["matched"] = X
rng = lambda d: f"{min(d.values()):.3f} to {max(d.values()):.3f}"
two = "Rented H100 SXM (2 nodes)"
say(f"ranges: DDP 2 doublings, all five native lanes {rng(X['DDP'])}; without the two-point DeepSpeed two-node lane "
    f"{rng({k: v for k, v in X['DDP'].items() if k != two})}; DDP 3 doublings {rng(X['DDP8'])}; "
    f"DDP full ladders (the scorecard) {min(N['gpu_cells']['DDP']['S_log']):.3f} to {max(N['gpu_cells']['DDP']['S_log']):.3f}")
say(f"        TP 2 doublings, all three lanes {rng(X['TP'])}; without the two-point two-node lane "
    f"{rng({k: v for k, v in X['TP'].items() if '2 nodes' not in k})}; PP 1 doubling {rng(X['PP'])}")

# ==== 4. CPU cells
say()
say("=== 4. CPU cells: Lonestar6, case N=168, K=4, complete session ===")
OUT["cpu"] = {}
for b in ("loky", "threading", "dask", "ray"):
    rows = sorted((int(r["P"]), float(r["efficiency"]), float(r["TP_s"]), float(r["T1_s"])) for r in cpu
                  if r["row_type"] == "strong_scaling" and r["platform"].startswith("Lonestar6") and r["case"] == "N=168,K=4"
                  and r["boundary"] == "complete" and r["backend"] == b)
    pts, best = [(1, 1.0)], rows[0][3]
    for P, E, T, _ in rows:
        pts.append((P, E if T < best else 0.0))
        best = min(best, T)
    full = sum(0.5 * (a + c) * math.log2(pb / pa) for (pa, a), (pb, c) in zip(pts, pts[1:])) / math.log2(pts[-1][0])
    p14 = pts[1:]
    from14 = sum(0.5 * (a + c) * math.log2(pb / pa) for (pa, a), (pb, c) in zip(p14, p14[1:])) / math.log2(p14[-1][0] / p14[0][0])
    ref = N["scal_cpu"][f"N=168,K=4|Lonestar6|{b}|complete"]["S_log"]
    OUT["cpu"][b] = dict(points=[p for p, _ in pts], from_serial=full, from_14=from14, file=ref)
    say(f"  {b}: points {[p for p, _ in pts]}; with the serial run as P = 1: {full:.4f} (file {ref:.4f}); from 14 workers only: {from14:.4f}")

# ==== 5. scaling exponent alpha = log2(k E_k) / log2(k) at two ladder lengths
say()
say("=== 5. Scaling exponent alpha at the end of a shorter and a longer ladder (same runs) ===")
OUT["alpha"] = {}
for lane in (("perf", "Stampede3 H100"), ("perf", "Rented H100 SXM (1 node)"), ("perf", "Rented H100 SXM (2 nodes)"),
             ("perf", "Stampede3 PVC (native XCCL)"), ("perf", "Lonestar6 A100"), ("ext", "Stampede3 H100 FSDP2"),
             ("ext", "Stampede3 H100 JAX")):
    al = {k: math.log2(k * EFF[lane][k][0]) / math.log2(k) for k in sorted(EFF[lane])}
    OUT["alpha"][lane[1]] = al
    filev = N.get("alpha", {}).get(lane[1])
    say(f"  {lane[1]}: " + ", ".join(f"to x{k}: {v:.3f}" for k, v in al.items())
        + (f"; file (full ladder) {filev:.3f}" if isinstance(filev, float) else ""))

# ==== 6. how large a difference in S_log is noise: interval ends, and a missing middle point
say()
say("=== 6. Size of noise in S_log over 1 to 4 on Stampede3 H100 ===")
CI = {}
for r in perf:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency") and r["estimator"] == "uniform":
        CI.setdefault(("perf", r["platform"]), {})[int(float(r["scale_factor"]))] = (float(r["ci_low"]), float(r["ci_high"]))
for r in ext:
    if r["row_type"] in ("weak_efficiency", "strong_efficiency"):
        CI.setdefault(("ext", r["lane"]), {})[int(float(r["scale_factor"]))] = (float(r["ci_low"]), float(r["ci_high"]))


def plain(points):
    return sum(0.5 * (a + c) * math.log2(pb / pa) for (pa, a), (pb, c) in zip(points, points[1:])) / math.log2(points[-1][0])


OUT["noise"] = {}
for lab, lane in (("DDP archived", ("perf", "Stampede3 H100")), ("FSDP2", ("ext", "Stampede3 H100 FSDP2")),
                  ("Megatron Core (fixed)", ("ext", "Stampede3 H100 Megatron Core (fixed)")), ("JAX", ("ext", "Stampede3 H100 JAX"))):
    mid = plain([(1, 1.0), (2, EFF[lane][2][0]), (4, EFF[lane][4][0])])
    lo = plain([(1, 1.0), (2, CI[lane][2][0]), (4, CI[lane][4][0])])
    hi = plain([(1, 1.0), (2, CI[lane][2][1]), (4, CI[lane][4][1])])
    two = plain([(1, 1.0), (4, EFF[lane][4][0])])
    OUT["noise"][lab] = dict(S_log=mid, from_interval_low_ends=lo, from_interval_high_ends=hi, without_x2_point=two)
    say(f"  {lab}: {mid:.3f}; from the low and high ends of the per-scale intervals {lo:.3f} to {hi:.3f}; without the x2 point {two:.3f}")
say(f"  DDP from Table VI's rounded efficiencies 0.90 and 0.89: {plain([(1, 1.0), (2, 0.90), (4, 0.89)]):.4f}")

(HERE / "computed_values_slog_span.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values_slog_span.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
