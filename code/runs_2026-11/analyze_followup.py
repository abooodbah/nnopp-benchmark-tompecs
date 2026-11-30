"""Analysis of the 2026-11-19 follow-up jobs (3595974: cause of the FSDP2 spread, on c301-004; 3595975: W-xl step split
into compute and exchange, on c301-002). Reads runs_2026-11/results/lonestar6/tompecs_followup/gpu_followup/ and the
main runs' JSON for comparison; writes only analysis_tompecs/followup_2026-11-19.{json,md} and
analysis_tompecs/gpu_followup_runs_2026-11-19.csv. Intervals are Student-t 95% across runs.
"""
import csv
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = HERE.parents[1] / "data" / "runs_2026-11" / "lonestar6" / "tompecs_followup" / "gpu_followup"
OUT = HERE.parents[1] / "data" / "runs_2026-11" / "analysis"
MAIN = json.loads((OUT / "results_tompecs_2026-11-19.json").read_text(encoding="utf-8"))
PRED = json.loads((HERE / "lonestar6" / "prediction_inputs_2026-11-19.json").read_text(encoding="utf-8"))
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}
SLOW_MS = 300.0  # October's slowest FSDP2 one-GPU step: 270 ms in the 30-step runs, 327 ms once in 200 steps


def tq(df):
    return T95.get(df) or T95[min(T95, key=lambda k: abs(k - df))]


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return dict(n=0)
    m = st.mean(xs)
    if n == 1:
        return dict(n=1, mean=m, values=xs)
    h = tq(n - 1) * st.stdev(xs) / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, values=xs)


def diff_ci(a, b):
    """Welch interval for mean(a) - mean(b)."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se else len(a) + len(b) - 2
    d = st.mean(a) - st.mean(b)
    h = tq(round(df)) * se
    return dict(diff=d, lo=d - h, hi=d + h, df=df)


def fmt(c, p=3):
    if not c or c.get("n", 0) == 0:
        return "n/a"
    if c["n"] == 1:
        return f"{c['mean']:.{p}g} (n=1)"
    return f"{c['mean']:.{p}g} [{c['lo']:.{p}g}, {c['hi']:.{p}g}] (n={c['n']})"


R = {"jobs": {}, "fsdp2_cause": {}, "wxl_split": {}}
runs, lx = {}, {}
if (G / "run_summary.csv").exists():
    for r in csv.DictReader(open(G / "run_summary.csv", newline="")):
        if r["run_id"] in runs and runs[r["run_id"]]["status"] in "NC" and r["status"] not in "NC":
            continue
        runs[r["run_id"]] = r
if (G / "launch_exit.csv").exists():
    lx = {r["run_id"]: r for r in csv.DictReader(open(G / "launch_exit.csv", newline=""))}


def steps(rid):
    p = G / "steps" / f"steps_{rid}.csv"
    if not p.exists():
        return []
    return [dict(idx=int(s["step_idx"]), warm=s["is_warmup"] == "1", ms=float(s["step_ms"]),
                 loss=float(s["loss"]) if s["loss"] else None) for s in csv.DictReader(open(p, newline=""))]


def m(rid, drop_last=0):
    r = runs.get(rid)
    if not r or r["status"] not in "NC":
        return None
    ss = [s for s in steps(rid) if not s["warm"]]
    if drop_last:
        ss = ss[:-drop_last]
    if not ss:
        return None
    ms = sorted(s["ms"] for s in ss)
    tok = int(r["tokens_per_step"])
    L = lx.get(rid, {})
    sess = (int(L["t_exit_ns"]) - int(L["t_launch_ns"])) / 1e9 if L else None
    all_steps = steps(rid)
    return dict(tok_s=tok * len(ss) / (sum(ms) / 1e3), step_ms_median=ms[len(ms) // 2], step_ms_p95=ms[int(0.95 * (len(ms) - 1))],
                step_ms_max=ms[-1], slow_share=sum(x > SLOW_MS for x in ms) / len(ms), n=len(ms),
                startup_s=(int(r["t_warmup_start"]) - int(r["t_session_start"])) / 1e9,
                session_s=sess, sess_tok_s=tok * len(all_steps) / sess if sess else None, host=r["host"],
                alloc=float(r["peak_mem_alloc_gib"]))


# ---------------------------------------------------------------- per-run rows
rows = []
for rid, L in lx.items():
    r, x = runs.get(rid, {}), m(rid)
    rows.append(dict(run_id=rid, job_id=L["job_id"], phase=L["phase"], round=L["round"], method=L["method"],
                     gpus=L["gpus"], nccl=L["nccl_p2p_level"], power_log=L["power_log"], harness_args=L["harness_args"],
                     status=r.get("status", ""), host=L["host"],
                     launch_to_exit_s=f"{(int(L['t_exit_ns']) - int(L['t_launch_ns'])) / 1e9:.1f}",
                     startup_s=f"{x['startup_s']:.1f}" if x else "", tok_s=f"{x['tok_s']:.0f}" if x else "",
                     step_ms_median=f"{x['step_ms_median']:.1f}" if x else "", step_ms_p95=f"{x['step_ms_p95']:.1f}" if x else "",
                     step_ms_max=f"{x['step_ms_max']:.1f}" if x else "", slow_steps_share=f"{x['slow_share']:.3f}" if x else "",
                     peak_alloc_gib=f"{x['alloc']:.2f}" if x else "", failure=r.get("failure_class", "")))
if rows:
    with open(OUT / "gpu_followup_runs_2026-11-19.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
R["runs"] = rows
R["status_counts"] = {k: sum(1 for x in rows if x["status"] == k) for k in "NCUX"}

# ---------------------------------------------------------------- job 1: FSDP2 cause
cells = defaultdict(list)
for rid in runs:
    if rid.startswith("f1_large_fsdp2_1g_default_"):
        key = rid[len("f1_large_fsdp2_1g_default_"):-4]  # rbstep_log, rbend_nolog, ...
        x = m(rid)
        if x:
            cells[key].append(x)
F = R["fsdp2_cause"]
F["cells"] = {k: dict(tok_s=ci([x["tok_s"] for x in v]), slow_share=ci([x["slow_share"] for x in v]),
                      step_ms_median=ci([x["step_ms_median"] for x in v]), step_ms_max=ci([x["step_ms_max"] for x in v]),
                      hosts=sorted({x["host"] for x in v})) for k, v in sorted(cells.items())}


def pool(pred):
    return [x["tok_s"] for k, v in cells.items() if pred(k) for x in v]


F["readback_effect_tok_s"] = diff_ci(pool(lambda k: k.startswith("rbend")), pool(lambda k: k.startswith("rbstep")))
F["logger_effect_tok_s"] = diff_ci(pool(lambda k: k.endswith("nolog")), pool(lambda k: k.endswith("_log")))
F["all_runs_tok_s"] = ci(pool(lambda k: True))
F["main_runs_c301_002"] = {k: MAIN["gpu"]["W-large"][k]["1gpu"] for k in ("fsdp2", "ddp")}
F["october_c301_004_tok_s"] = PRED["inputs"]["W_large_FSDP2_1gpu_tok_s_runs"]


def series(prefix, drop_last=0):
    out = defaultdict(list)
    for rid in runs:
        if rid.startswith(prefix):
            x = m(rid, drop_last)
            if x:
                out[rid[len(prefix):-4]].append((rid[-3:], x))
    return out


ddp = series("f2_large_ddp_1g_default_")
F["ddp_1gpu"] = {k: dict(tok_s=ci([x["tok_s"] for _, x in v]), slow_share=ci([x["slow_share"] for _, x in v]))
                 for k, v in ddp.items()}
f3 = series("f3_large_fsdp2_3g_SYS_")
one = {rnd: x for rnd, x in [(rid[-3:], m(rid)) for rid in runs if rid.startswith("f1_large_fsdp2_1g_default_rbstep_log_")] if x}
one_off = {rnd: x for rnd, x in [(rid[-3:], m(rid)) for rid in runs if rid.startswith("f1_large_fsdp2_1g_default_rbend_nolog_")] if x}
F["fsdp2_3gpu_SYS"] = {}
for k, v in f3.items():
    base = one if k == "rbstep_log" else one_off
    F["fsdp2_3gpu_SYS"][k] = dict(tok_s=ci([x["tok_s"] for _, x in v]), slow_share=ci([x["slow_share"] for _, x in v]),
                                  E3_paired=ci([x["tok_s"] / (3 * base[rnd]["tok_s"]) for rnd, x in v if rnd in base]))
meg = {}
for g in ("3g_SYS", "1g_default"):
    meg[g] = {rid[-3:]: m(rid) for rid in runs if rid.startswith(f"f4_large_megatron_{g}_") and m(rid)}
rho, s1, s3 = [], [], []
for rnd in sorted(set(meg["3g_SYS"]) & set(meg["1g_default"])):
    a, b = meg["3g_SYS"][rnd], meg["1g_default"][rnd]
    s1.append(b["startup_s"])
    s3.append(a["startup_s"])
    e_ss, e_sess = a["tok_s"] / (3 * b["tok_s"]), a["sess_tok_s"] / (3 * b["sess_tok_s"])
    rho.append(e_sess / e_ss)
F["megatron_order_flip"] = dict(startup_1gpu_s=ci(s1), startup_3gpu_s=ci(s3), retention=ci(rho),
                                note="3 GPUs ran before 1 GPU in every round; in the main runs 1 GPU ran first and took "
                                     "71 to 73 s to start against 44 to 48 s on 3 GPUs")

# ---------------------------------------------------------------- job 2: W-xl split
S = R["wxl_split"]
sp = {}
for f in glob.glob(str(G / "split" / "*.json")):
    sp[Path(f).stem] = json.loads(Path(f).read_text(encoding="utf-8"))
comp = [v for k, v in sp.items() if k.startswith("s1_compute_xl")]
S["compute"] = dict(fwd_bwd_s=ci([v["fwd_bwd_s_mean"] for v in comp]), adamw_third_shard_s=ci([v["adamw_third_shard_s_mean"] for v in comp]),
                    compute_per_step_s=ci([v["compute_per_step_s"] for v in comp]),
                    peak_alloc_gib=ci([v["peak_alloc_gib_fwd_bwd"] for v in comp]),
                    assumed_in_prediction_s=PRED["inputs"]["t_compute_s"], hosts=sorted({v["host"] for v in comp}))
for nc in ("SYS", "default"):
    cs = [v for k, v in sp.items() if k.startswith(f"s2_coll_xl_{nc}")]
    if not cs:
        continue
    lab = defaultdict(list)
    for v in cs:
        for o in v["results"]:
            lab[o["label"]].append(o)
    S[f"coll_{nc}"] = dict(
        per_label={k: dict(bytes=v[0]["bytes"], op=v[0]["op"], seconds=ci([o["seconds"] for o in v]),
                           busbw_GBps=ci([o["busbw_GBps"] for o in v])) for k, v in lab.items()},
        exchange_per_step_s_if_serial=ci([v["exchange_per_step_s_if_serial"] for v in cs]),
        block_params=cs[0]["block_params"], root_params=cs[0]["root_params"], nccl=cs[0].get("nccl"),
        hosts=sorted({v["host"] for v in cs}))
S["probe_october_busbw_GBps"] = {k: [b / 1e9 for b in v] for k, v in PRED["inputs"]["bus_bandwidth_Bps"].items()}
prof = []
for rid in runs:
    if rid.startswith("g2_xl_fsdp2_3g_SYS_prof_"):
        ks = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(G / "runs" / rid / "kernel_split_rank*.json")))]
        x = m(rid, drop_last=5)
        prof.append(dict(run=rid, unprofiled=x, ranks=ks))
S["profiled_runs"] = prof
if prof:
    def pr(key):
        return ci([st.mean(k[key] for k in p["ranks"]) for p in prof if p["ranks"]])
    S["profile_mean_over_ranks"] = {k: pr(k) for k in ("profiled_steps_wall_s", "gpu_span_s", "comm_busy_s", "other_busy_s",
                                                        "overlap_s", "comm_exposed_s", "gpu_idle_s")}
    S["unprofiled_step_s"] = ci([3072 / p["unprofiled"]["tok_s"] for p in prof if p["unprofiled"]])
S["main_runs_step_s_SYS"] = MAIN["gpu"]["W-xl"]["SYS"]["step_s"]
if comp and "coll_SYS" in S:
    c, e = S["compute"]["compute_per_step_s"]["mean"], S["coll_SYS"]["exchange_per_step_s_if_serial"]["mean"]
    S["reconstruction_SYS"] = dict(compute_s=c, exchange_s=e, step_no_overlap_s=c + e, E_no_overlap=c / (c + e),
                                   bytes_per_gpu_per_step_in_prediction=PRED["inputs"]["bytes_sent_per_gpu_per_step"])
if comp and "coll_default" in S:
    c, e = S["compute"]["compute_per_step_s"]["mean"], S["coll_default"]["exchange_per_step_s_if_serial"]["mean"]
    S["reconstruction_default"] = dict(compute_s=c, exchange_s=e, step_no_overlap_s=c + e, E_no_overlap=c / (c + e))
# ---------------------------------------------------------------- job 3: longer W-xl runs
long = []
for rid in sorted(runs):
    if rid.startswith("g3_xl_fsdp2_3g_SYS_long_"):
        x, ss = m(rid), steps(rid)
        lo = [s["loss"] for s in ss if s["loss"] is not None]
        if x and lo:
            pk = max(range(len(lo)), key=lambda i: lo[i])
            long.append(dict(run=rid, tok_s=x["tok_s"], step_s=3072 / x["tok_s"], loss_first=lo[0], loss_peak=lo[pk],
                             loss_peak_step=pk + 1, loss_last=lo[-1], last_below_first=lo[-1] < lo[0],
                             first_step_below_first=next((i + 1 for i in range(1, len(lo)) if lo[i] < lo[0]), None)))
S["long_runs"] = dict(runs=long, tok_s=ci([x["tok_s"] for x in long]), step_s=ci([x["step_s"] for x in long]),
                      E_vs_assumed_compute=ci([PRED["inputs"]["t_compute_s"] / x["step_s"] for x in long]),
                      last_below_first=[x["last_below_first"] for x in long])
(OUT / "followup_2026-11-19.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")

# ---------------------------------------------------------------- short markdown
L = ["# Follow-up jobs: analysis (2026-11-19)", "", "Intervals are Student-t 95%: mean [low, high] (n runs).", "",
     f"Status counts: {R['status_counts']}", "", "## FSDP2 on one GPU, node c301-004", "",
     "| Cell | Tokens/s | Share of steps > 300 ms | Median step ms | Slowest step ms |", "|---|---|---|---|---|"]
for k, v in F["cells"].items():
    L.append(f"| {k} | {fmt(v['tok_s'], 4)} | {fmt(v['slow_share'], 2)} | {fmt(v['step_ms_median'], 4)} | {fmt(v['step_ms_max'], 4)} |")
L += ["", f"Readback effect (end minus step), tokens/s: {F['readback_effect_tok_s']}",
      f"Power-log effect (off minus on), tokens/s: {F['logger_effect_tok_s']}",
      f"All 16 runs: {fmt(F['all_runs_tok_s'], 4)}; October on c301-004: {F['october_c301_004_tok_s']}", "",
      "DDP one GPU: " + "; ".join(f"{k} {fmt(v['tok_s'], 4)}, slow share {fmt(v['slow_share'], 2)}" for k, v in F["ddp_1gpu"].items()),
      "", "FSDP2 three GPUs, direct copies: " + "; ".join(
          f"{k} tok/s {fmt(v['tok_s'], 4)}, E3 {fmt(v['E3_paired'], 3)}, slow share {fmt(v['slow_share'], 2)}"
          for k, v in F["fsdp2_3gpu_SYS"].items()), "",
      f"Megatron Core with 3 GPUs first: start-up 1 GPU {fmt(F['megatron_order_flip']['startup_1gpu_s'])} s, "
      f"3 GPUs {fmt(F['megatron_order_flip']['startup_3gpu_s'])} s, retention {fmt(F['megatron_order_flip']['retention'])}", "",
      "## W-xl step split, node c301-002", "",
      f"Compute on one GPU (forward + backward, bf16, 1,024 tokens): {fmt(S['compute']['fwd_bwd_s'], 4)} s; AdamW on a "
      f"one-third shard: {fmt(S['compute']['adamw_third_shard_s'], 3)} s; total {fmt(S['compute']['compute_per_step_s'], 4)} s "
      f"(prediction assumed {S['compute']['assumed_in_prediction_s']:.3f} s)", ""]
for nc in ("SYS", "default"):
    c = S.get(f"coll_{nc}")
    if not c:
        continue
    L += [f"Collectives, {nc}: exchange per step if serial {fmt(c['exchange_per_step_s_if_serial'], 4)} s", "",
          "| Label | Bytes | Seconds | Bus GB/s |", "|---|---|---|---|"]
    for k, v in c["per_label"].items():
        L.append(f"| {k} | {v['bytes']:,} | {fmt(v['seconds'], 4)} | {fmt(v['busbw_GBps'], 3)} |")
    L.append("")
for k in ("reconstruction_SYS", "reconstruction_default"):
    if k in S:
        L.append(f"{k}: " + ", ".join(f"{a} {b:.4g}" for a, b in S[k].items()))
if "profile_mean_over_ranks" in S:
    L += ["", "Profiled W-xl FSDP2 runs (per step, mean over ranks): " + "; ".join(
        f"{k} {fmt(v, 4)}" for k, v in S["profile_mean_over_ranks"].items()),
          f"Unprofiled steps of the same runs: {fmt(S['unprofiled_step_s'], 4)} s per step"]
if long:
    L += ["", f"Longer W-xl runs (5 + 150 steps, direct copies): tokens/s {fmt(S['long_runs']['tok_s'], 4)}, step "
          f"{fmt(S['long_runs']['step_s'], 4)} s; loss first / peak (step) / last / first step below the first: " + "; ".join(
              f"{x['loss_first']:.3f} / {x['loss_peak']:.3f} ({x['loss_peak_step']}) / {x['loss_last']:.3f} / {x['first_step_below_first']}"
              for x in long)]
(OUT / "followup_2026-11-19.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
