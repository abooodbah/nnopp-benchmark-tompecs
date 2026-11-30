"""Analysis of the Dask default rerun.

Reads only:
  runs_2026-11/results/lonestar6/dask_default_rerun/
  runs_2026-11/lonestar6/prediction_dask_default_rerun_2026-11-24.{md,sha256} and the harness copy (for its sha256)
  analysis/cpu_metrics.csv                             (the campaign values behind Table V, for the bridge check)
  runs_2026-11/results/lonestar6/cpu_defaults/         (the 11-23 sessions at N=168, K=4, for the consistency line)
Writes only runs_2026-11/analysis_tompecs/dask_default_rerun_2026-11-24.{json,md}.

With --from-11-23 it reads only the 11-23 records and cpu_metrics.csv, prints the same statistics for the three 11-23
rounds (pairs r01 to r03, reference = the campaign's serial T_1 because that job had no serial session) and writes
nothing. That mode is the local dry run of this script.

Definitions (windows as analysis/scripts/cpu_metrics.py, docstring lines 13 to 16):
  T_ss    one session's steady-state time per batch: mean of timings.resident_batch_seconds (batches 2..K).
  T_sess  one session's complete-session time: timings.end_to_end_seconds (fresh process launch to exit).
  Pair    one default (14 x 8) and one 112 x 1 session with the same pair index, both ok, in the same Slurm job.
  D_W     mean over pairs of T_W(default) - T_W(112 x 1); Q_W mean over pairs of T_W(default) / T_W(112 x 1).
  U       T_ref,ss / (P T_ss) at P = 112 task slots; T_ref,ss is T_ss of the same job's serial session.
  E_sess  T_ref,sess / (P T_sess); rho = E_sess / U.
  Intervals are Student-t 95% over pairs or sessions. The serial reference is one session and is held fixed, so the
  interval of U comes from the interval of T_ss alone.
A failed run is listed and excluded; it is never filled.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
BASE = RUNS.parent
D = BASE.parent / "data" / "runs_2026-11" / "lonestar6" / "dask_default_rerun"
D1123 = BASE.parent / "data" / "runs_2026-11" / "lonestar6" / "cpu_defaults" / "cpu_defaults"
CPU_METRICS = BASE.parent / "data" / "derived" / "cpu_metrics.csv"
OUT = BASE.parent / "data" / "runs_2026-11" / "analysis"
STEM = "dask_default_rerun_2026-11-24"
PRED = HERE / "prediction_dask_default_rerun_2026-11-24.md"
HARNESS = HERE / "benchmark_harness_cputime_settings.py"
P = 112
NPAIRS = 12
MIN_PAIRS = 10
LS6 = "Lonestar6 (AMD EPYC 7763)"
# Task manifest file sha256 by task count, as recorded in the campaign records results/validation_ls6_01/n00/
# n168_k4_dask_112.json and n56_k1_serial_1.json (Journal_Benchmarking_CPU_2026-09-25), and dataset.sha256 of the
# same records.
MANIFEST_SHA = {168: "f3605829cc4e212265f0268f3df5ca29b5e554427686415edc0fb00d02570cf4",
                56: "726c78ddb38303b34d19ceefbff78c43f5aa3e17b0aa93689c7cdaf466116386"}
DATASET_SHA = "85947caa16d2da6e08b20194207e2c27cd7cb5c63b6ff031fa6ec337fd210a48"
SPLIT_DEFAULT = [14, 8]
# Two-sided 95% Student-t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
       21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
# Pre-registered thresholds.
BRIDGE_TSS_REL = 0.03
BRIDGE_U_ABS = 0.02


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = st.mean(xs)
    if n == 1:
        return {"n": 1, "mean": m, "values": xs}
    if n - 1 not in T95:
        raise SystemExit(f"no t quantile for {n - 1} degrees of freedom")
    h = T95[n - 1] * st.stdev(xs) / math.sqrt(n)
    return {"n": n, "mean": m, "sd": st.stdev(xs), "half_width": h, "lo": m - h, "hi": m + h, "values": xs}


def fmt(c, p=3):
    if not c or not c.get("n"):
        return "n/a"
    if c["n"] == 1:
        return f"{c['mean']:.{p}f} (n=1)"
    return f"{c['mean']:.{p}f} [{c['lo']:.{p}f}, {c['hi']:.{p}f}]"


def classify(c):
    if not c or c.get("n", 0) < 2:
        return "n/a"
    if c["hi"] < 0:
        return "default faster"
    if c["lo"] > 0:
        return "default slower"
    return "not distinguishable"


def campaign():
    rows = list(csv.DictReader(open(CPU_METRICS, encoding="utf-8", newline="")))

    def get(b, bd):
        for r in rows:
            if (r["row_type"] == "strong_scaling" and r["platform"] == LS6 and r["case"] == "N=168,K=4"
                    and r["backend"] == b and int(r["P"]) == P and r["boundary"] == bd):
                return r
        raise SystemExit(f"cpu_metrics.csv has no row for {b} {bd}")
    out = {}
    for b in ("dask", "loky"):
        rs, rc = get(b, "resident"), get(b, "complete")
        out[b] = {"T_ss": float(rs["TP_s"]), "E_ss": float(rs["efficiency"]), "T_sess": float(rc["TP_s"]),
                  "E_sess": float(rc["efficiency"]), "cohorts": int(rs["cohorts"]), "sessions": int(rs["sessions"])}
    out["serial"] = {"T_ss": float(get("dask", "resident")["T1_s"]), "T_sess": float(get("dask", "complete")["T1_s"])}
    return out


def session(path, settings, backend, workers, tasks, expect_source):
    """One result JSON: for an ok run, checks that the right thing ran; then the two windows.

    A failed run may hold only the supervisor's fallback record (no config, no batches); it is returned for the
    excluded list without checks."""
    j = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg, t = j.get("config") or {}, j.get("timings") or {}
    if j.get("status") != "ok":
        res = t.get("resident_batch_seconds") or []
        return {"status": j.get("status") or "missing", "T_ss": st.mean(res) if res else None, "resident": res,
                "first_batch": t.get("first_batch_seconds"), "T_sess": t.get("end_to_end_seconds"),
                "host": (j.get("runtime") or {}).get("hostname"), "job": None, "versions": None,
                "error": (j.get("error") or "")[-300:] or None}
    problems = []
    if cfg.get("backend") != backend or cfg.get("workers") != workers:
        problems.append(f"backend/workers {cfg.get('backend')}/{cfg.get('workers')}")
    if cfg.get("settings", "benchmark") != settings:
        problems.append(f"settings {cfg.get('settings')}")
    split = cfg.get("dask_processes_threads")
    if backend == "dask" and settings == "default" and split != SPLIT_DEFAULT:
        problems.append(f"Dask split {split}")
    if not (backend == "dask" and settings == "default") and split is not None:
        problems.append(f"unexpected split {split}")
    if j.get("task_manifest_sha256") != MANIFEST_SHA.get(tasks):
        problems.append(f"task manifest sha256 for N={tasks}")
    if (j.get("dataset") or {}).get("sha256") != DATASET_SHA:
        problems.append("dataset sha256")
    if expect_source and j.get("source_sha256") != expect_source:
        problems.append("harness source sha256")
    if problems:
        raise SystemExit(f"{path}: wrong configuration ran: {problems}")
    res = t.get("resident_batch_seconds") or []
    return {"status": j.get("status"), "T_ss": st.mean(res) if res else None, "resident": res,
            "first_batch": t.get("first_batch_seconds"), "T_sess": t.get("end_to_end_seconds"),
            "host": (j.get("runtime") or {}).get("hostname"), "job": ((j.get("runtime") or {}).get("slurm") or {}).get("SLURM_JOB_ID"),
            "versions": (j.get("runtime") or {}).get("package_versions"), "error": (j.get("error") or "")[-300:] or None}


def stats(pairs, ref, ref_label):
    """pairs: list of (label, default_session, benchmark_session); ref: dict with T_ss, T_sess."""
    r = {"n_pairs": len(pairs), "reference": dict(ref, label=ref_label), "per_setting": {}, "paired": {}}
    for s_, k in (("default", 1), ("benchmark", 2)):
        tss = [p[k]["T_ss"] for p in pairs]
        tse = [p[k]["T_sess"] for p in pairs]
        c_ss, c_se = ci(tss), ci(tse)
        u = {"T_ss": c_ss, "T_sess": c_se}
        if c_ss.get("n"):
            u["U"] = ref["T_ss"] / (P * c_ss["mean"])
            u["E_sess"] = ref["T_sess"] / (P * c_se["mean"])
            u["rho"] = u["E_sess"] / u["U"]
            if c_ss["n"] > 1:
                u["U_interval"] = [ref["T_ss"] / (P * c_ss["hi"]), ref["T_ss"] / (P * c_ss["lo"])]
                u["E_sess_interval"] = [ref["T_sess"] / (P * c_se["hi"]), ref["T_sess"] / (P * c_se["lo"])]
        r["per_setting"][s_] = u
    for w in ("T_ss", "T_sess"):
        d = [p[1][w] - p[2][w] for p in pairs]
        q = [p[1][w] / p[2][w] for p in pairs]
        r["paired"][w] = {"D": ci(d), "Q": ci(q), "pairs_default_faster": sum(x < 0 for x in d),
                          "classification": classify(ci(d))}
    return r


def from_1123(camp):
    final = {p.name: Path(p.read_text().strip()).name for p in (D1123 / "done").glob("n168_k4_dask_*")}
    pairs = []
    for rnd in ("r01", "r02", "r03"):
        ss = {}
        for s_ in ("default", "benchmark"):
            name = final[f"n168_k4_dask_{s_}_{rnd}"]
            ss[s_] = session(D1123 / "results" / name, s_, "dask", P, 168, None)
        pairs.append((rnd, ss["default"], ss["benchmark"]))
    return stats(pairs, camp["serial"], "campaign serial T_1 (cpu_metrics.csv; the 11-23 job had no serial run)"), pairs


def show(r, title):
    print(title)
    print(f"  pairs: {r['n_pairs']}; reference: {r['reference']['label']}: T_ss {r['reference']['T_ss']:.3f} s, "
          f"T_sess {r['reference']['T_sess']:.2f} s")
    for s_, u in r["per_setting"].items():
        ui = u.get("U_interval")
        print(f"  {s_:9s} T_ss {fmt(u['T_ss'])}  T_sess {fmt(u['T_sess'], 2)}  U {u.get('U', float('nan')):.3f}"
              + (f" [{ui[0]:.3f}, {ui[1]:.3f}]" if ui else "") + f"  E_sess {u.get('E_sess', float('nan')):.3f}"
              f"  rho {u.get('rho', float('nan')):.3f}")
    for w, v in r["paired"].items():
        print(f"  {w}: D {fmt(v['D'])}  Q {fmt(v['Q'])}  pairs with default faster {v['pairs_default_faster']}/"
              f"{r['n_pairs']}  -> {v['classification']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-11-23", dest="from_1123", action="store_true",
                    help="dry run on the 11-23 records only; prints, writes nothing")
    a = ap.parse_args()
    camp = campaign()
    r23, pairs23 = from_1123(camp)
    if a.from_1123:
        print(f"campaign (cpu_metrics.csv, {camp['dask']['cohorts']} cohorts, {camp['dask']['sessions']} sessions): "
              f"Dask 112 x 1 T_ss {camp['dask']['T_ss']:.4f} s (E_ss {camp['dask']['E_ss']:.4f}), "
              f"T_sess {camp['dask']['T_sess']:.4f} s (E_sess {camp['dask']['E_sess']:.4f}); serial T_ss "
              f"{camp['serial']['T_ss']:.4f} s, T_sess {camp['serial']['T_sess']:.4f} s; Loky T_ss {camp['loky']['T_ss']:.4f} s")
        show(r23, "11-23 job 3608628, N=168, K=4, three rounds (resident batch times were recorded)")
        for rnd, dft, ben in pairs23:
            print(f"  {rnd}: default T_ss {dft['T_ss']:.3f} T_sess {dft['T_sess']:.3f} | 112 x 1 T_ss {ben['T_ss']:.3f} "
                  f"T_sess {ben['T_sess']:.3f} | host {dft['host']}")
        return

    src_sha = hashlib.sha256(HARNESS.read_bytes()).hexdigest()
    lx = list(csv.DictReader(open(D / "results" / "launch_exit.csv", newline="")))
    final = {p.name: Path(p.read_text().strip()).name for p in (D / "done").glob("*")}
    runs, excluded, sess = [], [], {}
    for row in lx:
        name = Path(row["output"]).name
        f = D / "results" / name
        s = (session(f, row["settings"], row["backend"], int(row["workers"]), int(row["tasks"]), src_sha) if f.exists()
             else {"status": "missing", "T_ss": None, "T_sess": None, "host": row["host"], "job": row["job_id"],
                   "error": "result file missing"})
        x = dict(run_id=row["run_id"], attempt=int(row["attempt"]), phase=row["phase"], pair=row["pair"],
                 backend=row["backend"], settings=row["settings"], tasks=int(row["tasks"]), batches=int(row["batches"]),
                 status=s["status"], T_ss=s["T_ss"], T_sess=s["T_sess"], resident=s.get("resident"),
                 launch_to_exit_s=(int(row["t_exit_ns"]) - int(row["t_launch_ns"])) / 1e9, job=row["job_id"],
                 host=row["host"], final=final.get(row["run_id"]) == name, error=s.get("error"))
        runs.append(x)
        if x["status"] != "ok":
            excluded.append(x)
        if x["final"]:
            sess[x["run_id"]] = x
    cand, missing = [], []
    for i in range(1, NPAIRS + 1):
        pr = f"p{i:02d}"
        dft, ben = sess.get(f"n168_k4_dask_default_{pr}"), sess.get(f"n168_k4_dask_benchmark_{pr}")
        if dft and ben and dft["status"] == ben["status"] == "ok" and dft["job"] == ben["job"]:
            cand.append((pr, dft, ben))
        else:
            missing.append(pr)
    # valid pairs come from one Slurm job (one node): the job holding most complete pairs; others are reported only
    jobs = collections.Counter(p[1]["job"] for p in cand)
    main_job = jobs.most_common(1)[0][0] if jobs else None
    pairs = [p for p in cand if p[1]["job"] == main_job]
    other = [f"{p[0]} (job {p[1]['job']})" for p in cand if p[1]["job"] != main_job]
    ref = sess.get("n168_k4_serial_ref")
    ref_ok = bool(ref and ref["status"] == "ok" and len(ref["resident"] or []) == 3)
    ref_same = bool(ref_ok and ref["job"] == main_job)
    gates = {"valid_pairs": len(pairs), "pairs_job": main_job, "pairs_in_other_jobs": other, "min_pairs": MIN_PAIRS,
             "pairs_ok": len(pairs) >= MIN_PAIRS, "serial_ok": ref_ok, "serial_same_job": ref_same,
             "pairs_missing": missing}
    gates["pass"] = gates["pairs_ok"] and ref_ok
    res = {"meta": {"definitions": __doc__.split("Definitions")[1].strip(), "harness_sha256": src_sha,
                    "versions": (D / "versions.txt").read_text(encoding="utf-8") if (D / "versions.txt").exists() else None},
           "campaign": camp, "gates": gates, "runs": runs, "excluded": excluded, "consistency_11_23": r23}
    # prediction hash: local file, local hash file, and the cluster copy fetched with the results
    want = (HERE / "prediction_dask_default_rerun_2026-11-24.sha256").read_text().split()[0]
    have = hashlib.sha256(PRED.read_bytes()).hexdigest()
    cl = D / "prediction" / PRED.name
    res["prediction_hash"] = {"recorded": want, "local": have, "cluster_copy": hashlib.sha256(cl.read_bytes()).hexdigest()
                              if cl.exists() else None}
    if ref_ok:
        lab = ("same-job serial session" if ref_same else
               f"serial session of job {ref['job']}, NOT the pairs' job {main_job} (U reference needs the author's call)")
        res["same_job"] = stats(pairs, {"T_ss": ref["T_ss"], "T_sess": ref["T_sess"]}, lab)
        res["serial_resident"] = ref["resident"]
    res["campaign_reference"] = stats(pairs, camp["serial"], "campaign serial T_1 (cpu_metrics.csv)")
    if ref_ok and pairs:
        b = res["same_job"]["per_setting"]["benchmark"]
        res["bridge"] = {
            "B1_T_ss_112x1_rel_diff": b["T_ss"]["mean"] / camp["dask"]["T_ss"] - 1,
            "B1_pass": abs(b["T_ss"]["mean"] / camp["dask"]["T_ss"] - 1) <= BRIDGE_TSS_REL,
            "B2_U_112x1_minus_campaign": b["U"] - camp["dask"]["E_ss"],
            "B2_pass": abs(b["U"] - camp["dask"]["E_ss"]) <= BRIDGE_U_ABS,
            "serial_T_ss_ratio_to_campaign": ref["T_ss"] / camp["serial"]["T_ss"],
            "T_sess_112x1_ratio_to_campaign": b["T_sess"]["mean"] / camp["dask"]["T_sess"]}
    if gates["pass"]:
        c = res["same_job"]["paired"]["T_ss"]["classification"]
        res["outcome"] = {"default faster": "A", "not distinguishable": "B", "default slower": "C"}[c]
    else:
        res["outcome"] = "X"
    (OUT / f"{STEM}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = ["# Dask default (14 x 8) against 112 x 1 on the paper's CPU workload: rerun of 2026-11-24", "",
         "Plan: `runs_2026-11/lonestar6/PLAN_dask_default_rerun_2026-11-24.md`. Records: "
         "`runs_2026-11/results/lonestar6/dask_default_rerun/`. Generated by "
         "`runs_2026-11/lonestar6/analyze_dask_default_rerun.py`. 20 Newsgroups, N=168 tasks, K=4 batches, one "
         "Lonestar6 node, P = 112 task slots. Intervals are Student-t 95%. The paper was not edited.", "",
         f"Outcome under the pre-registered rule: **{res['outcome']}**.", "",
         "## Gates", "",
         f"Valid pairs: {gates['valid_pairs']} of {NPAIRS} (need {MIN_PAIRS}), all from job {main_job}; incomplete: "
         f"{', '.join(missing) or 'none'}; complete but in another job (reported, not pooled): {', '.join(other) or 'none'}. "
         f"Serial reference session ok: {ref_ok}; in the pairs' job: {ref_same}.", "",
         "## Prediction hash", "",
         f"Recorded {want}; local file {have}; cluster copy {res['prediction_hash']['cluster_copy']}.", ""]
    for key, title in (("same_job", "Same-job reference (the plan's U)"),
                       ("campaign_reference", "Campaign reference (T_1 of Table V), for comparison only")):
        if key not in res:
            continue
        r = res[key]
        L += [f"## {title}", "", f"Reference: {r['reference']['label']}, T_ss {r['reference']['T_ss']:.3f} s, "
              f"T_sess {r['reference']['T_sess']:.2f} s.", "",
              "| Setting | Sessions | T_ss (s) | T_sess (s) | U | E_sess | rho |", "|:--|:--|:--|:--|:--|:--|:--|"]
        for s_, u in r["per_setting"].items():
            ui = u.get("U_interval")
            ei = u.get("E_sess_interval")
            L.append(f"| {'default 14 x 8' if s_ == 'default' else '112 x 1'} | {u['T_ss'].get('n', 0)} | {fmt(u['T_ss'])} | "
                     f"{fmt(u['T_sess'], 2)} | {u.get('U', float('nan')):.3f}" + (f" [{ui[0]:.3f}, {ui[1]:.3f}]" if ui else "")
                     + f" | {u.get('E_sess', float('nan')):.3f}" + (f" [{ei[0]:.3f}, {ei[1]:.3f}]" if ei else "")
                     + f" | {u.get('rho', float('nan')):.3f} |")
        L += ["", "| Window | D = default - 112 x 1 (s) | Q = default / 112 x 1 | Pairs with default faster | Classification |",
              "|:--|:--|:--|:--|:--|"]
        for w, v in r["paired"].items():
            L.append(f"| {w} | {fmt(v['D'])} | {fmt(v['Q'])} | {v['pairs_default_faster']} of {r['n_pairs']} | "
                     f"{v['classification']} |")
        L.append("")
    if "serial_resident" in res:
        L += [f"Serial reference session, resident batches: {', '.join(f'{x:.3f}' for x in res['serial_resident'])} s.", ""]
    L += ["## Campaign values (analysis/cpu_metrics.csv, Table V)", "",
          f"Dask 112 x 1: T_ss {camp['dask']['T_ss']:.4f} s, E_ss {camp['dask']['E_ss']:.4f}, T_sess "
          f"{camp['dask']['T_sess']:.4f} s, E_sess {camp['dask']['E_sess']:.4f} ({camp['dask']['cohorts']} cohorts, "
          f"{camp['dask']['sessions']} sessions). Serial T_ss {camp['serial']['T_ss']:.4f} s, T_sess "
          f"{camp['serial']['T_sess']:.4f} s. Loky T_ss {camp['loky']['T_ss']:.4f} s.", ""]
    if "bridge" in res:
        br = res["bridge"]
        L += ["## Bridge to the campaign", "",
              f"- B1, in-job 112 x 1 T_ss against the campaign's: {100 * br['B1_T_ss_112x1_rel_diff']:+.2f}% "
              f"(pass if within {100 * BRIDGE_TSS_REL:.0f}%): {'pass' if br['B1_pass'] else 'FAIL'}.",
              f"- B2, in-job U of 112 x 1 minus the campaign's E_ss: {br['B2_U_112x1_minus_campaign']:+.4f} "
              f"(pass if within {BRIDGE_U_ABS}): {'pass' if br['B2_pass'] else 'FAIL'}.",
              f"- Serial T_ss here over the campaign's: {br['serial_T_ss_ratio_to_campaign']:.4f}.",
              f"- 112 x 1 T_sess here over the campaign's: {br['T_sess_112x1_ratio_to_campaign']:.4f} "
              "(not a gate; the 11-23 node gave 31.05 s against 28.16 s).", ""]
    L += ["## Consistency with the 11-23 job (3 rounds, N=168, K=4, reference = campaign T_1)", "",
          "| Setting | T_ss (s) | T_sess (s) | U |", "|:--|:--|:--|:--|"]
    for s_, u in r23["per_setting"].items():
        L.append(f"| {'default 14 x 8' if s_ == 'default' else '112 x 1'} | {fmt(u['T_ss'])} | {fmt(u['T_sess'], 2)} | "
                 f"{u['U']:.3f} |")
    L += ["", "## Excluded runs", ""]
    L += [f"- {e['run_id']} attempt {e['attempt']}: {e['status']}, {(e['error'] or '')[:200]}" for e in excluded] or ["None."]
    L += ["", "## Every run", "",
          "| Run | Attempt | Final | Phase | Pair | Settings | N | K | Status | T_ss (s) | T_sess (s) | Launch to exit (s) | Job | Host |",
          "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|"]
    for x in runs:
        tss = "n/a" if x["T_ss"] is None else f"{x['T_ss']:.3f}"
        tse = "n/a" if x["T_sess"] is None else f"{x['T_sess']:.3f}"
        L.append(f"| {x['run_id']} | {x['attempt']} | {'yes' if x['final'] else 'no'} | {x['phase']} | {x['pair']} | "
                 f"{x['settings']} | {x['tasks']} | {x['batches']} | {x['status']} | {tss} | {tse} | "
                 f"{x['launch_to_exit_s']:.3f} | {x['job']} | {x['host']} |")
    (OUT / f"{STEM}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
