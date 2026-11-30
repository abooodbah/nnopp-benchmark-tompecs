"""CPU library defaults against the benchmark's settings.

Reads only runs_2026-11/results/lonestar6/cpu_defaults/, the prediction in
runs_2026-11/lonestar6/ and, for the consistency line, analysis_tompecs/usefulness_method_2026-11-22.json. Writes only
runs_2026-11/analysis_tompecs/cpu_defaults_2026-11-23.{json,md}.

Definitions (plan, "What the job answers"; conventions of analyze_usefulness_method.py):
  Two candidates per library at 112 task slots: "benchmark" (the harness settings behind the paper's CPU numbers) and
  "default" (the library defaults at the same scale).
  R of a candidate: harness end_to_end_seconds (complete session) summed over the four reuse cases (N=168/K=4,
  N=56/K=4, N=168/K=1, N=56/K=1), per round; mean and Student-t 95% interval over the 3 rounds. The srun
  launch-to-exit stamps give a second boundary.
  C: every calibration attempt of both candidates (N=112, K=3, two sessions each), node-seconds.
  R*: per case the faster candidate by the mean over rounds (hindsight), the same choice in every round.
  U = R* / R_default (1 when the default is the faster candidate in every case); H* = C / (R_default - R*), "never"
  when R_default <= R*. U and H* per round with C fixed; H* also from the round means.
  A failed run is excluded and listed; it is never filled.
"""
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "data" / "runs_2026-11" / "lonestar6" / "cpu_defaults"
CD = D / "cpu_defaults"
OUT = HERE.parents[1] / "data" / "runs_2026-11" / "analysis"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
CASES = [(168, 4), (56, 4), (168, 1), (56, 1)]
M = {"joblib": "Loky", "joblib_threading": "Threading", "dask": "Dask", "ray": "Ray"}
SETS = ("benchmark", "default")


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = st.mean(xs)
    if n == 1:
        return {"n": 1, "mean": m, "values": xs}
    h = T95.get(n - 1, 1.96) * st.stdev(xs) / math.sqrt(n)
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "values": xs}


def f(c, p=1):
    if not c or not c.get("n"):
        return "n/a"
    if c["n"] == 1:
        return f"{c['mean']:.{p}f} (n=1)"
    return f"{c['mean']:.{p}f} [{c['lo']:.{p}f}, {c['hi']:.{p}f}]"


slim = json.loads((CD / "cpu_defaults_slim.json").read_text(encoding="utf-8"))
rec = json.loads((CD / "recommendation_cpu_defaults.json").read_text(encoding="utf-8")) \
    if (CD / "recommendation_cpu_defaults.json").exists() else {}
lx = list(csv.DictReader(open(CD / "results" / "launch_exit.csv", newline="")))
final = {p.name: Path(p.read_text().strip()).name[:-5] for p in (CD / "done").glob("*")}
runs, excluded = [], []
for r in lx:
    key = Path(r["output"]).name[:-5]
    s = slim.get(key, {})
    cfg = s.get("config") or {}
    t = s.get("timings") or {}
    status = s.get("status") or r["status"]
    row = dict(run_id=r["run_id"], attempt=int(r["attempt"]), phase=r["phase"], round=r["round"], backend=r["backend"],
               settings=r["settings"], settings_in_json=cfg.get("settings"), workers=int(r["workers"]),
               tasks=int(r["tasks"]), batches=int(r["batches"]), status=status,
               end_to_end_s=t.get("end_to_end_seconds"),
               launch_to_exit_s=(int(r["t_exit_ns"]) - int(r["t_launch_ns"])) / 1e9,
               startup_s=t.get("entry_to_data_ready_seconds"), backend_construction_s=t.get("backend_construction_seconds"),
               dask_processes_threads=cfg.get("dask_processes_threads"), job_id=r["job_id"], host=r["host"],
               final=final.get(r["run_id"]) == key, error=(s.get("error") or "")[-300:] or None)
    runs.append(row)
    if status != "ok":
        excluded.append(dict(run_id=row["run_id"], attempt=row["attempt"], status=status,
                             reason=row["error"] or f"status {status}, exit {r['exit_code']}"))
    if row["settings_in_json"] not in (None, row["settings"]):
        raise SystemExit(f"settings mismatch in {key}")

res = {"meta": {"definitions": __doc__.split("Definitions")[1].strip(), "inputs": str(D.relative_to(HERE.parents[1])),
                "recommendation_file": rec, "versions": (CD / "versions.txt").read_text(encoding="utf-8")
                if (CD / "versions.txt").exists() else None},
       "methods": {}, "runs": runs, "excluded": excluded}
for b, name in M.items():
    m = {"name": name}
    for bound, k in (("end_to_end", "end_to_end_s"), ("launch_to_exit", "launch_to_exit_s")):
        cal = [x for x in runs if x["backend"] == b and x["phase"] == "cal" and x[k] is not None]
        C = sum(x[k] for x in cal)
        T = defaultdict(lambda: defaultdict(dict))
        for x in runs:
            if x["backend"] == b and x["phase"] == "reuse" and x["status"] == "ok" and x["final"]:
                T[x["settings"]][(x["tasks"], x["batches"])][x["round"]] = x[k]
        rounds = sorted({rr for s_ in T for c in T[s_] for rr in T[s_][c]})
        mean = {s_: {c: st.mean(T[s_][c].values()) for c in CASES if T[s_].get(c)} for s_ in SETS}
        best = {c: min((s_ for s_ in SETS if c in mean[s_]), key=lambda s_: mean[s_][c]) for c in CASES
                if all(c in mean[s_] for s_ in SETS)}

        def tot(pick, r):
            try:
                return sum(T[pick(c)][c][r] for c in CASES)
            except KeyError:
                return None
        Rb = [tot(lambda c: "benchmark", r) for r in rounds]
        Rd = [tot(lambda c: "default", r) for r in rounds]
        Rs = [tot(lambda c: best[c], r) if len(best) == 4 else None for r in rounds]
        ok = [(a, d, s_) for a, d, s_ in zip(Rb, Rd, Rs) if None not in (a, d, s_)]
        gap = ci([d - s_ for _, d, s_ in ok])
        hs = [C / (d - s_) if d > s_ else None for _, d, s_ in ok]
        u = {"C": C, "rounds": rounds, "n_rounds_complete": len(ok),
             "R_benchmark": ci([a for a, _, _ in ok]), "R_default": ci([d for _, d, _ in ok]),
             "R_star": ci([s_ for _, _, s_ in ok]), "U": ci([s_ / d for _, d, s_ in ok]),
             "R_default_minus_R_benchmark": ci([d - a for a, d, _ in ok]), "R_default_minus_R_star": gap,
             "H_star_rounds": hs,
             "hindsight_faster_per_case": {f"N={c[0]},K={c[1]}": best.get(c) for c in CASES},
             "mean_per_settings_case": {s_: {f"N={c[0]},K={c[1]}": v for c, v in mean[s_].items()} for s_ in SETS},
             "calibration_mean_s": {s_: (st.mean(v) if (v := [x[k] for x in cal if x["settings"] == s_ and x["status"] == "ok"]) else None)
                                    for s_ in SETS},
             "calibration_attempts": {s_: sum(x["settings"] == s_ for x in cal) for s_ in SETS}}
        if ok:
            Rsm, Rdm = st.mean(s_ for _, _, s_ in ok), st.mean(d for _, d, _ in ok)
            u["H_star_of_means"] = C / (Rdm - Rsm) if Rdm > Rsm else None
            signs = {(d - a) > 0 for a, d, _ in ok}
            g2 = u["R_default_minus_R_benchmark"]
            u["default_vs_benchmark_distinguishable"] = (None if g2.get("n", 0) < 2 else
                                                         len(signs) == 1 and not g2["lo"] <= 0 <= g2["hi"])
        m[bound] = u
    m["calibration_pick"] = (rec.get("methods", {}).get(b) or {}).get("pick")
    m["dask_split_used"] = sorted({tuple(x["dask_processes_threads"]) for x in runs
                                   if x["backend"] == b and x["settings"] == "default" and x["dask_processes_threads"]})
    res["methods"][b] = m

# consistency with the 11-22 job at 112 workers (same benchmark settings, other node and day)
p22 = OUT / "usefulness_method_2026-11-22.json"
if p22.exists():
    j22 = json.loads(p22.read_text(encoding="utf-8"))
    res["consistency_11_22"] = {b: j22["cpu"][b]["end_to_end"]["R_per_count"].get("112") for b in M if b in j22.get("cpu", {})}

(OUT / "cpu_defaults_2026-11-23.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

# ------------------------------------------------------------------ markdown
L = ["# CPU library defaults against the benchmark's settings (backup plan of 2026-11-23)", "",
     "Plan: `paper_v2/PLAN_cpu_library_defaults_2026-11-23.md`. Records: `runs_2026-11/results/lonestar6/cpu_defaults/`. "
     "Generated by `runs_2026-11/analyze_cpu_defaults.py`. Both candidates use 112 task slots on one Lonestar6 node. "
     "R is the harness complete session summed over the four cases (N=168 and 56 tasks, K=4 and 1 batches); intervals "
     "are Student-t 95% over the 3 reuse rounds, with C fixed. Times in node-seconds. The paper was not edited.", "",
     "| Method | Calibration pick | C | R_benchmark | R_default | R_default - R_benchmark | R* | U = R*/R_default | H* (of means) | Distinguishable |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for b, m in res["methods"].items():
    u = m["end_to_end"]
    hs = u.get("H_star_of_means")
    L.append(f"| {m['name']} | {m['calibration_pick'] or 'n/a'} | {u['C']:.1f} | {f(u['R_benchmark'])} | {f(u['R_default'])} | "
             f"{f(u['R_default_minus_R_benchmark'])} | {f(u['R_star'])} | {f(u['U'], 3)} | "
             f"{'n/a' if not u['n_rounds_complete'] else 'never (R_default <= R*)' if hs is None else f'{hs:.2f}'} | "
             f"{ {True: 'yes', False: 'no', None: 'n/a (fewer than 2 rounds)'}[u.get('default_vs_benchmark_distinguishable')] } |")
L += ["", "\"Distinguishable\" means R_default - R_benchmark has one sign in every round and its 95% interval excludes zero.", "",
      "## Second time boundary (srun launch to exit)", "",
      "| Method | C | R_benchmark | R_default | R* | U |", "|---|---|---|---|---|---|"]
for b, m in res["methods"].items():
    u = m["launch_to_exit"]
    L.append(f"| {m['name']} | {u['C']:.1f} | {f(u['R_benchmark'])} | {f(u['R_default'])} | {f(u['R_star'])} | {f(u['U'], 3)} |")
L += ["", "## Mean complete-session time per case (s)", "", "| Method | Settings | " + " | ".join(f"N={c[0]}, K={c[1]}" for c in CASES) + " |",
      "|---|---|" + "---|" * len(CASES)]
for b, m in res["methods"].items():
    mp = m["end_to_end"]["mean_per_settings_case"]
    for s_ in SETS:
        L.append(f"| {m['name']} | {s_} | " + " | ".join(f"{mp[s_].get(f'N={c[0]},K={c[1]}', float('nan')):.2f}" for c in CASES) + " |")
L += ["", "## Calibration (N=112, K=3, two sessions per candidate)", "", "| Method | Mean benchmark (s) | Mean default (s) | Pick |", "|---|---|---|---|"]
for b, m in res["methods"].items():
    cm = m["end_to_end"]["calibration_mean_s"]
    L.append(f"| {m['name']} | {cm['benchmark']:.2f} | {cm['default']:.2f} | {m['calibration_pick']} |" if None not in cm.values()
             else f"| {m['name']} | {cm['benchmark']} | {cm['default']} | {m['calibration_pick']} |")
if "consistency_11_22" in res:
    L += ["", "## Consistency with the 11-22 job (benchmark settings, 112 workers, other node and day)", "",
          "| Method | R_benchmark here | R at 112 workers on 11-22 |", "|---|---|---|"]
    for b, m in res["methods"].items():
        L.append(f"| {m['name']} | {f(m['end_to_end']['R_benchmark'])} | {f(res['consistency_11_22'].get(b))} |")
L += ["", "## Dask split used in default mode", ""]
L.append(", ".join(f"{p} processes x {t} threads" for p, t in res["methods"]["dask"]["dask_split_used"]) or "none recorded")
L += ["", "## Excluded runs", ""]
L += [f"- {e['run_id']} attempt {e['attempt']}: {e['status']}, {e['reason'][:200]}" for e in excluded] or ["None."]
L += ["", "## Every run", "", "| Run | Attempt | Phase | Round | Library | Settings | N | K | Status | End-to-end (s) | Launch to exit (s) | Job | Host |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for x in runs:
    e2e = "n/a" if x["end_to_end_s"] is None else f"{x['end_to_end_s']:.3f}"
    L.append(f"| {x['run_id']} | {x['attempt']} | {x['phase']} | {x['round']} | {x['backend']} | {x['settings']} | {x['tasks']} | "
             f"{x['batches']} | {x['status']} | {e2e} | {x['launch_to_exit_s']:.3f} | {x['job_id']} | {x['host']} |")
(OUT / "cpu_defaults_2026-11-23.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[:20]))
