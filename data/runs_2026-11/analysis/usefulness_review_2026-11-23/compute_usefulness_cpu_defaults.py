# Read-only update of the candidate usefulness definitions after the CPU defaults run (Lonestar6 job 3608628, 2026-11-23).
# Reads cpu_defaults_2026-11-23.json and usefulness_method_2026-11-22.json; writes computed_values_cpu_defaults.txt
# and computed_values_cpu_defaults.json beside this script. Nothing else is written.
# Run: python -I compute_usefulness_cpu_defaults.py
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
cpu = json.loads((AT / "cpu_defaults_2026-11-23.json").read_text(encoding="utf-8"))
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
T95 = {2: 12.706, 3: 4.303}
OUT, LINES = {}, []
LIBS = [("joblib", "Loky"), ("joblib_threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")]
GM = [("ddp", "DDP"), ("fsdp2", "FSDP2"), ("megatron", "Megatron Core"), ("tp", "TP")]
CASES = [(168, 4), (56, 4), (168, 1), (56, 1)]


def say(s=""):
    LINES.append(s)


def ci(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    h = T95[n] * sd / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, values=vals)


def fm(d, k=3):
    return f"{d['mean']:.{k}f} [{d['lo']:.{k}f}, {d['hi']:.{k}f}]"


def rounds(d, k=1):
    return ", ".join(f"{v:.{k}f}" for v in d["values"])


def rule(default, alt, C):
    """Reporting rule. diff = R_default - R_alt per round (paired by round).
    Distinguishable: one sign in every round and the 95% interval of the difference excludes zero.
    Not distinguishable -> U = 1, H* never. Distinguishable and the alternative faster -> U = mean R_alt / mean
    R_default, H* = C / mean difference. Distinguishable and the default faster -> U = 1, H* never."""
    diff = ci([d - a for d, a in zip(default, alt)])
    one_sign = len({v > 0 for v in diff["values"]}) == 1
    dist = one_sign and not (diff["lo"] <= 0 <= diff["hi"])
    md, ma = sum(default) / len(default), sum(alt) / len(alt)
    raw_u = min(1.0, ma / md)
    raw_h = C / (md - ma) if md > ma else None
    if not dist:
        u, h, why = 1.0, None, "not distinguishable"
    elif ma < md:
        u, h, why = ma / md, C / (md - ma), "alternative faster"
    else:
        u, h, why = 1.0, None, "default faster"
    return dict(diff=diff, one_sign=one_sign, distinguishable=dist, raw_U=raw_u, raw_Hstar=raw_h,
                ratio_alt_over_default=ci([a / d for d, a in zip(default, alt)]), ratio_of_means=ma / md,
                rule_U=u, rule_Hstar=h, reason=why)


def hs(v, k=2):
    return "never" if v is None else f"{v:.{k}f}"


# ==== CPU, 112 task slots, Lonestar6
say("=== CPU defaults run (cpu_defaults_2026-11-23.json), 112 task slots, Lonestar6, four-case sum, node-s, 3 rounds ===")
say("alternative = the benchmark's harness settings; default = the library's plain default at the same 112 slots")
OUT["cpu"] = {}
for b, name in LIBS:
    m = cpu["methods"][b]
    OUT["cpu"][b] = {"name": name, "calibration_pick": m["calibration_pick"]}
    for bound in ("end_to_end", "launch_to_exit"):
        u = m[bound]
        C = u["C"]
        Rb, Rd, Rs = u["R_benchmark"]["values"], u["R_default"]["values"], u["R_star"]["values"]
        # raw form 1: per-case hindsight R* (the run file's U), mean of the per-round ratios
        hind = ci([s / d for s, d in zip(Rs, Rd)])
        assert abs(hind["mean"] - u["U"]["mean"]) < 1e-9 and abs(hind["lo"] - u["U"]["lo"]) < 1e-9, (b, bound)
        md, mb, ms = sum(Rd) / 3, sum(Rb) / 3, sum(Rs) / 3
        hind_h = C / (md - ms) if md > ms else None
        fh = u.get("H_star_of_means")
        assert (hind_h is None and fh is None) or abs(hind_h - fh) < 1e-6, (b, bound)
        # raw form 2 and the reporting rule
        r = rule(Rd, Rb, C)
        assert r["distinguishable"] == u["default_vs_benchmark_distinguishable"], (b, bound)
        # calibration pick's task time (the pick is "default" for all four libraries)
        assert m["calibration_pick"] == "default"
        Rsel = Rd
        tau = C / md
        # current U(H) with the count fixed: U(H) = H R* / (C + H R), R = the pick, R* = per-case hindsight
        UH = {H: ci([H * s / (C + H * x) for s, x in zip(Rs, Rsel)]) for H in (1, 10, 100)}
        # payoff and the cost-inclusive form of the bounded rule
        pay_u = ci([(d - x - C) / d for d, x in zip(Rd, Rsel)])
        pay = max(0.0, pay_u["mean"])
        A1 = min(1.0, (md + C) / md)
        o = dict(C=C, R_benchmark=ci(Rb), R_default=ci(Rd), R_star=ci(Rs), hindsight_U=hind, hindsight_Hstar=hind_h,
                 bounded=r, tau=tau, UH=UH, noteC_unclamped=pay_u, noteC=pay, A1=A1,
                 hindsight_per_case=u["hindsight_faster_per_case"])
        OUT["cpu"][b][bound] = o
        say(f"{name} [{bound}]: C {C:.1f}; R_benchmark {fm(o['R_benchmark'], 1)}; R_default {fm(o['R_default'], 1)}; "
            f"R* {fm(o['R_star'], 1)}; pick {m['calibration_pick']}")
        say(f"   R_default - R_benchmark {fm(r['diff'], 1)}; per round {rounds(r['diff'])}; one sign {r['one_sign']}; "
            f"distinguishable {r['distinguishable']}")
        say(f"   raw, per-case hindsight (run file): U {fm(hind)} (mean of per-round ratios; per round "
            f"{rounds(hind, 3)}); H* of means {hs(hind_h)}")
        say(f"   raw, section 3.1 as written: min(1, mean R_benchmark / mean R_default) = {r['raw_U']:.3f}; "
            f"R_benchmark / R_default per round {fm(r['ratio_alt_over_default'])} (of means {r['ratio_of_means']:.3f}); "
            f"H* {hs(r['raw_Hstar'])}")
        say(f"   after the rule: U {r['rule_U']:.3f}, H* {hs(r['rule_Hstar'])} ({r['reason']})")
        say(f"   current U(H), count fixed: tau = C/R {tau:.2f}; U(1) {fm(UH[1])}, U(10) {fm(UH[10])}, U(100) {fm(UH[100])}")
        say(f"   note C payoff {pay:.3f} (before the cap at 0: {fm(pay_u)}); cost-inclusive A(1) {A1:.3f}")

# further figures
say()
say("Figures quoted in the update section (complete session):")
E = {b: OUT["cpu"][b]["end_to_end"] for b, _ in LIBS}
dk = E["dask"]
say(f"Dask: difference as a share of the benchmark setting's time {-dk['bounded']['diff']['mean'] / dk['R_benchmark']['mean'] * 100:.1f}%; "
    f"calibration means benchmark {cpu['methods']['dask']['end_to_end']['calibration_mean_s']['benchmark']:.2f} s, "
    f"default {cpu['methods']['dask']['end_to_end']['calibration_mean_s']['default']:.2f} s; "
    f"half-width of the difference {(dk['bounded']['diff']['hi'] - dk['bounded']['diff']['lo']) / 2:.1f} s")
for b, name in LIBS:
    if b == "dask":
        continue
    hw = (E[b]["bounded"]["diff"]["hi"] - E[b]["bounded"]["diff"]["lo"]) / 2
    say(f"{name}: half-width of R_default - R_benchmark {hw:.1f} s = {hw / E[b]['R_default']['mean'] * 100:.1f}% of R_default; "
        f"half-width of the hindsight U {(E[b]['hindsight_U']['hi'] - E[b]['hindsight_U']['lo']) / 2:.3f}")
say(f"hindsight U, Ray minus Loky: {E['ray']['hindsight_U']['mean'] - E['joblib']['hindsight_U']['mean']:.3f}")
say("two printed decimals, raw hindsight U: " + ", ".join(f"{n} {E[b]['hindsight_U']['mean']:.2f}" for b, n in LIBS)
    + "; raw section 3.1 U: " + ", ".join(f"{n} {E[b]['bounded']['raw_U']:.2f}" for b, n in LIBS)
    + "; U(100): " + ", ".join(f"{n} {E[b]['UH'][100]['mean']:.2f}" for b, n in LIBS))
say(f"GPU pairing: per-candidate value lists are in round order {use['gpu']['ddp']['rounds']}")

# per-case view, complete session: benchmark / default from the per-run rows
say()
say("CPU per case (complete session), mean benchmark / mean default and the paired difference default - benchmark:")
T = {}
for x in cpu["runs"]:
    if x["phase"] == "reuse" and x["status"] == "ok" and x["final"]:
        T[(x["backend"], x["settings"], x["tasks"], x["batches"], x["round"])] = x["end_to_end_s"]
OUT["cpu_per_case"] = {}
for b, name in LIBS:
    parts = []
    for n, k in CASES:
        bb = [T[(b, "benchmark", n, k, r)] for r in ("r01", "r02", "r03")]
        dd = [T[(b, "default", n, k, r)] for r in ("r01", "r02", "r03")]
        df = ci([d - a for d, a in zip(dd, bb)])
        one = len({v > 0 for v in df["values"]}) == 1
        dist = one and not (df["lo"] <= 0 <= df["hi"])
        OUT["cpu_per_case"][f"{b}|N={n},K={k}"] = dict(mean_benchmark=sum(bb) / 3, mean_default=sum(dd) / 3, diff=df,
                                                      distinguishable=dist)
        parts.append(f"N={n},K={k}: {sum(bb) / 3:.2f} / {sum(dd) / 3:.2f} = {sum(bb) / sum(dd):.3f}, diff {fm(df, 2)}"
                     f"{' (distinguishable)' if dist else ''}")
    say(f"{name}: " + "; ".join(parts))

# post hoc strategy across the four libraries (the run made no cross-library pick; the pick rule here is applied
# after the fact: lowest calibration mean over the 8 candidates)
say()
say("U* across the four libraries x two settings at 112 slots (post hoc pick rule: lowest calibration mean):")
cal = {(b, s): cpu["methods"][b]["end_to_end"]["calibration_mean_s"][s] for b, _ in LIBS for s in ("benchmark", "default")}
pick = min(cal, key=cal.get)
Ctot = sum(cpu["methods"][b]["end_to_end"]["C"] for b, _ in LIBS)
key = {"benchmark": "R_benchmark", "default": "R_default"}
Rpick = cpu["methods"][pick[0]]["end_to_end"][key[pick[1]]]["values"]
best_case = {}
for n, k in CASES:
    cands = {(b, s): sum(T[(b, s, n, k, r)] for r in ("r01", "r02", "r03")) / 3 for b, _ in LIBS for s in ("benchmark", "default")}
    best_case[(n, k)] = min(cands, key=cands.get)
Rstar = [sum(T[(best_case[c][0], best_case[c][1], c[0], c[1], r)] for c in CASES) for r in ("r01", "r02", "r03")]
Ustar = {H: ci([H * s / (Ctot + H * x) for s, x in zip(Rstar, Rpick)]) for H in (10, 100, 1000)}
OUT["U_star_cpu_defaults"] = dict(pick=list(pick), C=Ctot, R=ci(Rpick), R_star=ci(Rstar), U=Ustar,
                                  hindsight_per_case={f"N={c[0]},K={c[1]}": list(v) for c, v in best_case.items()})
say(f"pick {pick[0]} {pick[1]} (calibration mean {cal[pick]:.2f} s); C {Ctot:.1f}; R {fm(ci(Rpick), 1)}; R* {fm(ci(Rstar), 1)}; "
    f"U*(10) {fm(Ustar[10])}, U*(100) {fm(Ustar[100])}, U*(1000) {fm(Ustar[1000])}; hindsight per case: "
    + ", ".join(f"N={c[0]},K={c[1]} {v[0]} {v[1]}" for c, v in best_case.items()))

# ==== GPU, 11-22, the same rule
say()
say("=== GPU W-large, Lonestar6 A100, 11-22 (usefulness_method_2026-11-22.json), whole job, node-s, 3 rounds ===")
say("alternative = direct copies (NCCL_P2P_LEVEL=SYS); default = default settings at the same GPU count")
OUT["gpu"] = {}
for g, name in GM:
    G = use["gpu"][g]
    J = {c: v["values"] for c, v in G["job_node_s_per_candidate"].items()}
    for n in (2, 3):
        C = G["fixed_gpu_count"][f"{n}g"]["C"]
        d, a = J[f"{n}g_default"], J[f"{n}g_SYS"]
        r = rule(d, a, C)
        OUT["gpu"][f"{g}|{n}"] = dict(C=C, R_default=ci(d), R_alt=ci(a), bounded=r,
                                      calibration_pick=G["fixed_gpu_count"][f"{n}g"]["recommendation"])
        say(f"{name} {n} GPUs: C {C:.1f}; R_default {fm(ci(d), 1)}; R_alt {fm(ci(a), 1)}; R_default - R_alt {fm(r['diff'], 1)} "
            f"(per round {rounds(r['diff'])}); distinguishable {r['distinguishable']}; raw U {r['raw_U']:.3f}, raw H* {hs(r['raw_Hstar'], 3)}; "
            f"after the rule U {r['rule_U']:.3f}, H* {hs(r['rule_Hstar'], 3)} ({r['reason']})")

# ==== cell counts on the 18-cell grid
say()
say("=== Cells with a measured value on the 18-cell grid (8 CPU, 6 W-small Stampede3, 4 W-large Lonestar6) ===")
cells = {"note E bounded rule": (4, 4), "R*/R_default": (4, 4), "current U(H), count fixed": (4, 4), "note C": (4, 4),
         "note A/B": (18, 0), "note D": (4, 0)}
OUT["cells"] = {}
for k, (before, added) in cells.items():
    OUT["cells"][k] = dict(before=before, added_lonestar6_cpu=added, after=before + added)
    say(f"{k}: {before} before, {added} added (Lonestar6 CPU at 112 slots, 11-22 workload), {before + added} after")

(HERE / "computed_values_cpu_defaults.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values_cpu_defaults.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
