# Read-only figures comparing three candidate usefulness definitions, from the two values files of this folder, the
# 11-22 usefulness
# json and the 11-23 run records. Writes computed_values_three_opinions.txt and .json beside this script.
# Run: python -I compute_three_opinions.py
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AT = HERE.parent
V1 = json.loads((HERE / "computed_values.json").read_text(encoding="utf-8"))
V2 = json.loads((HERE / "computed_values_cpu_defaults.json").read_text(encoding="utf-8"))
use = json.loads((AT / "usefulness_method_2026-11-22.json").read_text(encoding="utf-8"))
slim = json.loads((AT.parent / "lonestar6" / "cpu_defaults" / "cpu_defaults" / "cpu_defaults_slim.json")
                  .read_text(encoding="utf-8"))
OUT, LINES = {}, []
GM = [("ddp", "DDP"), ("fsdp2", "FSDP2"), ("megatron", "Megatron Core"), ("tp", "TP")]
LIBS = [("joblib", "Loky"), ("joblib_threading", "Threading"), ("dask", "Dask"), ("ray", "Ray")]


def say(s=""):
    LINES.append(s)


say("=== Reading 1 (count is a candidate; ruled out by the author), CPU, 11-22 ===")
OUT["reading1_cpu"] = {}
for b, name in LIBS:
    e = use["cpu"][b]["end_to_end"]
    OUT["reading1_cpu"][b] = dict(R=e["R"]["mean"], U10=e["U10"]["mean"], recommendation=e["recommendation"],
                                  default=e.get("default"))
    say(f"{name}: recommendation {e['recommendation']}, R {e['R']['mean']:.1f}, U(10) {e['U10']['mean']:.3f}")

say()
say("=== Count fixed: U(10) per method (GPU 11-22 from computed_values.json; CPU 11-23 from computed_values_cpu_defaults.json) ===")
OUT["fixed_U10"] = {}
for g, name in GM:
    for n in ("2g", "3g"):
        o = V1["gpu_large"][g][n]
        OUT["fixed_U10"][f"{g}|{n}"] = dict(U10=o["D1"]["10"]["mean"], R_sel=o["R_sel"]["mean"])
        say(f"{name} {n}: R of the pick {o['R_sel']['mean']:.1f}, U(10) {o['D1']['10']['mean']:.3f}")
for b, name in LIBS:
    o = V2["cpu"][b]["end_to_end"]
    OUT["fixed_U10"][b] = dict(U10=o["UH"]["10"]["mean"], R_default=o["R_default"]["mean"])
    say(f"{name} 112 slots: R_default {o['R_default']['mean']:.1f}, U(10) {o['UH']['10']['mean']:.3f} "
        f"[{o['UH']['10']['lo']:.3f}, {o['UH']['10']['hi']:.3f}]")

say()
say("=== Opinion 3's payoff from opinion 1's pair: payoff = (1 - U)(1 - H*) when the alternative is selected ===")
OUT["payoff_identity"] = {}
for g, name in GM:
    o = V1["gpu_large"][g]["3g"]
    b = V2["gpu"][f"{g}|3"]["bounded"]
    U, H = b["rule_U"], b["rule_Hstar"]
    ident = (1 - U) * (1 - H)
    direct = 1 - (o["C"] + o["R_sel"]["mean"]) / o["R_default"]["mean"]
    OUT["payoff_identity"][g] = dict(U=U, Hstar=H, identity=ident, direct_of_means=direct, per_round_mean=o["D5"]["mean"])
    say(f"{name} 3 GPUs: U {U:.3f}, H* {H:.3f}, (1-U)(1-H*) {ident:.3f}; 1 - (C + R_sel)/R_default of means {direct:.3f}; "
        f"mean of per-round payoffs {o['D5']['mean']:.3f}")
for g, name in GM:
    o = V1["gpu_large"][g]["2g"]
    say(f"{name} 2 GPUs: payoff {o['D5']['mean']:.3f} (before the cap {o['D5_unclamped']['mean']:.3f})")
for b, name in LIBS:
    o = V2["cpu"][b]["end_to_end"]
    say(f"{name} 112 slots: payoff {o['noteC']:.3f} (before the cap {o['noteC_unclamped']['mean']:.3f})")

say()
say("=== Common-reference efficiency figures quoted by opinion 2 ===")
mc = V1["oct"]["wsmall_s3"]["Megatron Core"]
say(f"Megatron Core, W-small, 4 Stampede3 H100: own-reference E_ss {mc['E_ss_own']:.3f}, common-reference U {mc['U']:.3f}")
a24 = V1["archived"]["Lonestar6 A100 archived DDP|24"]["U"]
d6 = V1["oct"]["wsmall_ls6"]["DDP|6"]
say(f"Lonestar6 A100 W-small DDP: archived ladder at 24 GPUs (default settings) U {a24:.3f}; October run at 6 GPUs, "
    f"direct copies U {d6['D4_p2p']:.3f}, default settings U {d6['D4_default']:.3f}")
mx = max((v["U"], k) for k, v in V1["archived"].items())
say(f"largest common-reference value in the data: {mx[0]:.3f} ({mx[1]})")
cpu_diff = max(abs(V1["cpu_main"][k]["complete"]["U_common"] - V1["cpu_main"][k]["complete"]["E_file"]) for k in V1["cpu_main"])
say(f"largest |common-reference U_sess - stored E_sess| over the CPU rows: {cpu_diff:.1e}")
f3 = V1["gpu_large"]["fsdp2"]["3g"]
say(f"FSDP2 W-large 3 GPUs: common reference {f3['D4']['0']['mean']:.3f} [{f3['D4']['0']['lo']:.3f}, {f3['D4']['0']['hi']:.3f}]; "
    f"own one-GPU reference {f3['D4_ownref']['0']['mean']:.3f} [{f3['D4_ownref']['0']['lo']:.3f}, {f3['D4_ownref']['0']['hi']:.3f}]")
OUT["common_ref"] = dict(megatron_E_own=mc["E_ss_own"], megatron_U=mc["U"], archived_24=a24, oct_6_direct=d6["D4_p2p"],
                         oct_6_default=d6["D4_default"], max_value=mx[0], max_where=mx[1], cpu_max_diff=cpu_diff)

say()
say("=== Reuse horizons and the Dask gap quoted by opinions 1 and 2 ===")
hs = [V2["gpu"][f"{g}|3"]["bounded"]["rule_Hstar"] for g, _ in GM]
say(f"H* at 3 GPUs: {min(hs):.3f} to {max(hs):.3f}; U at 3 GPUs: "
    + ", ".join(f"{n} {V2['gpu'][g + '|3']['bounded']['rule_U']:.3f}" for g, n in GM))
dk = V2["cpu"]["dask"]["end_to_end"]
say(f"Dask: default faster by {-dk['bounded']['diff']['mean'] / dk['R_benchmark']['mean'] * 100:.1f}% of the benchmark setting's time; "
    f"benchmark / default {dk['bounded']['ratio_of_means']:.3f}")
us = V1["U_star"]
k = [x for x in us if x.endswith("|fresh") and x.startswith("Lonestar6")][0]
say(f"U* one-case rule on Lonestar6: H* {us[k]['Hstar']:.1f} against the fixed default; tasks per trace {us['tasks_per_trace']}; "
    f"H* x tasks = {us[k]['Hstar'] * us['tasks_per_trace']:.0f}")
OUT["horizons"] = dict(Hstar_3g=[min(hs), max(hs)], tasks_at_Hstar=us[k]["Hstar"] * us["tasks_per_trace"])

say()
say("=== Workload recorded in the 11-23 run configs (cpu_defaults_slim.json) ===")
wl = sorted({(v.get("config") or {}).get("workload") for v in slim.values()} - {None})
dd = sorted({Path((v.get("config") or {}).get("dataset_dir", "")).name for v in slim.values()} - {""})
OUT["workload_11_23"] = dict(workload=wl, dataset_dir_name=dd, n_records=len(slim))
say(f"workload field: {wl}; dataset directory name: {dd}; records: {len(slim)}")
for b, name in LIBS:
    c = V2["cpu_per_case"][f"{b}|N=168,K=4"]
    say(f"{name}, case N=168, K=4: benchmark {c['mean_benchmark']:.2f} s, default {c['mean_default']:.2f} s, "
        f"default - benchmark {c['diff']['mean']:.2f} [{c['diff']['lo']:.2f}, {c['diff']['hi']:.2f}], distinguishable {c['distinguishable']}")

(HERE / "computed_values_three_opinions.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")
(HERE / "computed_values_three_opinions.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
print("\n".join(LINES))
