# NNoPP extended benchmark: metrics dataset

Script-backed metrics for the NNoPP dimensions (performance, scalability, portability, complexity, usefulness,
sustainability) over the BenchGuard GPU archive and the CPU-validity study. Novelty is expert judgement and has no
data here.

All scripts only read the source archives:

- BenchGuard: `data/earlier_campaigns/raw/benchguard/` (raw run trees under `review_bundle_2026-09-21/snapshot/`; long
  paths are opened with the `\\?\` prefix)
- CPU study: `data/earlier_campaigns/raw/cpu_study/`

No network, SSH or cluster access is used. Python 3.10+ standard library only.

## Rerun

From the repository root:

```
python -I code/analysis/run_all.py
```

or one step at a time (the order matters only for the last two):

```
python -I code/analysis/gpu_performance.py      # -> gpu_performance.csv
python -I code/analysis/gpu_energy.py           # -> gpu_energy.csv
python -I code/analysis/gpu_support_states.py   # -> gpu_support_states.csv
python -I code/analysis/cpu_metrics.py          # -> cpu_metrics.csv   (about 1 minute: reads every session JSON)
python -I code/analysis/complexity_evidence.py  # -> complexity_evidence.csv (needs gpu_support_states first)
python -I code/analysis/build_report.py         # -> metrics.json, METRICS.md
```

Each metric script also writes `_fragments\<name>.json` (all values plus the path and sha256 of every source file it
read). `build_report.py` merges the fragments into `metrics.json` (values, source paths, sha256, which script read each
file, and the sha256 of every script) and renders `METRICS.md`. Every number in `METRICS.md` is formatted from the
fragments; no value is typed by hand. The scripts reproduce the certified values they overlap with exactly (Table XI
Stampede3 H100, rented H100 and PVC weak efficiencies, the Lonestar6 ladder efficiencies and the cross-deployment
ratio); the check is printed in `METRICS.md` Section 1.4.

## Files

| File | Contents |
|---|---|
| `gpu_performance.csv` | Long format. `row_type` = throughput (per lane, scale and estimator), weak_efficiency (ratio of means with bootstrap CI; Lonestar6 also its registered block geometric mean), matched (per-rank throughput at the smallest unit and at 8 ranks), workload_identity (model, batch, sequence, steps, stack, rank unit, flags). |
| `gpu_support_states.csv` | summary (framework x platform states, all and multi-rank), config_change, detail (per config and campaign, with observed transport and decisive environment), certificate (Tables XII/XVI counts). |
| `gpu_energy.csv` | ladder_scale (PIR_P, S_P, PPSE_P), single_scale, cross_platform rows, each with window, metering scope, polls per GPU and extrapolation flag. |
| `cpu_metrics.csv` | strong_scaling (all cases, boundaries, backends), et_slope, consistency, cpu_memory, utilization, calibration_cost, break_even, crossover, hindsight_constant, focused, energy_field. |
| `complexity_evidence.csv` | One row per solution: interventions, failure modes (counts and cited claims), launcher/code size, dependencies. |
| `metrics.json` | Everything above plus source manifest with sha256. |
| `METRICS.md` | Readable summary with all caveats. |

## Known gaps

- No GPU scale is common to all four platforms. Lonestar6 scales by 3-GPU nodes (3/6/12/24); Stampede3 H100, rented
  H100 and PVC share 1/2/4/8 ranks, and only the two H100 lanes share a topology at 8 ranks.
- The smallest unit differs by platform (single device without a DDP wrapper; DeepSpeed engine at world size 1; a
  3-rank DDP node), so matched-factor efficiencies do not cross the same communication boundary.
- The rented H100 wave is a different implementation (DeepSpeed bf16 engine, gradient clipping, CUDA-event timer,
  profiler on); treat its throughput as a mismatch, not a like-for-like workload.
- Lonestar6 per-GPU throughput is far below the Stampede3 H100 value (ratio in METRICS.md Section 1.3) for the same model
  dimensions; the archive does not explain it.
- PVC ranks are tiles (FLAT hierarchy); tile-to-card mapping is not recorded in the legacy ladders, so per-card PVC
  values are not established. PVC has no power data.
- Stampede3 H100 two-node transport is unrecorded for ladder6r8; ladder2 runs labelled native used TCP according to the
  archive notes. Several PVC native runs carry nondefault IPC and device-hierarchy settings whose necessity is unknown.
- Energy uses GPU board power of the rank-0 node only; multi-node power is extrapolated; Stampede3 measured windows have very few
  polls per GPU (see gpu_energy.csv); whole-run windows are dominated by initialization. No strong-scaling GPU ladder exists, so PPSE
  uses scaled (weak) speedup. No cross-platform energy comparison is matched.
- FSDP2, Megatron Core and JAX have outcome evidence only, on one platform, under one required configuration change.
  TP and PP are categorical only.
- CPU: three worker counts within one node; no intervals in the source; threading CPU-seconds and summed RSS cannot be
  attributed; no CPU energy exists; the focused extension is Lonestar6-only.
- Some failure facts are cited from claim tables or archive notes rather than
  recomputed from raw logs; METRICS.md says where.
- Intervention counts in `complexity_evidence.csv` follow a stated counting rule over recorded changes; they are not a
  complexity score and do not establish that a change was necessary.
