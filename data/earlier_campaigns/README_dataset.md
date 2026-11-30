# Run records and analysis scripts for a multi-dimensional benchmark of parallel machine learning

This package holds every record and script behind the values in the paper "A Multi-Dimensional Benchmark for Parallel
Machine Learning Systems".

## Contents

| Folder | What it holds |
|---|---|
| `raw/benchguard/` | GPU run records: per-run JSON and logs, launch scripts, power samples and support-state evidence for data, tensor and pipeline parallelism, FSDP2, Megatron Core and JAX on Lonestar6 A100, Stampede3 H100, a cloud H100 system and Stampede3 PVC. |
| `raw/cpu_study/` | CPU run records: session JSON for Loky, threading, Dask and Ray on Lonestar6 and Stampede3, configuration files and the job ledger. |
| `derived/` | Metric tables computed from the raw records (`gpu_performance.csv`, `gpu_energy.csv`, `gpu_support_states.csv`, `cpu_metrics.csv`, `complexity_evidence.csv`), `metrics.json` and `METRICS.md`. |
| `scripts/analysis/` | Scripts that read `raw/` and write `derived/`. |
| `scripts/paper/` | Scripts that read `derived/` and compute the bounded measures, tables and figures in the paper. |
| `inventory/` | Inventories of the source records. |
| `MANIFEST.csv` | Every file in this package with its size and sha256. |
| `REDACTIONS.csv` | Every redaction made to a text file, by rule. |

## Reproducing the paper's values

1. `python -I scripts/analysis/run_all.py` rebuilds `derived/` from `raw/`.
2. `python scripts/paper/v2_metrics.py` and `python scripts/paper/make_artifacts.py` recompute the bounded measures,
   tables and figures. They need Python 3.10 or later and matplotlib.

Paths inside the scripts and records point to `raw/benchguard` and `raw/cpu_study`. Adjust the root constants at the
top of each script if the package is unpacked elsewhere.

## Redactions

User names, e-mail addresses, home-directory names and allocation accounts were replaced with `<user>`, `<email>`,
`<author>` and `<account>`. No measured value was changed. The sha256 values recorded inside `derived/metrics.json`
are those of the original records, so a redacted text file differs from its recorded hash; `REDACTIONS.csv` lists
which files were changed and how often.
