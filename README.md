# NNoPP benchmark: run data and code for the TOMPECS paper

Run records, derived metric tables and the scripts behind the paper "A Multi-Dimensional Benchmarking Approach for
Evaluating Parallel Training Methods in Machine Learning".

Start with `RESULTS.md`: one file with every value the paper prints and the file it comes from, every derived metric
table, and one row per run for every campaign.

## Layout

| Folder | What it holds |
|---|---|
| `RESULTS.md` | All results in one file (five parts: paper values, derived metrics, October 2026 runs, November 2026 runs, code). |
| `data/earlier_campaigns/` | Raw records of the BenchGuard GPU runs and the CPU study (Lonestar6, Stampede3, a cloud H100 system, Stampede3 PVC), with their inventories. |
| `data/derived/` | Metric tables computed from the raw records (`gpu_performance.csv`, `gpu_energy.csv`, `gpu_support_states.csv`, `gpu_ext2610.csv`, `cpu_metrics.csv`, `complexity_evidence.csv`), `metrics.json`, `METRICS.md`, the CPU worker ladder (`cpu_r7.json`), and `_fragments/` (each metric script's results and source list, which `build_report.py` merges). |
| `data/runs_2026-10/` | October 2026 runs on Lonestar6 (A100, CPU) and Stampede3 (H100). |
| `data/runs_2026-11/` | November 2026 runs on Lonestar6: TOMPECS runs, follow-up jobs, usefulness per method. `lonestar6/tompecs_full/` holds the full 11-19 CPU session JSONs and GPU prediction-job records. `analysis/` holds the reports, run records and generated tables. |
| `data/runs_2026-11/lonestar6/cpu_defaults/` | CPU library defaults against the benchmark's settings at 112 task slots (2026-11-23): every session record, log and the compact extract `cpu_defaults_slim.json`. Report: `analysis/cpu_defaults_2026-11-23.md`. |
| `data/runs_2026-11/lonestar6/dask_default_rerun/` | Dask with its own default (14 workers x 8 threads) against 112 x 1 on the paper's CPU workload (2026-11-24), the source of the last two sentences of the paper's Statistics paragraph. Report: `analysis/dask_default_rerun_2026-11-24.md`. Its outcome letter follows a rule fixed before the job, from the 95% interval of the paired steady-state difference (default minus 112 x 1): A below 0, B containing 0, C above 0, X if a gate failed. |
| `data/runs_2026-11/analysis/usefulness_review_2026-11-23/` | The scripts and values behind the usefulness measure U (reference efficiency) and the other definitions computed beside it, including the one-node S_log values of the scorecard. |
| `data/runs_2026-11/analysis/recompute_audit_2026-11-24/` | An independent recomputation of U from the derived tables (`recompute_u.py`) and other checks of the reported values. |
| `paper_values/generated/` | Value files: `NUMBERS_v2.json` and `NUMBERS.json`, whose keys the paper's numbers are matched against, and `radar_values.json`. The tables (`tab_*.tex`) are not stored: `code/paper/make_artifacts.py` and then `code/paper/v2_metrics.py` write them here, and `.gitignore` keeps them out of commits. The paper inputs eight of them; `tab_gpu_weak.tex`, `tab_use.tex` and `tab_usefulness.tex` are written but not input. |
| `code/analysis/` | Scripts that read the raw records and write `data/derived/`. |
| `code/paper/` | Scripts that compute the paper's measures, tables and figures. |
| `code/runs_2026-10/`, `code/runs_2026-11/` | Harnesses, Slurm scripts and analysis scripts for the Lonestar6 and Stampede3 campaigns, and the hashed predictions written before each campaign. |
| `MANIFEST.csv` | Every file with its size and sha256. |
| `REDACTIONS.csv` | Every redaction made to a text file, by rule. |
| `LARGE_FILES.md` | Text files over 100 MB, stored gzipped. |
| `LICENSE`, `LICENSE-DATA` | The MIT License for the code and CC BY 4.0 for the data. |

## Run order

1. Raw records to derived tables: the scripts in `code/analysis/` (driver `run_all.py`).
2. Derived tables to paper values: `code/paper/make_artifacts.py`, then `code/paper/v2_metrics.py`, in this order:
   both write `tab_cpu_perf.tex` and `tab_scorecard.tex`, and the paper's are the
   `v2_metrics.py` versions. Together they write the paper's tables into `paper_values/generated/`; the ACM
   layout also wraps the tabular of `tab_scorecard.tex` and `tab_large.tex` in a `\resizebox` line, which the scripts do
   not write. `compute_usefulness.py` in
   `usefulness_review_2026-11-23/` reads `tab_large.tex` and `tab_scorecard.tex`, and `make_design6.py` and
   `make_design7.py` read `tab_scorecard.tex`, so run them after this step. Fig. 5
   is drawn by `make_design7.py` (option `C`, five spokes per panel) from `scorecard_data.json`. `fig_radar.py`
   still draws the earlier design with `make_design6.py`, so copy `design7_C.pdf` to
   `figures/fig_radar.pdf` after it.
3. Campaigns: submit with the Slurm scripts in `code/runs_2026-1*/`, analyse with
   `analyze_*.py` and `record_tompecs.py`. Part 5 of `RESULTS.md` lists every script with what it reads and writes.

Each script computes its paths from its own location in this repository, so it runs from a checkout as it is, from any
working folder (`python -I <script>`). It writes its outputs where the repository keeps them, over the stored copies;
`git diff` after a run shows what changed. `_common.py` and `cpu_resource_inventory.py` read the two `tasks.csv` files
from their gzipped copies (`LARGE_FILES.md`). Some raw-record paths are longer than 260 characters, so on Windows clone
with `git clone -c core.longpaths=true <repository URL>`, or run `git config core.longpaths true` in an existing
checkout.

`make_design6.py`, `make_design7.py` and `fig_radar.py` cannot run here because they read the paper source, its
figure sources or other files this repository does not hold. These run but stop or do not reproduce their stored
output in full:

- `round7_reanalysis.py` stops: the `scal_gpu` lanes of `NUMBERS_v2.json` include
  `Lonestar6 A100 PP (microbatched)`, which the script predates and has no efficiency rows for. With that lane skipped
  it reads the same source files as its stored output and computes the same values from them; five lines of
  `round7_summary.md` differ, all values it reads from `NUMBERS_v2.json` (Megatron Core per-run coverage and one
  S_log), because the stored output was written against an earlier `NUMBERS_v2.json`.
- `compute_slog_span.py` stops: it reads `gpu_cells.DDP.S_log` in `NUMBERS_v2.json` as a list, as an earlier
  version of that file held it, and the file here holds one number.
- `build_report.py` (and `run_all.py`, which runs it last) writes `metrics.json` and `METRICS.md` from the stored
  fragments, which are newer (2026-10-21) than the stored `metrics.json` (2026-10-17), so the energy and complexity
  sections differ.
- `complexity_evidence.py` writes `(claim not found)` in place of the CPU failure claims its stored output quotes; the
  counts and packages are the same.
- `combine_results.py` writes the first part of `ALL_RESULTS_2026-11-19.md`; the later sections were added after it ran.

The other analysis and paper scripts reproduce their stored outputs apart from file paths, the sha256 values of
redacted or edited source files, and lines of the Markdown reports and text outputs that were
shortened or reworded for the release. The tables they write are not stored (see the run order). The cluster-side scripts were not
run.

## Not included

- The paper's text. Part 1 of `RESULTS.md` gives each printed value with its section and line, not the sentence,
  caption or table note around it; in its tables, a cell that holds text shows only the numbers in it.

## Redactions

User names, e-mail addresses, home-directory names and allocation accounts were replaced with `<user>`, `<email>`,
`<author>` and `<account>`. No measured value was changed. `REDACTIONS.csv` lists the files changed and how often.
Its rule `source_root_to_relative` marks CPU-study `conditions.csv` files whose absolute archive paths were shortened to
`raw\cpu_study\...` (see `data/earlier_campaigns/README_dataset.md`).
The hashed prediction files (`prediction_*.md`) were redacted too, and lines in them that name
files outside this repository were shortened, so their sha256 differs from the one in the matching
`.sha256` file, which records the original.

## License

Copyright (c) 2026 Abdulfatah Bahbouh. The code (every `.py`, `.sh` and `.sbatch` file, in any folder) is under the MIT
License (`LICENSE`). Everything else, including the run records, derived tables, reports and documentation, is under the
Creative Commons Attribution 4.0 International License (`LICENSE-DATA`).
