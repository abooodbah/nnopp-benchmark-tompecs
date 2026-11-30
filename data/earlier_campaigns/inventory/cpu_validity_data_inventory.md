# CPU-validity study: data inventory for an NNoPP re-analysis

Read-only inventory, 2026-10-15.

- `ORIG` = `raw\cpu_study`
- `REV` = `ORIG\revision_r1\revision`
- Scripts: `inventory\scripts\cpu_strong_scaling.py`, `inventory\scripts\cpu_resource_inventory.py`
- Script outputs: `inventory\cpu_strong_scaling_output.txt`, `inventory\cpu_strong_scaling_results.json`, `inventory\cpu_resource_inventory_output.txt`

Run with `python -I <script> [ORIG]`. Both only read files.

## 0. Where the session-level data lives

| Source | What it holds | Key fields |
|---|---|---|
| `ORIG\results\analysis\continuation_ls6_validation_4\` and `continuation_stampede3_validation_4\` | Cumulative per platform: 52 calibration sessions (label `pilot`, cases 112/3 and 224/3, two nodes, one Slurm job) plus 312 confirmatory primary sessions (cases 56/1, 56/4, 168/1, 168/4; six nodes in four cohorts with 2, 2, 1, 1 nodes). 364 rows each, all `status=ok`. The 624 primary sessions are the 2 x 312 confirmatory rows. | `conditions.csv`: `system, cohort_id, block_id, backend, workers, task_count, requested_batches, status, end_to_end_seconds, first_batch_seconds, resident_batch_median_seconds`. `phases.csv`: `phase` in {`resident_batch_seconds` (one row per resident batch, `index`), `first_batch_seconds`, `end_to_end_seconds`, `framework_import_seconds`, `backend_construction_seconds`, `data_ready_seconds`, `teardown_seconds`, `batch_persistence_seconds`, ...}. `tasks.csv`: `process_cpu_seconds, shared_process_cpu_seconds, rss_after_bytes, process_lifetime_peak_rss_bytes, worker_id, pid, fit_seconds, accuracy`. |
| `ORIG\results\<campaign>\<node>\*.json` | Raw session records | `status`, `error`, `supervisor.process_lifecycle_seconds`, `supervisor.timed_out`, `batches`, `timings` |
| `ORIG\configs\budget_ledger.json` | Original allocation ledger (27.7117 SU of 35) | `jobs[].elapsed_seconds, nodes, state, accounted_su, rate_su_per_node_hour` |
| `REV\evidence_tables\original_primary\*.csv` | Paper tables (byte copies of `results/rendered/primary_complete_20260925/`) | `policy_profile_costs.csv`, `shared_profile_costs.csv`, `net_scenarios.csv`, `paired_cohort_totals.csv`, `policy_case_summary.csv`, `coverage.csv`, `retrospective_constant_reference.csv` |
| `REV\focused_ls6_20260930\FOCUSED_NUMBERS.json` | Focused LS6 extension (F5) | `cohort_maps, decisions, economics, summary, placement, placement_phases, post_hoc_run_position` |

Timing boundaries (claim O21): **complete session** = `end_to_end_seconds`, a fresh outer process from child launch to exit, including imports, worker readiness, input hashing, all batch maps, driver checks, sidecar writes, teardown and final persistence. **Resident** = mean of batches 2..K (`resident_batch_seconds`); for K=3 this is the mean of the two resident batches. **Batches** = first + sum of resident batch map timers. Serial reference sessions are timed separately, at the same task count and batches, with the same harness (O21).

## 1. Strong scaling (NNoPP Performance eq. 6, Scalability eq. 7)

### Method

`cpu_strong_scaling.py` reads `validation_4/conditions.csv` and `phases.csv` for both platforms. For each case (N tasks per batch, K batches), backend and P in {14, 56, 112}, it averages nodes within each cohort (`cohort_id` = Slurm job), then weights cohorts equally. This is the CPU study's rule. Calibration cases 112/3 and 224/3 have one cohort of two nodes, so they are a two-node mean. T1 is the serial session for the same case under the same averaging. S = T1/TP, E = S/P. The ET slope is the OLS slope of E on the scale level, reported per worker and per log2(P), over {14, 56, 112}, and also over {1, 14, 56, 112} with E1 = 1. NNoPP does not say which axis to use, so all three are given. The cohort means reproduce the CPU study exactly: for example LS6 168/4 loky112 complete = 23.216 s and loky14 = 75.085 s, matching `policy_case_summary.csv` `mean_seconds_equal_cohorts` (23.21647804, 75.08482938).

Backends: `joblib` = loky, `joblib_threading` = threading, `dask`, `ray`. All six cases have serial baselines on both platforms. Resident time needs K >= 2, so the K=1 cases only have batch and complete-session values.

### Chosen case: N = 168 tasks, K = 4 batches (held-out, 4 cohorts, 6 nodes per platform)

Serial T1: LS6 resident 236.853 s per batch, complete 952.441 s; SPR resident 297.676 s, complete 1195.859 s.

**LS6 (AMD EPYC 7763)**

| Backend | P | Resident TP (s) | E resident | Complete TP (s) | E complete |
|---|---:|---:|---:|---:|---:|
| loky | 14 | 17.493 | 0.967 | 75.085 | 0.906 |
| loky | 56 | 5.500 | 0.769 | 28.760 | 0.591 |
| loky | 112 | 4.116 | 0.514 | 23.216 | 0.366 |
| threading | 14 | 17.644 | 0.959 | 75.364 | 0.903 |
| threading | 56 | 5.881 | 0.719 | 28.351 | 0.600 |
| threading | 112 | 4.714 | 0.449 | 26.661 | 0.319 |
| dask | 14 | 18.498 | 0.915 | 81.557 | 0.834 |
| dask | 56 | 5.670 | 0.746 | 30.936 | 0.550 |
| dask | 112 | 4.599 | 0.460 | 28.160 | 0.302 |
| ray | 14 | 17.897 | 0.945 | 87.748 | 0.775 |
| ray | 56 | 5.579 | 0.758 | 39.997 | 0.425 |
| ray | 112 | 4.271 | 0.495 | 35.799 | 0.238 |

**Stampede3 SPR (Xeon Max 9480)**

| Backend | P | Resident TP (s) | E resident | Complete TP (s) | E complete |
|---|---:|---:|---:|---:|---:|
| loky | 14 | 21.802 | 0.975 | 93.614 | 0.912 |
| loky | 56 | 7.410 | 0.717 | 36.229 | 0.589 |
| loky | 112 | 5.278 | 0.504 | 28.376 | 0.376 |
| threading | 14 | 26.506 | 0.802 | 111.053 | 0.769 |
| threading | 56 | 8.328 | 0.638 | 38.536 | 0.554 |
| threading | 112 | 5.681 | 0.468 | 32.931 | 0.324 |
| dask | 14 | 21.842 | 0.973 | 96.693 | 0.883 |
| dask | 56 | 7.443 | 0.714 | 39.449 | 0.541 |
| dask | 112 | 6.386 | 0.416 | 36.855 | 0.290 |
| ray | 14 | 21.992 | 0.967 | 106.671 | 0.801 |
| ray | 56 | 8.537 | 0.623 | 52.386 | 0.408 |
| ray | 112 | 6.147 | 0.432 | 44.679 | 0.239 |

**ET slope, dE/dlog2(P) over {14, 56, 112}** (per-worker slope in brackets)

| Backend | LS6 resident | LS6 complete | SPR resident | SPR complete |
|---|---:|---:|---:|---:|
| loky | -0.144 (-0.00462) | -0.177 (-0.00543) | -0.153 (-0.00476) | -0.176 (-0.00538) |
| threading | -0.163 (-0.00519) | -0.188 (-0.00591) | -0.107 (-0.00339) | -0.143 (-0.00452) |
| dask | -0.142 (-0.00467) | -0.172 (-0.00538) | -0.178 (-0.00567) | -0.194 (-0.00597) |
| ray | -0.142 (-0.00460) | -0.179 (-0.00537) | -0.177 (-0.00534) | -0.189 (-0.00559) |

With E1 = 1 included, the complete-session slopes are -0.088 to -0.110 on LS6 and -0.087 to -0.111 on SPR; resident slopes are -0.063 to -0.072 and -0.067 to -0.080.

### The boundary contrast

1. **The ranking changes with the boundary.** On LS6 at P=112, Ray has the second-best resident time (4.271 s, E = 0.495, close to loky's 0.514), but the slowest complete session (35.799 s, E = 0.238). Dask, Ray and loky are within 0.5 s of each other in resident time but 12.6 s apart in complete-session time. SPR shows the same pattern: Ray E is 0.432 resident and 0.239 complete.
2. **Efficiency at P=112 falls by about a third.** Mean E over the four backends: LS6 0.480 resident vs 0.306 complete; SPR 0.455 vs 0.307. At P=14 the gap is small (LS6 0.947 vs 0.855), so the complete-session boundary makes the ET slope steeper for every backend on both platforms.
3. **The "batches" boundary (sum of map timers) behaves like the resident boundary** (LS6 loky112 E = 0.515 vs 0.514 resident). The loss is therefore outside the batch maps: imports, runtime start, worker preparation, teardown and persistence. That is the fixed per-session cost.
4. **When there are fewer tasks, the complete session gets worse as P grows.** At N=56, K=4 on LS6, complete-session time *rises* from P=56 to P=112 for every backend (loky 13.522 to 14.455 s, threading 12.661 to 15.367, dask 16.166 to 17.702, ray 25.017 to 26.458). Resident time is flat (1.949 to 1.923 s for loky) because only 56 tasks exist. At N=56, K=1, P=112 the complete-session E is 0.09 for loky and 0.05 for Ray. A positive "scale coverage" at 112 would therefore be misleading for small N.
5. **Number of batches (reuse within the session) matters as much as P.** At LS6 N=168, loky112 complete-session E is 0.206 for K=1 and 0.366 for K=4. Resident E (0.525 from batches, K=1) is unchanged.

The other cases (224/3, 112/3, 56/4, 56/1, 168/1) are in `cpu_strong_scaling_output.txt`. Example: 224/3 at P=112 gives LS6 resident E 0.596 (loky) / 0.521 (ray) against complete 0.405 / 0.243. SPR gives 0.587 / 0.507 against 0.418 / 0.256.

**Limits.** There are only three scale levels, all within one node, and they are not powers of two, so ET slope depends on the axis. Cohorts are temporal replicates, nodes within a cohort are not, and the CPU study reports no intervals. Instrumentation overhead is unquantified. The focused extension has a single scale level (P=8) and no serial session, so it gives **no** strong-scaling data. `placement` in `FOCUSED_NUMBERS.json` is scoped "exploratory equal-total-worker placement; no 1x8 speedup or efficiency".

**Dense Covertype HGB (partial, one session per cell, complete-session only).** From claim O15 and `results\dense_*_01\*.json` `supervisor.process_lifecycle_seconds`: LS6 56/4 serial 667.136 s, threading56 104.279 s, so S = 6.40 and E = 0.114. SPR 56/1 serial 175.367 s, loky112 11.983 s (S = 14.63, E = 0.131), threading56 26.652 s (S = 6.58, E = 0.117). These are not replicated and there is no scale series.

**Additional pilot-labelled scaling.** These are not accepted primary evidence. `ORIG\results\analysis\qualification_ls6_scale_complete\conditions.csv` has LS6 sparse N=112, K=1 for dask, loky and ray at P=14/56/112, with a serial reference at N=224, K=1. `qualification_ls6_complete` and `qualification_spr_complete` have P=4 vs serial on both platforms for 20 Newsgroups, Covertype and HAR (N=4, K=2). That makes a small three-workload portability check possible at P=4.

## 2. Portability (NNoPP eq. 2-4)

### Performance consistency, same case, best time per backend over P

VR = 1 - mean(perf)/max(perf) with perf = 1/T_best over {LS6, SPR}. With two platforms, VR <= 0.5. I also report a speedup-normalized variant (perf = T1_platform / T_best). It is not part of NNoPP v1, but it removes the per-core speed difference, which the raw-time VR mostly measures: serial alone gives VR = 0.10.

**N=168, K=4**

| Backend | Boundary | Best LS6 (s @P) | Best SPR (s @P) | VR | Consistency | Speedup LS6/SPR | Consistency (speedup) |
|---|---|---|---|---:|---:|---|---:|
| serial | resident | 236.853 @1 | 297.676 @1 | 0.102 | 0.898 | 1/1 | 1.000 |
| loky | resident | 4.116 @112 | 5.278 @112 | 0.110 | 0.890 | 57.5/56.4 | 0.990 |
| threading | resident | 4.714 @112 | 5.681 @112 | 0.085 | 0.915 | 50.3/52.4 | 0.980 |
| dask | resident | 4.599 @112 | 6.386 @112 | 0.140 | 0.860 | 51.5/46.6 | 0.953 |
| ray | resident | 4.271 @112 | 6.147 @112 | 0.153 | 0.847 | 55.5/48.4 | 0.937 |
| serial | complete | 952.441 @1 | 1195.859 @1 | 0.102 | 0.898 | 1/1 | 1.000 |
| loky | complete | 23.216 @112 | 28.376 @112 | 0.091 | 0.909 | 41.0/42.1 | 0.987 |
| threading | complete | 26.661 @112 | 32.931 @112 | 0.095 | 0.905 | 35.7/36.3 | 0.992 |
| dask | complete | 28.160 @112 | 36.855 @112 | 0.118 | 0.882 | 33.8/32.5 | 0.980 |
| ray | complete | 35.799 @112 | 44.679 @112 | 0.099 | 0.901 | 26.6/26.8 | 0.997 |

Other cases are in the output file. The extreme is N=56, K=4 resident for Ray: 1.868 s @56 on LS6 vs 3.613 s @56 on SPR, VR = 0.241, consistency 0.759, speedup-normalized 0.824. Best P also differs across platforms in some cases (56/4 resident loky: 112 on LS6, 56 on SPR; threading the reverse).

Notes: (i) The raw-time consistency is 0.85 to 0.92 everywhere and is dominated by LS6 being about 20% faster per core. (ii) The boundary changes which backend looks least portable: Ray is least consistent on resident time (0.847) but among the most consistent on complete time (0.901), because its large fixed start cost dominates on both platforms. (iii) Charge rates differ: LS6 is 1 SU per node-hour and SPR 2 SU per node-hour (`budget_ledger.json` `rate_su_per_node_hour`). A cost-normalized consistency would differ again: SPR loky112 168/4 costs 2 x 28.376 = 56.8 SU-s vs 23.2 on LS6.

### Support and failure outcomes per backend and platform (PlatformCoverage input)

| Experiment | LS6 | SPR | Source |
|---|---|---|---|
| Sparse primary (13 candidates: serial plus 4 backends x 3 P) | 312/312 ok; calibration 52/52 | 312/312 ok; calibration 52/52 | `coverage.csv` (`accepted_cells=312`, `cell_status_counts={"ok":312}`), `validation_4/conditions.csv` |
| Sparse selected-pair confirmation (loky112, threading56 only) | 104 sessions ok (4 x 26-28) | 104 ok (4 x 24-28) | claim O09, `results\decision_confirmation_*` |
| Qualification (P=4, three workloads; P=14/56/112 scale) | all ok (12 + 10 + 8 + 26 bundle) | all ok (12 + 26) | `results\analysis\qualification_*` |
| Dense Covertype HGB, original | threading56 ok, serial ok, **loky14 failed** ("Task observed a cold worker after the data-ready barrier"); dask/ray not reached | loky112 ok, threading56 ok, serial ok, **loky14 failed** (same error); dask/ray not reached | `results\dense_ls6_01\n56_k4_joblib_14.json`, `results\dense_stampede3_01\n56_k1_joblib_14.json` `error`; claim O06: 5 pass, 2 fail, 9 unattempted, 16 unobserved of 32 |
| Dense, revision parallel amendment (LS6 only) | dask ok (100.398 s), ray ok (119.567 s), **threading timed out**, loky unattempted | not run | claims N04, N03 |
| Dense, focused F3 pilot (LS6) | **threading8 HGB32 N16/K3 timed out at 450 s** (16 batch-0 outputs exact) | not run | claims F01-F04 |
| Dense, focused F4 pilot (LS6) | threading ok (48 outputs), dask 2-node fixtures ok (32 + 32), **ray failed at head start: Unix socket path > 107 bytes** | not run | claim R5_03 |
| Dense, focused F5 (LS6) | all four backends at P=8 accepted, 20/20 sessions; 2-node dask and ray ran on both hosts | not run | `FOCUSED_NUMBERS.json` `accepted_sessions=20`, claims G01, R5_01-02 |

Every focused and revision run is LS6-only. Dense portability across platforms therefore rests on one SPR allocation.

## 3. Usefulness and cost

### Calibration acquisition cost per policy (original primary)

`REV\evidence_tables\original_primary\policy_profile_costs.csv`, field `profile_node_seconds` (complete required session sums, excluding unassigned allocation overhead):

| Policy (name / file name) | Sessions | LS6 node-s | SPR node-s |
|---|---:|---:|---:|
| Cal112/3 / `fresh` | 26 | 1634.131 | 2045.616 |
| Resident / `steady` | 26 | 3026.667 | 3785.132 |
| CalBest, phase-wave, whole-wave, affine, phase_linear / `calibration_best, phase, whole_wave, affine, phase_linear` | 52 | 4660.799 | 5830.748 |
| Fixed loky14 / `fixed` | 0 | 0 | 0 |

`shared_profile_costs.csv`: the shared acquisition is the union, 4660.80 (LS6) and 5830.75 (SPR) node-s. Calibration receipts record 4687.07 and 5861.42 node-s (unassigned 26.27 and 30.67). Allocation is 2 x 2360 = 4720 and 2 x 2938 = 5876 node-s (`budget_ledger.json`).

### Net benefit and break-even (derived from `net_scenarios.csv`, `level=cohort`, `baseline=fixed`)

Saving per four-case trace vs fixed loky14 (`operating_saving_per_trace_node_seconds`) and break-even H* = profile cost / saving:

| Policy | LS6 saving/trace (4 cohorts) | LS6 H* | SPR saving/trace | SPR H* |
|---|---|---:|---|---:|
| Cal112/3 | 79.73, 80.75, 81.93, 82.31 | 19.9-20.5 | 105.14, 103.17, 103.79, 103.94 | 19.5-19.8 |
| Resident | same choices as Cal112/3 | 36.8-38.0 | same | 36.0-36.7 |
| phase-wave | 84.17, 83.59, 84.95, 85.99 | 54.2-55.8 | 107.58, 107.43, 106.00, 104.50 | 54.2-55.8 |
| CalBest | = Cal112/3 savings | 56.6-58.5 | | 55.5-56.5 |

Claims O05 and O17: no procedure repays at H = 1 or 10; all are positive at H = 100, where Cal112/3 retains more than phase-wave in every cohort; at H = 1000, phase-wave wins 2/4 LS6 cohorts and 1/4 SPR cohorts. The derived phase-vs-Cal112/3 crossover from equal-cohort means is (4660.8 - 1634.1)/3.492 = **867 traces on LS6** and (5830.7 - 2045.6)/2.370 = **1597 traces on SPR**. The per-cohort table is `tab:primary-cohort-cost`, with H = 100 values -2,582.8 to -3,728.9 node-s and H = 1000 values +1,411.5 to -3,223.0. Resident minus phase per trace is 3.492 s (LS6) and 2.370 s (SPR) in primary validation and 2.901 / 3.316 s in confirmation (`original_summary.csv`). The hindsight best constant is loky112 on both platforms (`retrospective_constant_reference.csv`).

### Focused extension (LS6, dense Covertype HGB, N=32, K=3, P=8)

Note: the focused cohorts are **dense HGB** (`case = dense:covertype:hgb:i32:N32:K3`), not sparse SGD.

- Calibration cost: `economics.*.incremental_profile_node_s` = **410.24717734** node-s. This is the sum of the four `f3_cal0` `complete_s` values: dask 127.383, loky 80.019, ray 115.569, threading 87.275. Claim G02 reports it as 410.25 node-s. Both profiled policies froze loky (complete 80.02 s, lowest resident time 24.59 s). The fixed policy is threading.
- Held-out saving of loky vs threading (`summary.dense_source_complete`): V1 -19.575 s, V2 +12.385 s, V3 -18.048 s. `equal_cohort_mean_saving_node_s` = **-8.4125**. `point_break_even.kind` = `never`. Per cohort, V2 alone would break even at `first_profitable_H` = 34. At H = 100 the net is -2367.75 (V1), +828.27 (V2) and -2215.00 (V3) node-s.
- Loky's batches were faster in every cohort (12.31/13.69/13.45 s). Its non-batch interval was longer by 31.88/1.30/31.49 s (claim G04). A post-hoc first-session worker-preparation excess of 25.21-30.25 s occurs in all five allocations (`post_hoc_run_position[*].excess_s`) and coincides with both losses.
- Placement (exploratory, one allocation): Dask 1x16 92.29 s vs 2x8 101.10 s (ratio 0.913). Ray 1x16 138.14 s vs 2x8 102.60 s (ratio 1.346), with batch times within 0.16 s. Ray's 1x16 session was first in its allocation (worker preparation 33.75 s).

### SU accounting

- Original study: `budget_ledger.json` `reserved_or_spent_su` = **27.7117 SU** of a 35-SU cap (claim O18). Rates are LS6 1 SU per node-hour and SPR 2 SU per node-hour, with a 0.25 h minimum. By kind: LS6 validation 4.717 SU, SPR validation 11.919, LS6 calibration 1.311, SPR calibration 3.264, confirmation 1.0 (LS6) + 2.0 (SPR), dense 0.25 + 0.5, qualification 1.25 (LS6, incl. bundle) + 1.5 (SPR).
- Revision before focused: 1,200 actual node-s of 15,900 reserved.
- Focused: F3 pilot 938 node-s, F4 pilot 602 node-s, F5 3,943 occupied node-s. The minimum-charge estimate is 10,800 node-s (3.0 SU) against an 18,600 node-s (5.17 SU) ceiling. Study estimate: **32.2117 SU of 35** (not a TACC bill). Cumulative actual revision occupancy is 6,683 node-s. Cumulative revision submissions are 26 + 6 = 32 jobs; most were cancelled before allocation.

## 4. Complexity and integrity proxies: recorded failure modes

| Failure mode | Count | Where | Effect |
|---|---:|---|---|
| Unprepared replacement worker ("cold worker after the data-ready barrier") in loky14 dense | 2 sessions (LS6, SPR) | `results\dense_*_01\*_joblib_14.json` `error`, claim O08 | Predictions matched references but the worker-state check failed. Cause (OOM, recycling) is not established (claim C02 is unverified). Both dense allocations stopped (`state=FAILED`). |
| Session timeout, sparse loky112 N55 K3 (revision calibration 3472387) | 1 (0 accepted, 19 unattempted) | claim N01 | 100.87 s at the 100 s cap |
| First-batch cap in diagnostic 3475837 | 1 | job record | 110 node-s, FAILED |
| Import stall: 55/55 dispatched tasks in sklearn/SciPy imports at deadline (3477203, P=112) | 1 job, 55 tasks | claim N05 | No fit or predict was entered. Stack sites: 15 `path_stat`, 39 `create_module`, 1 `get_data`. |
| Dense threading timeout (3477205) | 1 | claim N03 | 1 of 4 dense calibration sessions |
| Dense threading8 HGB timeout at 450 s (F3 pilot 3480055) | 1 | claims F01-F03 | One stack snapshot: 7 threads in `HGB.fit` preprocessing, 1 in `threadpool_info`. 5 dependent jobs auto-cancelled. |
| Ray head start failure: generated Unix socket path > 107 bytes (F4 pilot 3480314) | 1 | claim R5_03 | Fixed by a shorter temporary directory in `agents.py`. Jobs 3480315-3480319 cancelled. |
| Post-run worker census `FileExistsError` (F5 placement 3480469) | 1 | claim G07 | All 4 sessions ok; allocation exit 2:0; gate reported unmet |
| Idev exit cancellation (pilot 3472375) | 1 | job record | Operational |
| Submission rejected (lowercase project) | 1 | `budget_ledger.json` `qualification_ls6_01` `REJECTED_CONFIRMED` | 0 SU |
| Lost SSH control socket at staging | 1 | job record | No job submitted |

Clean-run side: all 624 primary, 104 calibration and 208 confirmation sessions passed, along with 176 F5 pilot outputs. 65 recorded worker generations were absent after cleanup (R5_02). 3,456 task outputs matched references in the parallel amendment.

## 5. Sustainability

- **Power and energy: none.** No `energy_j` or power field exists in any session record. Claim C12 ("Recommendation reduces energy or carbon") is unverified; no energy or bandwidth measurement is implemented. A Slurm energy counter exists in sacct rows but was not validated. PPSE, MBEPR and RUE cannot be computed.
- **Allocation utilization** (`cpu_resource_inventory.py`; accepted-session `supervisor.process_lifecycle_seconds` summed vs `elapsed_seconds x nodes`): overall **55,492 of 56,368 allocated node-s (98.4%)** in the original study. Failed sessions account for 46.0 node-s. By campaign: validation 0.989-0.991, calibration 0.987 (LS6) and 0.992 (SPR), confirmation 0.954-0.962, dense 0.965 (LS6) and 0.881 (SPR), first SPR qualification 0.721. For F5, session sums vs occupied node-s are: calibration 410.25/441 (0.930), V1 688.39/725 (0.950), V2 641.43/675 (0.950), V3 690.12/718 (0.961), placement 868.27/932 (0.932). Charged node-s are higher because of the 15-minute minimum: F5 3,943 occupied vs 7,200 estimated charge.
- **CPU time and memory** (`tasks.csv`, case 168/4, cohort-weighted; scope "task process CPU delta including framework/background work"). These are not node utilization. Task CPU seconds per session are LS6 serial 947.0, loky 956.3 / 1125.4 / 1373.5 at P = 14/56/112, and ray 975.3 / 1108.5 / 1470.5. On SPR they are serial 1185.5, loky 1191.5 / 1425.4 / 1591.6, ray 1207.1 / 1477.5 / 1661.6. CPU work per session rises about 1.45x (LS6) and 1.34x (SPR) from serial to P=112, which is a usable "work inflation" proxy. Threading records 0.0 here because CPU goes to `shared_process_cpu_seconds`. Peak worker RSS: loky about 186 MB per worker (20.6 GB summed at 112), dask about 240 MB (26.0 GB), ray about 250 MB (27.5 GB). The threading process peaks at 974 MB (LS6) and 922 MB (SPR); the summed column is not valid for threads. RUE_memory would need the node memory size, which is in `results\<campaign>\free.txt`.

## 6. NNoPP dimensions the CPU data can and cannot support

| Dimension | Supported? | Basis |
|---|---|---|
| Performance (S, E) | Yes, on two boundaries | 6 cases x 2 platforms x 4 backends x 3 P, plus serial. Shows the boundary dependence that NNoPP v1 leaves unspecified. |
| Scalability (ET slope, coverage) | Partly | Only 3 levels within one node, not powers of two; slope depends on the axis. No multi-node strong-scaling series; placement is 1x16 vs 2x8 once. |
| Portability (consistency) | Yes for sparse SGD on 2 CPU platforms | Coverage is graded only from failure records; dense SPR rests on one allocation; there is no third platform. |
| Usefulness | Yes, quantitatively (beyond v1's yes/no) | Calibration cost, savings, break-even H, and a negative focused result |
| Complexity | Proxy only | Failure-mode catalogue and operational fixes; no rubric scoring was recorded |
| Sustainability | Only node-s, SU, CPU-s and RSS | No power or energy, so no PPSE, MBEPR or RUE_compute |
| Novelty | No | Expert judgement, not data |
