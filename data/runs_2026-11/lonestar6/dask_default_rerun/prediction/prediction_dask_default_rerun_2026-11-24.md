# Prediction: Dask default (14 x 8) against 112 x 1 on the paper's CPU workload (rerun of 2026-11-24)

Written 2026-11-24, before the job was submitted. Its SHA-256 is in `prediction_dask_default_rerun_2026-11-24.sha256`. Both files are copied to
`/scratch/08447/<user>/nnopp-usefulness/dask_default_rerun/prediction/` before submission; the copy on the cluster,
with its modification time, is the record.

**This prediction is not blind.** The 11-23 job (3608628, node c310-006) already ran both Dask settings on this
workload, three sessions each, and its result JSONs hold the resident batch times. The 11-23 analysis did not read
them. The values below come from those JSONs, computed by `analyze_dask_default_rerun.py --from-11-23`, and from the
campaign values in `analysis/cpu_metrics.csv`.

Workload: 20 Newsgroups, N=168 tasks, K=4 batches, one Lonestar6 node, P = 112 task slots. T_ss is the mean of
batches 2 to 4 of a session, T_sess the session's `end_to_end_seconds`. D = default minus 112 x 1, Q = default over
112 x 1, over 12 alternating pairs. U = T_ref,ss / (112 T_ss) with the same job's serial session as T_ref.

| Quantity | Prediction | Basis |
|:--|:--|:--|
| Steady state, D_ss | negative, 95% interval excludes 0 (outcome A) | 11-23: D_ss = -0.535 s [-0.623, -0.447], default faster in 3 of 3 rounds |
| Steady state, Q_ss | about 0.88 | 11-23: 0.883 [0.870, 0.896] |
| T_ss, default | about 4.04 s | 11-23: 4.042 s [3.890, 4.194] |
| T_ss, 112 x 1 | about 4.58 to 4.60 s | 11-23: 4.577 s [4.338, 4.816]; campaign (Table V): 4.5987 s |
| Complete session, D_sess | negative, 95% interval excludes 0 | 11-23: D_sess = -3.901 s [-7.261, -0.542], 3 of 3 rounds |
| Complete session, Q_sess | about 0.87 | 11-23: 0.875 [0.770, 0.979] |
| T_sess, 112 x 1 | above the campaign's 28.16 s, near 31 s | 11-23: 31.05 s [30.20, 31.91]; campaign: 28.1598 s |
| Serial T_ref,ss | 235 to 241 s per batch | campaign, six sessions: resident means 235.373 to 240.113 s; T_1 = 236.853 s |
| Serial T_ref,sess | 947 to 965 s | campaign, six sessions: 947.05 to 964.47 s |
| U, default | about 0.52 | 11-23 with the campaign reference: 0.523 [0.504, 0.544] |
| U, 112 x 1 | about 0.46 | 11-23 with the campaign reference: 0.462 [0.439, 0.487]; campaign E_ss: 0.4599 |
| Bridge B1 and B2 | both pass | 11-23 112 x 1 T_ss is 0.5% below the campaign's |

Reasoning in one line: on 11-23 the default's 14 processes started faster (`backend_construction_seconds` 1.47 to
1.51 s against 2.44 to 2.57 s in the same JSONs) and also ran each batch faster than 112 single-threaded processes,
against the 11-23 prediction (`prediction_cpu_defaults_2026-11-23.md`), which expected the 8 threads sharing each
process to slow the fits; nothing in this job changes the conditions of that measurement except the node and the
number of sessions.
