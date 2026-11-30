# Prediction: CPU library defaults against the benchmark's settings (2026-11-23)

Written 2026-11-23 before the job was submitted.
The SHA-256 of this file is in `prediction_cpu_defaults_2026-11-23.sha256`. Both files are copied to Lonestar6
(`/scratch/08447/<user>/nnopp-usefulness/cpu_defaults/prediction/`) before the first submission; the copy on the
cluster, with its modification time, is the record.

R is the complete-session time summed over the four reuse cases (N=168/K=4, N=56/K=4, N=168/K=1, N=56/K=1), both
candidates at 112 task slots on one Lonestar6 node. The prediction is the sign of R_default - R_benchmark (positive
means the library default is slower than the benchmark's settings).

| Library | Predicted sign of R_default - R_benchmark | Reasoning |
|---|---|---|
| Loky | positive, small (within a few percent) | Each task is a model fit of about a second, so `batch_size="auto"` stays near 1 and `max_nbytes="1M"` never applies to the small task arguments; the only cost left is `pre_dispatch="2 * n_jobs"` feeding the 168-task cases in two steps. |
| Threading | positive, small (within a few percent) | Same arguments as Loky, and the fits already share one process and its GIL in both candidates, so the defaults change only dispatch. |
| Dask | positive, large | The default splits 112 slots into 14 processes of 8 threads, so 8 fits share each GIL; fewer processes start and load data faster, but the fits run slower in every batch, and that cost dominates the K=4 cases. |
| Ray | near zero, sign positive | The only change is the object store size, and tasks return small results, so the larger default store mainly adds start-up allocation work. |
