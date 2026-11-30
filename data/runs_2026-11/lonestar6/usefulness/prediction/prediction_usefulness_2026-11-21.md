# Prediction: usefulness U per method written before any of its jobs

Written 2026-11-21 (local; 2026-11-22 UTC) before
any of its jobs was submitted. The SHA-256 of this file and of `prediction_inputs_usefulness_2026-11-21.json` is in
`prediction_usefulness_2026-11-21.sha256`. All three files and `predict_usefulness.py` are copied to Lonestar6
(`/scratch/08447/<user>/nnopp-usefulness/prediction/`) before the first submission. The folder is not a git
repository, so the copy on the cluster, with its modification time, is the commit record.

Numbers come from `predict_usefulness.py` (output `prediction_inputs_usefulness_2026-11-21.json`). The model and the
rules below are fixed here and are not changed after the runs.

## Definitions used by the analysis (fixed before the runs)

- U(H) = H R* / (C + H R); tau = C / R; H* = C / (R_default - R), "never" when R_default <= R.
- Machine time is in node-seconds: every run holds one whole node.
- Tested set: a method's candidates are its ladder configurations and its untested default. The default is among the
  tested candidates, so C includes its calibration runs. C without the default is also reported.
- R* is the fastest candidate of the method for each case by the mean over the 3 rounds, found in hindsight.
  R, R* and R_default are computed per round (the same per-case choices in every round), and U and H* get a
  Student-t 95% interval over the 3 rounds with C held fixed. C is one calibration pass, so it has no interval.
- A failed run is excluded and listed. If a candidate lacks a completed run in a round, that round is dropped for
  every quantity that needs the candidate.

### CPU (Lonestar6 `development`, 1 node, 128 cores)

- Methods: Loky (joblib), threading (joblib_threading), Dask, Ray.
- Candidates: 14, 56 and 112 workers, plus the untested default: the worker count the library resolves when the
  user sets none. This is probed on the compute node in the first job and frozen in a file that every later job reads.
- Calibration (gives C and the recommendation) copies the one-case rule (`fresh`, "Cal112/3"): the case of 112
  tasks in 3 batches, two fresh sessions per candidate. One recommendation applies to all four cases. The serial
  session of the original rule is dropped, because serial is not a configuration of any method. Check: 2 sessions
  of every candidate at N=112, K=3 plus serial reproduce the rule's 1,634.13 node-s from `cpu_metrics.csv`.
- The recommendation is the candidate with the lowest mean complete-session time over its two calibration sessions.
  It is written to `recommendation_cpu.json` on the cluster at the end of calibration, before any reuse run is
  analyzed.
- Reuse runs: every candidate on the four cases (N=56 and 168 tasks, K=1 and 4 batches), one fresh session per run,
  3 rounds. Method order and candidate order rotate with the round index.
- R is the sum over the four cases of the recommendation's complete-session time.
- Time boundary: the primary time of every run is the harness `end_to_end_seconds` (fresh process launch to exit, as
  measured by the harness). The existing C (1,634 node-s) and R (137.5 s for Loky with 14 workers) use this boundary,
  and so does this prediction. The script's own launch and exit stamps around `srun` are recorded too and reported
  as a second boundary. On 11-19 they were about 1.5 s longer per run (Loky 28.64 s against 27.10 s).

### GPU (Lonestar6 `gpu-a100-dev`, 1 node, 3 A100)

- Methods: DDP, FSDP2, Megatron Core, tensor parallelism (TP), with `nnopp_tompecs_bench.py` and W-large (705M), as on
  11-19. JAX and pipeline parallelism are not measured: this harness has no JAX or pipeline mode, and the Lonestar6
  JAX and pipeline harnesses (`nnopp_jax_bench.py`, `ds_pp_power_bench.py`) have no W-large model.
- Candidates: 1 GPU; 2 and 3 GPUs at default settings; 2 and 3 GPUs with direct copies (`NCCL_P2P_LEVEL=SYS`). The
  untested default is 3 GPUs at default settings.
- Calibration: one run per candidate, 3 warm-up and 15 measured steps. C is the sum of their launch-to-exit times.
  The recommendation is the candidate with the highest measured tokens/s in calibration.
- Reuse: 3 rounds per candidate, 5 warm-up and 60 measured steps, order rotated by round.
- One training task (one reuse) is 1,000 steps of 12,288 tokens (the DDP global batch on 3 GPUs), so every candidate
  does the same work. Its machine time is the run's overhead (launch to exit minus the time of all its timed steps)
  plus 12,288,000 tokens divided by the run's measured tokens/s. This is the construction of 11-19 Appendix C,
  section 4. A task of 1,000 of a candidate's own steps would make 1 GPU look about 3 times cheaper, so it is not used.
- Loss rule: a run is invalid when its loss does not move, that is, every logged loss is within 0.001 of the first
  one. "Last below first" is not the rule, since valid short TP runs on 11-19 ended above their first loss.

## Predictions

The CPU numbers use the older campaign's complete-session times (`cpu_metrics.csv`). No existing run used 128 workers,
so the default is predicted with the 112-worker values. Under that proxy the default ties with 112 workers, so it
cannot be ranked against the recommendation, R_default equals R, and H* is "never" for all four libraries.

| Method | Recommendation | C (node-s) | R (s) | R* (s) | R_default (s) | R*/R | tau | H* | U(10) | U(100) | U(1000) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Loky | 112 workers | 169.0 | 56.3 | 54.9 | 56.3 | 0.974 | 3.00 | never | 0.749 | 0.946 | 0.971 |
| Threading | 112 workers | 178.8 | 64.2 | 56.3 | 64.2 | 0.877 | 2.79 | never | 0.686 | 0.854 | 0.875 |
| Dask | 112 workers | 205.8 | 71.3 | 67.9 | 71.3 | 0.952 | 2.89 | never | 0.739 | 0.925 | 0.949 |
| Ray | 112 workers | 271.3 | 106.6 | 103.3 | 106.6 | 0.969 | 2.55 | never | 0.773 | 0.945 | 0.967 |
| DDP | 3 GPUs, direct copies | 441.3 | 447.7 | 447.7 | 4,123.0 | 1.000 | 0.99 | 0.12 | 0.910 | 0.990 | 0.999 |
| FSDP2 | 3 GPUs, direct copies | 502.2 | 652.3 | 652.3 | 2,951.8 | 1.000 | 0.77 | 0.22 | 0.929 | 0.992 | 0.999 |
| Megatron Core | 3 GPUs, direct copies | 723.6 | 1,091.2 | 1,091.2 | 8,404.9 | 1.000 | 0.66 | 0.10 | 0.938 | 0.993 | 0.999 |
| TP | 3 GPUs, direct copies | 292.8 | 1,053.1 | 1,053.1 | 4,716.1 | 1.000 | 0.28 | 0.08 | 0.973 | 0.997 | 1.000 |
| JAX | not measured | | | | | | | | | | |
| Pipeline parallelism | not measured | | | | | | | | | | |

GPU inputs: the 11-19 runs (Appendix B; means in `results_tompecs_2026-11-19.json`): 1 GPU (phase 2), 3 GPUs with
direct copies (phase 3) and at default settings (phase 4), and the phase 1 calibration runs (3 GPUs, 3 + 15 steps).
The 1-GPU calibration run is predicted as its overhead plus 18 one-GPU steps. The 2-GPU candidates have no existing
data: their calibration runs are predicted with the 3-GPU calibration time of the same setting, and they are assumed
slower than 3 GPUs with direct copies, so they change C only.

Expected shape: on the CPU the testing cost is about 3 reuses and R*/R is 0.88 to 0.97, so U rises from about 0.7
at H = 10 toward that ceiling. On the GPU testing
costs under one reuse and picks the fastest candidate, so U is above 0.9 at H = 10, and testing beats the untested
default within the first reuse (H* of 0.08 to 0.22).

## How the measurement is compared

Each measured value is set beside its predicted value in the results md. Error = measured minus predicted. Where the
prediction rests on a proxy (the CPU default at 128 workers, the 2-GPU candidates), the md says so beside the row.

## Disclosure

The 11-19 GPU runs and the older CPU campaign are the only inputs. No run of this campaign existed when this file was written.
