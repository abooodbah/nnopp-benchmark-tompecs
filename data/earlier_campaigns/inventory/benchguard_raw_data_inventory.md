# BenchGuard raw-data inventory for NNoPP (power, scaling, portability, complexity)

Date: 2026-10-15. Read-only investigation of
`raw\benchguard\` (abbreviated `BG\` below).
Most raw run trees are under `BG\review_bundle_2026-09-21\snapshot\...`. Many paths exceed 260 characters; open them with the `\\?\` prefix.

Abbreviations used for long roots:

| Short name | Full path under `BG\` |
|---|---|
| `LS6-PT` | `review_bundle_2026-09-21\snapshot\external\wsl\benchguard-p10-ls6-control\post-terminal\` |
| `P9-RET` | `review_bundle_2026-09-21\snapshot\external\wsl\benchguard-p9-e0c5\retrievals\production-g11\` |
| `LEGACY-H100` | `review_bundle_2026-09-21\snapshot\Benchmarking updated\rebuild\h100\results\` |
| `LEGACY-PVC` | `review_bundle_2026-09-21\snapshot\Benchmarking updated\rebuild\pvc\results\` |
| `RENTED` | `review_bundle_2026-09-21\snapshot\Benchmarking updated\coordination\outputs\agent3_engine\telemetry\task208_tpds_observed_wave_v1\` |

## Short answer

- **Raw wattage exists.** Every power-bearing run keeps the raw per-poll, per-GPU `nvidia-smi power.draw`
  readings in watts. No run stores an energy total in joules, and no node-level (CPU/DRAM/NIC) power exists.
  Only the GPUs of the rank-0 node are sampled; in multi-node runs the other nodes' power is not recorded.
- **Joules per step / sample / token can be computed** for the Lonestar6 A100 runs with a properly aligned
  window (sampler starts after warmup and stops after the 30 measured steps, 250 ms polling, 22 to 32 polls
  per GPU). For the Stampede3 H100 BenchGuard runs (P6, P9) the window is aligned but holds only 1 or 2 polls,
  so values are coarse. The legacy Stampede3 ladders and the rented H100 wave sample the whole run, including
  model build and warmup, so energy per step from them is only an approximation.
- **PPSE is computable at multiple scales, with one stated assumption.** The Lonestar6 weak-scaling ladder
  (1/2/4/8 nodes, 3/6/12/24 A100s, 5 independent blocks) has the collector on at every rung, so PIR_P and a
  scaled speedup S_P exist for each rung. Because only node 0 is metered, cluster power must be taken as
  node-0 power x node count. Legacy Stampede3 H100 (1/2/4/8 GPUs, 10 repeats) and rented H100 (1 to 16 GPUs,
  3 repeats) give further multi-scale ladders with weaker windows. All ladders are weak scaling; the archive
  has no measured strong-scaling run, so a strong-scaling S_P (fixed global problem) cannot be formed.
- The P9 Stampede3 overhead study and the LS6 overhead study are each single-scale (2 H100 nodes and 4 A100
  nodes respectively). The LS6 scaling ladder is the multi-scale source.

---

## 1. Power

### 1.1 What the collector records

There are three sampler implementations in the archive.

**(a) BenchGuard collector, P6/P9 (Stampede3 H100) and P10 (Lonestar6 A100).**
Source: `BG\lonestar6\scripts\p10_ls6_workload.py` lines 866-940 (LS6) and `BG\slurm\p6_anchor_common.py`
around line 305 (Stampede3). The command is

```
nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -lms 250
```

started by global rank 0 as a concurrent subprocess after warmup and a device sync, and terminated after the
last measured step. Output is one line per GPU per poll in GPU index order, with no timestamp and no GPU index
column. The capsule records the registered profile explicitly (LS6 capsule field
`planned_vs_resolved.resolved.measurement_profile.collector_intervention`):

| Field | Value |
|---|---|
| `period_ms` | 250 |
| `scope` | `all_gpus_on_global_rank_zero_node` |
| `sample_value` | `finite_nonnegative_power_draw_watts_per_reported_gpu` |
| `sample_count_unit` | `numeric_gpu_readings_not_polling_intervals` |
| `start` | `after_warmup_and_pre_start_device_sync_before_first_measured_timer` |
| `stop` | `after_all_30_measured_steps` |
| `stdout_artifact` | `collector/power_samples_rank_zero_node.csv` |

The same list is copied into the capsule as `observation.power_watts` (LS6) or into
`raw_metrics.json` as `power_watts` (P6/P9), alongside `observation.step_time_ms` (30 values),
`observation.tokens` (per step), `observation.throughput_tokens_per_s` and `observation.memory_bytes`.
P6/P9 `raw_metrics.json` additionally record `measurement_start_monotonic_ns`, `measurement_stop_monotonic_ns`
and `power.collector_start_monotonic_ns` / `collector_stop_monotonic_ns`, so the sampled window is known
exactly. LS6 capsules do not carry the collector start/stop timestamps; the sum of the 30 rank-0 step times
(5.3 to 7.9 s) matches the number of polls x 0.25 s.

Per-GPU attribution is positional: with 3 GPUs per LS6 node the values come in triplets (GPU 0, 1, 2), and
with 4 per Stampede3 node in quadruplets. Every LS6 file length is a multiple of 3 (66, 72, 75, 78, 93, 96).

**(b) Legacy anchor harness, Stampede3 H100 ladders (pre-BenchGuard).**
`BG\review_bundle_2026-09-21\snapshot\Benchmarking updated\rebuild\h100\h100_anchor_bench.py` lines 147-189
and 334-350. Command: `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1` (1 s polling,
despite an unused `interval_ms=250` argument). Started by rank 0 right after process-group init and stopped
after the run, so the window covers model build, warmup and measured steps. All 4 GPUs of the rank-0 node are
read even when fewer are in use (idle GPUs read about 67-69 W). Per-run summary in `summary_metrics.json`
field `power` = `{status, sample_count, power_w_mean, power_w_max}`; raw values in `power_samples.csv`.
Run start/finish are in `run_manifest.json` (`started_at`, `finished_at`, 1 s resolution).

**(c) Rented H100 SXM wave (task207 telemetry).**
`RENTED\runs\<cfg>\repeats\<rep>\device_metrics.csv` with columns
`sample_time_utc, gpu_index, gpu_timestamp, power_watts, utilization_pct, memory_used_mib, memory_total_mib`.
This is the only source with per-sample timestamps (ms resolution in `gpu_timestamp`), GPU index, utilization
and memory. Cadence is about 2 Hz (0.35 to 0.55 s gaps). Only node 0 is sampled: 2-node runs list GPU indices
0-7 only. The window is the whole run (10 to 20 s) while the 10 measured steps take 0.3 to 0.7 s, and
`step_metrics.csv` has no timestamps, so the measured window cannot be isolated from the power trace. DCGM
was attempted and failed (`dcgm_metrics.json` status `failed`). Summary: `summary_metrics.json` field
`power_aggregate_watts` = `{mean, max}`.

**PVC (Intel Max 1550).** The harness tried `xpu-smi dump` (`rebuild\pvc\pvc_anchor_bench.py` line 161), but
all 61 PVC summaries record `"power": {"status": "absent"}`. No PVC power exists.

### 1.2 Where the raw power is, by campaign

| Campaign | Platform | Path pattern | Runs with power | Scale(s) | Polls per GPU | Window |
|---|---|---|---:|---|---|---|
| P10 LS6 scaling ladder | LS6 A100-PCIE-40GB, 3/node | `LS6-PT\p10_ls6_scale_bNN_nMM\attempt-NN\finalized-bundle\attempt\runs\<run>\collector\power_samples_rank_zero_node.csv` and `capsule.json` | 20 (5 blocks x 4 rungs, all collector on) | 1, 2, 4, 8 nodes (3, 6, 12, 24 GPUs) | 22-32 | 30 measured steps |
| P10 LS6 overhead (collector on/off) | same | `LS6-PT\p10_ls6_scale_bNN_n04\...` (allocations a01-a05) and `LS6-PT\p10_ls6_overhead_a06..a08\attempt-02\...` | 32 on-runs (+32 off-runs with no power) + 3 precondition runs | 4 nodes only | 25 | 30 measured steps |
| P10 LS6 transport pairs | same | `LS6-PT\p10_ls6_transport_a01..a06\...\runs\p10_ls6_transport_aNN_{R,S}` | 12 (6 RDMA, 6 socket; collector on in both) | 4 nodes only | 25-26 | 30 measured steps |
| P9 Stampede3 overhead | Stampede3 H100, 4/node | `P9-RET\aNN\remote\payload\results\overhead\p9_overhead_aNN_bNN_pN_{A,B}\<rep>\raw_metrics.json` and `power_samples.csv` | 32 on-runs (+32 off) | 2 nodes, 8 GPUs only | 2 | 0.44 s measured, 0.70-0.81 s collector |
| P6 Stampede3 boundary/overhead | Stampede3 H100 | `BG\evaluation\p6_archive\live\h100_instrumentation_on\t01..t10\` | 10 | 1 node, 4 GPUs | 1 | 0.27 s measured |
| Legacy Stampede3 ladders | Stampede3 H100 | `LEGACY-H100\ladder{1,2,3roce,4mlx,5gdr,6r8}\<cfg>\rNN\power_samples.csv` | 124 (my count over the snapshot) | 1, 2, 4 GPUs (1 node), 8 GPUs (2 nodes) | 4-15 | whole run |
| Rented H100 wave | H100 SXM, 8/node | `RENTED\runs\{ddp,tp,pp}_{single,multi}_node_scale_K\repeats\repeat_0N\device_metrics.csv` | 60 | 1, 2, 4, 8 GPUs (1 node), 4, 8, 16 GPUs (2 nodes) | 12-43 | whole run |

The accepted LS6 runs were selected by matching `capsule.json` `integrity.capsule_hash` to the 99
`source_bindings` in `BG\lonestar6\releases\p10_ls6_final_2026-09-15\derived\p10_analysis_inputs.json`
(20 scale + 67 overhead incl. 3 precondition + 12 transport). Each run directory has two copies
(`finalized-bundle\attempt\runs\` and `remote-attempt\runs\`); a third copy sits under
`BG\review_bundle_wsl_staging_2026-09-21\post-terminal\`. Only the finalized copy was used.

Sample raw file (LS6 overhead a06 p01 B, 75 values = 25 polls x 3 GPUs; first poll 69.91, 69.14, 68.59 W).
Sample P9 file (8 values = 2 polls x 4 GPUs): 167.20, 168.19, 165.54, 159.87, 221.75, 225.06, 222.11, 237.06 W.

### 1.3 Work done during the window

All BenchGuard capsules record the work, so energy per unit can be normalized:

| Field (LS6 capsule) | Example value |
|---|---|
| `workload.tokens_per_step` | 98304 at 4 nodes (global) |
| `workload.global_batch_size` / `per_rank_batch_size` | 96 / 8 at 4 nodes; global batch = 8 x world size |
| `workload.sequence_length` | 1024 |
| `observation.step_time_ms` | 30 values, e.g. 207.3, 204.8, 209.4 ms |
| `observation.tokens` | 30 x 98304 |
| `workload.model` | TinyTransformerLM, 6 layers, hidden 512, vocab 8192, 27,312,128 parameters, bf16 autocast, AdamW |

Legacy Stampede3 runs record `tokens_per_step`, `step_time_ms` (10 or 20 values) and `global_batch_size` in
`run_manifest.json`. The W-medium workload is TinyTransformerLM with 24 layers, hidden 1024, vocab 32768,
per-rank batch 4. Rented runs record step times and throughput in `step_metrics.csv`; tokens per step follow
from throughput x step time (8192 per GPU).

### 1.4 Feasibility numbers

Script: `<research>\NNoPP Benchmarking Exteneded\inventory\scripts\benchguard_power_feasibility.py`.
Outputs next to it: `benchguard_power_runs.csv` (357 runs, one row each), `benchguard_ppse_feasibility.csv`,
`benchguard_power_single_scale_groups.csv`, `benchguard_power_feasibility.json`.

Definitions used: mean power per sampled GPU = mean of all readings; node-0 power = sum of per-GPU means
(active GPUs only for 1-node legacy runs below 4 GPUs); cluster power = node-0 power x nodes; J/step =
cluster power x median step time; J/sample = J/step / global batch; S_P = throughput_P / throughput_1
(scaled speedup, weak scaling); PIR_P = cluster power_P / cluster power_1; PPSE_P = S_P / PIR_P, which under
weak scaling equals (energy per token at 1) / (energy per token at P).

**Individual runs (examples):**

| Run | Nodes / GPUs | Polls | Per-GPU mean W | Node-0 W | Median step | Global batch | J/step (cluster) | J/sample |
|---|---|---:|---|---:|---:|---:|---:|---:|
| LS6 `p10_ls6_scale_b01_n01_scale` | 1 / 3 | 22 | 96.6 / 92.4 / 98.8 | 287.9 | 179.4 ms | 24 | 51.6 | 2.15 |
| LS6 `p10_ls6_scale_b01_n02_scale` | 2 / 6 | 24 | 95.4 / 136.3 / 70.7 | 302.4 | 200.5 ms | 48 | 121.3 | 2.53 |
| LS6 `p10_ls6_scale_b01_n04_scale` | 4 / 12 | 25 | 88.9 / 96.4 / 88.0 | 273.3 | 209.0 ms | 96 | 228.5 | 2.38 |
| LS6 `p10_ls6_scale_b01_n08_scale` | 8 / 24 | 26 | 80.2 / 96.1 / 104.1 | 280.4 | 215.5 ms | 192 | 483.3 | 2.52 |
| LS6 `p10_ls6_transport_a01_R` (RDMA) | 4 / 12 | 25 | 92.9 / 96.3 / 97.1 | 286.4 | 206.7 ms | 96 | 236.8 | 2.47 |
| LS6 `p10_ls6_transport_a01_S` (socket) | 4 / 12 | 25 | 96.2 / 81.1 / 90.8 | 268.0 | 210.3 ms | 96 | 225.4 | 2.35 |
| P9 `p9_overhead_a01_b01_p1_B` | 2 / 8 | 2 | 194.5 / 196.6 / 193.8 / 198.5 | 783.4 | 14.3 ms | 64 | 22.5 | 0.35 |
| Legacy `ladder6r8/h100p_ws_ddp_1node_scale_4/r01` | 1 / 4 | 6 | 103.8 / 110.2 / 109.0 / 109.1 | 432.1 | 13.5 ms | 32 | 5.8 | 0.18 |
| Rented `ddp_single_node_scale_8/repeat_01` | 1 / 8 | 38 | 121.9 to 133.5 | 1010.5 | 52.2 ms | 64 | 52.8 | 0.83 |

**Single-scale groups (no PIR needed):**

| Group | Runs | Polls/GPU | W per GPU | Cluster W | J/step | J/sample | mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| LS6 4-node collector-on (overhead B runs) | 32 | 25.0 | 90.9 | 1090.9 | 227.3 | 2.368 | 2.312 |
| LS6 4-node RDMA (transport R) | 6 | 25.2 | 90.6 | 1087.0 | 226.7 | 2.362 | 2.306 |
| LS6 4-node socket (transport S) | 6 | 25.0 | 88.7 | 1064.6 | 222.2 | 2.315 | 2.260 |
| Stampede3 P9 2-node collector-on | 32 | 2.0 | 195.4 | 1563.6 | 22.4 | 0.351 | 0.342 |
| Stampede3 P6 1-node instrumentation-on | 10 | 1.0 | 170.5 | 681.9 | 9.1 | 0.285 | 0.278 |

**Multi-scale PIR / PPSE (weak scaling):**

| Ladder | P | Runs | Cluster W | tokens/s | S_P | PIR_P | PPSE_P | J/step | mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LS6 A100 DDP W-small (nodes) | 1 | 5 | 292.9 | 136,378 | 1.000 | 1.000 | 1.000 | 52.8 | 2.148 |
| | 2 | 5 | 566.8 | 245,899 | 1.803 | 1.935 | 0.932 | 113.3 | 2.305 |
| | 4 | 5 | 1069.0 | 472,706 | 3.466 | 3.649 | 0.950 | 222.3 | 2.262 |
| | 8 | 5 | 2133.5 | 847,990 | 6.218 | 7.283 | 0.854 | 496.5 | 2.525 |
| Stampede3 H100 legacy ladder6r8 DDP W-small (GPUs) | 1 | 10 | 94.2 | 683,497 | 1.000 | 1.000 | 1.000 | 1.13 | 0.138 |
| | 2 | 10 | 209.2 | 1,237,105 | 1.810 | 2.221 | 0.815 | 2.77 | 0.169 |
| | 4 | 10 | 430.0 | 2,439,673 | 3.569 | 4.564 | 0.782 | 5.78 | 0.176 |
| | 8 (2 nodes) | 10 | 880.2 | 4,545,984 | 6.651 | 9.343 | 0.712 | 12.69 | 0.194 |
| Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8) | 1 | 5 | 143.2 | 74,286 | 1.000 | 1.000 | 1.000 | 7.90 | 1.928 |
| | 2 | 5 | 316.5 | 125,799 | 1.693 | 2.209 | 0.766 | 20.6 | 2.516 |
| | 4 | 5 | 602.2 | 253,814 | 3.417 | 4.204 | 0.813 | 38.9 | 2.373 |
| | 8 (2 nodes) | 3 | 1190.9 | 322,977 | 4.348 | 8.314 | 0.523 | 120.8 | 3.687 |
| Rented H100 DDP (whole-run window) | 1 | 3 | 121.8 | 300,963 | 1.000 | 1.000 | 1.000 | 3.32 | 0.405 |
| | 2 | 3 | 252.2 | 569,658 | 1.893 | 2.071 | 0.914 | 7.28 | 0.445 |
| | 4 | 3 | 510.2 | 998,007 | 3.316 | 4.190 | 0.792 | 16.8 | 0.511 |
| | 8 | 3 | 1013.9 | 1,317,716 | 4.378 | 8.325 | 0.526 | 50.5 | 0.770 |
| | 16 (2 nodes) | 3 | 2044.9 | 2,563,661 | 8.518 | 16.791 | 0.507 | 104.7 | 0.799 |
| Rented H100 TP (whole-run window) | 1 to 16 | 3 each | | | 1.78 to 9.47 | 2.07 to 16.85 | 0.861 / 0.784 / 0.574 / 0.562 at 2/4/8/16 | | |

Rented 2-node scale-4 and scale-8 runs are excluded from PIR: node 0 reports 4 or 8 GPUs but only 2 or 4 are
active, and the active set is not recorded (idle GPUs read about 70-79 W, active about 121-134 W, so it could
be inferred, but I did not do that).

### 1.5 Caveats that limit what the power numbers mean

1. **Node-0 only.** Every multi-node PIR above assumes the unmetered nodes draw what node 0 draws. LS6 shows
   per-GPU spread of 67.5 to 136.3 W within single runs, so the assumption is not exact.
2. **GPU board power only** (`nvidia-smi power.draw`): no CPU, memory, NIC, switch or cooling.
3. **Tiny workload.** W-small is a 27.3 M-parameter model. A100 PCIe GPUs read about 89-98 W (TDP 250 W) and
   H100s about 75-110 W in the legacy ladders, close to idle. PIR mostly reflects how many idle-ish GPUs are
   allocated. W-medium reaches 150 W average and 453 W peak and is the more meaningful H100 case.
4. **Sample counts.** LS6 has 22 to 32 polls per GPU per run. P9 has 2, P6 has 1. Legacy has 4 to 15 at 1 Hz
   over the whole run. Rented has 12 to 43 at about 2 Hz over the whole run, with measured steps covering only
   about 2-5 % of it, so rented J/step mostly reflects init and idle power.
5. **No timestamps** in the BenchGuard/legacy CSVs; per-GPU attribution relies on nvidia-smi index order.
6. Collector on vs off does not change runtime (LS6 ratio 0.99916, one-sided 95 % upper bound 1.0011, 32 pairs
   in 8 allocations; `BG\lonestar6\releases\p10_ls6_final_2026-09-15\derived\p10_overhead_analysis.json`).
   Collector-off runs have no power by design, so the "on/off pairs" are a runtime-overhead experiment and
   do not provide a power baseline.

---

## 2. Scaling

All measured ladders are weak scaling (fixed per-rank batch, global batch grows with P).

### 2.1 Ladders and where the raw values are

| Ladder | Platform / workload | Rungs | Repeats | Raw per-step data | Certified summary |
|---|---|---|---|---|---|
| P10 LS6 | A100 PCIe 40 GB, DDP, W-small, per-rank batch 8, seq 1024, 5 warmup + 30 measured steps | 1/2/4/8 nodes = 3/6/12/24 GPUs | 5 independent ladder blocks (one allocation per rung) | capsule `observation.step_time_ms`, `rank_metrics\rank-NNNNN.json` (all ranks, 30 measured + 5 warmup steps) | `BG\lonestar6\releases\p10_ls6_final_2026-09-15\derived\p10_scaling_analysis.json`; inputs `p10_analysis_inputs.json` `scaling_blocks` (median step time in s per block per node count) |
| Stampede3 H100 P2 contract | H100 96 GB, DDP W-small, per-rank batch 8 | 1/2/4 GPUs (1 node) | 10 | `LEGACY-H100\ladder6r8\h100p_ws_ddp_1node_scale_{1,2,4}\rNN\summary_metrics.json` | `BG\certificates\p2_valid_h100_weak_scaling.json`, `metric.raw_samples` (tokens/s per repeat), weak efficiency 0.8905 [0.8808, 0.8998] |
| Stampede3 H100 legacy | DDP/TP/PP, W-small and W-medium | 1/2/4 GPUs (ladder1), 8 GPUs on 2 nodes (ladder2 TCP, ladder3roce, ladder5gdr host-staged RDMA, ladder6r8) | 3, 5 or 10 | `LEGACY-H100\ladderN\<cfg>\rNN\summary_metrics.json` (`step_time_ms`, `throughput_tokens_per_s`) | `LEGACY-H100\h100s3.json` aggregate |
| Rented H100 SXM | DeepSpeed DDP/TP/PP, W-small (`transformer_trainstep_v2`, per-GPU 8 x 1024 tokens), 3 warmup + 10 measured | 1/2/4/8 (1 node), 4/8/16 (2 nodes) | 3 | `RENTED\runs\<cfg>\repeats\repeat_0N\step_metrics.csv` | `BG\certificates\p6_rented_h100_ddp_weak_scaling.json` (0.5687 [0.5533, 0.5845]), `p6_rented_h100_tp_weak_scaling.json` (0.6272 [0.5945, 0.6616]) |
| Stampede3 PVC native XCCL | Intel Max 1550, DDP W-small | 1/2/4/8 ranks | 3 | `LEGACY-PVC\ladder_native\...` and `ladder1_gloo\...` | `BG\certificates\p6_pvc_native_ddp_weak_scaling.json` (0.7690 [0.7627, 0.7753]) |
| P9 scaling | none measured | world sizes up to 4096 | n/a | synthetic capsule metadata only (`BG\evaluation\p9_scaling_results.json`, README) | `BG\certificates\p9_h9_1_scaling_analysis.json` is an audit-only support-state certificate |

### 2.2 Per-rung values

**LS6 A100 (median step time in ms per block, then tokens/s; tokens per step = 24576 x nodes):**

| Nodes (GPUs) | Block 1 | Block 2 | Block 3 | Block 4 | Block 5 | Weak efficiency (geo. mean, 95 % CI) |
|---|---|---|---|---|---|---|
| 1 (3) | 179.4 ms / 137,007 | 179.2 / 137,149 | 182.2 / 134,891 | 181.7 / 135,290 | 178.7 / 137,556 | 1.0 |
| 2 (6) | 200.5 / 245,130 | 198.1 / 248,064 | 198.6 / 247,447 | 202.0 / 243,343 | 200.2 / 245,511 | 0.9015 [0.8947, 0.9096] |
| 4 (12) | 209.0 / 470,279 | 207.5 / 473,862 | 208.0 / 472,587 | 208.8 / 470,915 | 206.6 / 475,887 | 0.8666 [0.8617, 0.8715] |
| 8 (24) | 215.4 / 912,550 | 214.8 / 915,141 | 217.6 / 903,390 | 263.1 / 747,199 | 258.1 / 761,670 | 0.7740 [0.7173, 0.8350] |

**Stampede3 H100 P2 certificate raw samples (tokens/s, field `metric.raw_samples`, source field
`observation.throughput_tokens_per_s`, 10 values per rung, all from `ladder6r8`):** P=1 676,277-689,285;
P=2 1,230,372-1,253,066; P=4 2,347,236-2,485,189. Legacy means per configuration (from my CSV):
ladder6r8 W-small DDP 683,497 / 1,237,105 / 2,439,673 / 4,545,984 tokens/s at 1/2/4/8 GPUs; ladder1 W-medium
DDP 74,286 / 125,799 / 253,814 at 1/2/4; ladder1 W-small TP 685,736 / 490,239 / 846,435 at 1/2/4.

**Rented H100 (certificate raw samples, tokens/s, 3 repeats):** DDP P=1 299,354 / 294,781 / 288,539;
P=2 569,665 / 588,848 / 506,910; P=4 1,033,525 / 935,624 / 1,000,158; P=8 1,313,419 / 1,328,115 / 1,374,231.
TP P=1 215,707 / 200,954 / 208,371 up to P=8 1,000,289 / 1,094,073 / 1,042,040.

**PVC (certificate raw samples, tokens/s):** P=1 237,628 / 239,528 / 236,451; P=2 400,900 / 400,306 / 403,762;
P=4 760,352 / 765,925 / 761,057; P=8 1,464,217 / 1,454,486 / 1,471,387.

**Cross-deployment:** Stampede3 / rented H100 W-small DDP throughput ratio 2.539 (6 samples),
`BG\certificates\p6_cross_deployment_wsmall_ddp_throughput_ratio.json`.

Throughput unit everywhere is global tokens per second (`throughput_tokens_per_s`), computed as global
tokens per step / step time. Batch is reported per rank (`per_rank_batch_size`, `micro_batch_size`) and
global (`global_batch_size`).

### 2.3 Strong scaling

None measured. The only strong-scaling items are (a) the prior published study's DDP table (speedup 3.60 at 4
GPUs printed with 95 % efficiency, arithmetic 0.90), which BenchGuard retains as an arithmetic-inconsistency
case and not as a measurement, and (b) synthetic strong-efficiency packages in the mutation suite
(`BG\mutation\`, `strong_efficiency` family) and the hardware scenario `hw_weak_ladder_as_strong` in
`BG\evaluation\p6_claim_matrix.json`, which deliberately mislabels a weak ladder. A strong-scaling S_P for
PPSE would need new runs.

---

## 3. Portability and support states

Partial. Confirmed:

- Field: capsule `outcome.status` (with `outcome.failure_stage`, `outcome.error_signature`). Values seen:
  `native_success`, `fallback_success`, `success_with_required_changes`, `unsupported_configuration`,
  `failed_first_collective`, `failed_during_measurement`, `completed`.
- Certificate-backed sample counts: rented H100 DDP
  native 21, TP native 21, PP native 18; Stampede3 H100 DDP native 40, TP native 18, PP unsupported 3;
  Stampede3 PVC DDP native 27, DDP fallback (socket) 9, TP native XCCL unsupported 9, PP native XCCL
  unsupported 9; PVC DRMFD gate failed during measurement 2; PVC native XCCL tar-only unsupported 18.
  Certificates: `BG\certificates\p6_coverage_*.json`.
- P6 H100 two-node support matrix (job 3389104, 20 runs, `BG\certificates\p6_h100_support_*.json`): default
  multirail 4 first-collective failures + 1 measurement failure; isolated NDR + GDR 2 + 3; TCP 5 fallback
  successes; isolated NDR host-staged 5 `success_with_required_changes`.
- LS6 A100 DDP: all 99 accepted runs `native_success`; preflight attempts 05/06 `failed_first_collective`
  (`LS6-PT\p10_ls6_preflight_a01\attempt-0N\`).
- FSDP2 / Megatron (dense, MoE) / JAX: P8 adapter results under `BG\evaluation\p8_archive`, `p8_retrieval`,
  certificate `BG\certificates\p8_h8_1_adapter_conformance.json`; P9 adapters per allocation under
  `P9-RET\aNN\remote\payload\results\adapters\p9_aNN_{fsdp2,jax_slab,megatron_dense,megatron_moe_balanced}`
  (8 allocations x 4 adapters), taxonomy certificate `p9_h9_7_taxonomy_conformance.json`. Not yet counted.
- PVC: no TP/PP native path; power absent on every PVC run.

---

## 4. Complexity proxies

Partial. Confirmed locations:

- Per-run environment: LS6 `p10_run_result.json` field `runtime_environment` (e.g. `NCCL_IB_DISABLE`,
  `NCCL_DEBUG`, `TORCH_NCCL_ASYNC_ERROR_HANDLING`); capsule fields `software.nondefault_environment`,
  `transport.deciding_environment`, `transport.observed_transport`; legacy `run_manifest.json` `env`.
  Legacy H100 manifests omit the decisive `NCCL_*` settings, so transport comes from logs.
- Interventions documented: the H100 cure `NCCL_IB_HCA=mlx5_0` + `NCCL_NET_GDR_LEVEL=LOC`, the
  RDMA gate cascade `LEGACY-H100\ladder2\gate2n_{default,ifname,tcp}`, `ladder3roce\gate_roce_auto`,
  `ladder4mlx\gate_{hfi_probe,mlx_auto,mlx_gid3}`, `ladder5gdr\gate_{gdroff,hfi_probe}` (NCCL logs
  `nnopp-h100-l3roce.3376733.out`, `l4mlx.3377707.out`, `l5gdr.3377754.out`); PVC needs
  `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, `CCL_ZE_IPC_EXCHANGE=sockets`, unsetting `FI_PROVIDER`/`CCL_ROOT`/`I_MPI_*`.
- Correction addenda counting operational fixes: `BG\evaluation\p8_*correction*.json`,
  `p9_*correction*.json`, and 40+ `BG\lonestar6\protocol\CONTROL_AMENDMENT_*.md` files.
- Launchers and locks: `BG\slurm\p8_{fsdp2,megatron,jax}.sbatch` (4,675 / 5,822 / 5,739 bytes),
  `p8_harness.py` (88,971 bytes), `p8_jax_requirements.lock`, `p8_megatron_requirements.lock`,
  `BG\evaluation\p8_environment_plan.json`, `p9_scaling_env_lock.json`. Line counts not taken.

---

## 5. Other inputs for NNoPP dimensions

- Memory: peak bytes per run (`observation.memory_bytes` rank 0, about 2.38 GB on LS6; legacy
  `max_memory_bytes` 2.54 GB W-small, 13.7 GB W-medium; rented `memory_aggregate.peak_gpu_memory_bytes`
  1.82 GB) and per-sample `memory_used_mib` in rented `device_metrics.csv`.
- GPU utilization: only rented `device_metrics.csv` (`utilization_pct`, about 2 Hz).
- TFLOPs/MFU: not recorded. Derivable from parameter count (27,312,128 for W-small) and tokens/s. Rough 6N
  estimate: LS6 1 node 22.3 TFLOP/s (about 2.4 % of 3 x 312 TF bf16), 8 nodes 139 TFLOP/s (1.9 %); Stampede3
  H100 1 GPU 112 TFLOP/s (about 11 % of 989 TF), 8 GPUs 745 TFLOP/s (9.4 %). Attention FLOPs not included.
- Cost: Stampede3 P6 total 11.361 SUs over nine jobs; LS6 `p10_analysis_inputs.json` `budget`: 48 allocations,
  122.50 SUs committed of 165 (A100 rate 3 SU per node-hour, 15-minute minimum). P8/P9 SU totals not checked.

---

## 6. Files written

- `inventory\benchguard_raw_data_inventory.md` (this report)
- `inventory\scripts\benchguard_power_feasibility.py` (read-only extractor; rerun with `python benchguard_power_feasibility.py [--root <BenchGuard>] [--out <dir>]`)
- `inventory\scripts\benchguard_power_runs.csv`, `benchguard_ppse_feasibility.csv`,
  `benchguard_power_single_scale_groups.csv`, `benchguard_power_feasibility.json`
