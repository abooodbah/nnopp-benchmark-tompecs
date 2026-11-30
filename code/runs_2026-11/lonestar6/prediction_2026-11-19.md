# Prediction for W-xl FSDP2 on three GPUs (recorded before the GPU job)

Written 2026-11-19 before any of the GPU jobs was submitted. The SHA-256 of this file and of `prediction_inputs_2026-11-19.json` is recorded in
`prediction_2026-11-19.sha256`, and both files were copied to Lonestar6
(`/scratch/08447/<user>/nnopp-tompecs/prediction/`) before submission. The folder is not a git repository, so the
copy on the cluster, with its modification time, is the commit record.

Computed by `predict_wxl.py` (output: `prediction_inputs_2026-11-19.json`). The model is the one in Section V-G of
the paper, applied to FSDP2's exchange pattern. It is not changed after the run.

## Inputs

| Input | Value | Source |
|---|---|---|
| W-xl parameters | 2,559,603,712 | TinyTransformerLM, H=2560, L=32, 40 heads, vocab 8192 (formula checked against the paper's W-large count, 705,133,568) |
| Model operations per token, W-large / W-xl | 4.61e9 / 16.23e9 (ratio 3.52) | F = 6 N_matmul + 12 L T d, as in `analysis/round7.json` item 8 |
| Tokens per GPU per step, W-xl | 1,024 (1 sequence of 1,024) | the micro-batch at which W-xl FSDP2 fits (job 3533326) |
| One-GPU compute rate | 84.4 TFLOP/s (W-large FSDP2, 1 GPU, mean of 18,632, 18,050 and 18,280 tokens/s) | `runs_2026-10/results/lonestar6/ext_large30_fsdp2_ls6_1` |
| Compute time per step, W-xl | **0.197 s** (0.176 s at the DDP one-GPU rate) | 1,024 x 16.23e9 / 84.4e12 |
| Bytes sent per GPU per step | **13.65 GB** | FSDP2 with resharding after forward: all-gather of bf16 parameters in the forward pass (2 bytes x N), again in the backward pass (2 x N), reduce-scatter of fp32 gradients (4 x N); each sends (P-1)/P of the tensor from every GPU, so 8 x N x 2/3 |
| Bus bandwidth, default | 0.9 to 1.9 GB/s | all-reduce probe, job 3533459 (paper Section V-G) |
| Bus bandwidth, direct copies (NCCL_P2P_LEVEL=SYS) | 11.8 to 14.9 GB/s | same probe |

Assumptions: the all-gather and reduce-scatter run at the bus bandwidth the all-reduce probe measured; W-xl at one
sequence per GPU reaches the same model FLOP rate as W-large at four; efficiency E = t_compute / t_step, where
t_compute is the one-GPU compute time above (W-xl does not fit one 40 GB GPU, so there is no measured one-GPU run).

## Predictions

| | Exchange time per step | E, no overlap | E, full overlap | Step time | Tokens/s, 3 GPUs (no overlap) |
|---|---|---|---|---|---|
| Default settings | 7.2 to 15.2 s | **0.013 to 0.027** | 0.013 to 0.027 | 7.4 to 15.4 s | 200 to 416 |
| Direct copies (SYS) | 0.92 to 1.16 s | **0.15 to 0.18** | 0.17 to 0.22 | 1.11 to 1.35 s (no overlap); 0.92 to 1.16 s (full) | 2,269 to 2,760 |

Ratio of default to SYS step time: 5.5 to 13.8.

## How the measurement is compared

Measured E = 0.197 s / measured mean step time over the timed steps, so the prediction and the measurement share the
same t_compute and differ only in the step time. The step time, tokens/s and the default-to-SYS ratio are also
compared directly, since they need no compute estimate. Error = measured minus predicted, reported against the
nearest end of each predicted range (zero if inside).

## Disclosure

Two earlier W-xl FSDP2 runs at default settings (job 3533326, 2 warm-up and 5 timed steps) exist and the paper
reports their memory (13.6 GiB per GPU). Their throughput was not used as an input here.
