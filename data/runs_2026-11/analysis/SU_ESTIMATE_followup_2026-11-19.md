# Follow-up jobs: SU estimate (2026-11-19)

Nothing here has been submitted. The estimate uses today's measured run times (launch to exit, from
`RUN_RECORD_2026-11-19.md`) and the charge rates that reproduce today's bill: gpu-a100-dev 3 SU per node-hour,
development 1 SU per node-hour (3.54 + 0.38 node-hours charged 11.0 SU, balance 3,027 to 3,016). TACC charges
elapsed time, not the requested wall time. The low figure uses each configuration's mean run time; the high figure
uses its longest run today. The "ceiling" is the charge if a job ran to its wall limit.

Balance 3,016 SU; the allocation expires 2026-11-30, so any of these must run before then.

## Job 1: cause of the FSDP2 spread, on a node other than c301-002 (one 2 h gpu-a100-dev slot)

| Part | Runs | Seconds per run (mean / longest today) | Seconds |
|---|---|---|---|
| FSDP2, 1 GPU: loss readback on/off x power logger on/off x 155 or 33 steps, 3 repeats | 24 | 101 / 143 (155 steps), about 67 / 110 (33 steps) | 2,010 to 3,040 |
| DDP, 1 GPU, control: today's settings and with readback and logger off, 3 repeats each | 6 | 83 / 97 | 500 to 580 |
| FSDP2, 3 GPUs, direct copies: today's settings and with readback and logger off, 3 repeats each | 6 | 147 / 185 | 880 to 1,110 |
| Order flip: Megatron Core 3 GPUs then 1 GPU, 3 rounds | 6 | 150 + 138 / 184 + 175 per round | 860 to 1,080 |
| Pre-flight (power log check, node check) | | | 60 |
| Total | 42 | | 4,310 to 5,870 s = 1.2 to 1.6 h |

Charge: 3.6 to 4.9 SU. Ceiling 6 SU.

## Job 2: W-xl step split into compute and communication (one 1 h gpu-a100-dev slot)

| Part | Runs | Seconds |
|---|---|---|
| W-xl FSDP2, 3 GPUs, direct copies, 55 steps with compute and collective times recorded separately (about 30% slower than an untimed run), 3 repeats | 3 | 790 to 880 |
| W-xl forward and backward on 1 GPU with no exchange, to measure the compute time directly, 3 repeats | 3 | about 270 |
| All-gather and reduce-scatter bandwidth, 3 GPUs, 1 MB to 1 GB, direct copies and default | 4 sweeps | 480 to 720 |
| Pre-flight | | 60 |
| Total | | 1,600 to 1,930 s = 0.45 to 0.55 h, about 0.7 h with margin |

Charge: 1.3 to 2.1 SU. Ceiling 3 SU.

## Job 3 (only if longer W-xl runs are wanted): W-xl, direct copies, 155 steps

One run takes about 450 to 500 s (today's 55-step run plus 100 steps at 2.3 to 2.75 s). Five repeats, as in
phase 5: 2,270 to 2,500 s = 0.63 to 0.69 h, so 1.9 to 2.1 SU; three repeats: 1.2 to 1.3 SU. It fits in Job 2's slot
if the slot is booked for 2 h (both together 1.1 to 1.3 h, 3.3 to 4.2 SU, ceiling 6 SU).

The same at default settings is not recommended: 155 steps at 26 s take about 68 min per run, so three repeats
need two 2 h slots and about 10.5 SU.

## Totals

| Choice | Expected SU | Ceiling SU |
|---|---|---|
| Jobs 1 and 2 (recommended) | 4.9 to 7.0 | 9 |
| Jobs 1, 2 and 3 (5 repeats) | 6.8 to 9.1 | 12 |

The gpu-a100-dev queue allows one running job per user, so the jobs run one after another: about 2 to 3 hours of
run time plus queue wait. The CPU comparison needs no further runs.

## What was submitted and what it cost

All three ran on 2026-11-19. Job 1 ran as 3595974 on c301-004, October's node (run length was dropped as a factor
after the October 200-step run was found to be fast; the 2 x 2 design ran 4 repeats): 1 h 13 min, 3.67 SU. Jobs 2
and 3 ran together as 3596099 on c301-002 (2 h limit), after 3595975, the first submission of job 2, was cancelled
while it waited: 1 h 07 min, 3.35 SU. Total 7.0 SU, inside the estimate of 6.8 to 9.1. Results:
`REPORT_2026-11-19.md` section 6.
