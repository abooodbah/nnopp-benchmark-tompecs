# TOMPECS runs: analysis

All intervals are Student-t 95%: mean [low, high] (n runs).

## Run outcomes

Status counts: {'C': 34, 'N': 51, 'U': 1}
Not completed: {'p5c_xl_ddp_3g_SYS_r01': ('U', 'cuda_out_of_memory')}

Loss profile per configuration (first step, highest with its step number counted from 1, last; runs of one configuration share the seed):

| Configuration | steps | first | peak (step) | last | last < first | last < peak | runs, same curve |
|---|---|---|---|---|---|---|---|
| p1_large_ddp_3g_SYS | 18 | 9.176 | 9.288 (3) | 9.198 | False | True | 1, True |
| p1_large_ddp_3g_default | 18 | 9.176 | 9.288 (3) | 9.198 | False | True | 1, True |
| p1_large_fsdp2_3g_SYS | 18 | 9.176 | 9.307 (5) | 9.213 | False | True | 1, True |
| p1_large_fsdp2_3g_default | 18 | 9.176 | 9.307 (5) | 9.213 | False | True | 1, True |
| p1_large_megatron_3g_SYS | 18 | 9.311 | 9.455 (3) | 9.281 | True | True | 1, True |
| p1_large_megatron_3g_default | 18 | 9.311 | 9.455 (3) | 9.281 | True | True | 1, True |
| p1_large_tp_3g_SYS | 18 | 9.167 | 9.513 (6) | 9.355 | False | True | 1, True |
| p1_large_tp_3g_default | 18 | 9.167 | 9.512 (6) | 9.357 | False | True | 1, True |
| p2_large_ddp_1g_default | 155 | 9.176 | 9.415 (5) | 9.076 | True | True | 6, False |
| p2_large_fsdp2_1g_default | 155 | 9.176 | 9.417 (5) | 9.082 | True | True | 6, False |
| p2_large_megatron_1g_default | 155 | 9.311 | 9.617 (6) | 9.120 | True | True | 6, True |
| p2_large_tp_1g_default | 155 | 9.185 | 9.814 (24) | 9.188 | False | True | 6, False |
| p3_large_ddp_3g_SYS | 155 | 9.176 | 9.288 (3) | 9.055 | True | True | 6, False |
| p3_large_fsdp2_3g_SYS | 155 | 9.176 | 9.308 (5) | 9.055 | True | True | 6, False |
| p3_large_megatron_3g_SYS | 155 | 9.311 | 9.455 (3) | 9.090 | True | True | 6, True |
| p3_large_tp_3g_SYS | 155 | 9.167 | 9.514 (6) | 9.088 | True | True | 6, False |
| p4_large_ddp_3g_default | 33 | 9.176 | 9.288 (3) | 9.115 | True | True | 5, False |
| p4_large_fsdp2_3g_default | 33 | 9.176 | 9.307 (5) | 9.122 | True | True | 5, False |
| p4_large_megatron_3g_default | 33 | 9.311 | 9.455 (3) | 9.202 | True | True | 5, True |
| p4_large_tp_3g_default | 33 | 9.167 | 9.513 (6) | 9.287 | False | True | 5, False |
| p5a_xl_fsdp2_3g_SYS | 55 | 9.147 | 9.931 (5) | 9.336 | False | True | 5, False |
| p5b_xl_fsdp2_3g_default | 18 | 9.147 | 9.934 (5) | 9.615 | False | True | 3, False |
| pf_xl_fsdp2_3g_sys_dry | 3 | 9.147 | 9.529 (3) | 9.529 | False | False | 1, True |

## 1. W-large, 3 GPUs (paired rounds)

| Method | tok/s 1 GPU | tok/s 3 GPUs SYS | E3 SYS | E3 default | Site gain | rho3 SYS | Energy/token 3 vs 1 (SYS) |
|---|---|---|---|---|---|---|---|
| DDP | 2.05e+04 [2.04e+04, 2.05e+04] (n=6) | 3.14e+04 [3.14e+04, 3.14e+04] (n=6) | 0.512 [0.511, 0.513] (n=6) | 0.0493 [0.047, 0.0517] (n=5) | 10.4 [9.88, 10.9] (n=5) | 1.37 [1.26, 1.48] (n=6) | 1.51 [1.48, 1.53] (n=6) |
| FSDP2 | 1.41e+04 [1.25e+04, 1.57e+04] (n=6) | 2.05e+04 [1.78e+04, 2.31e+04] (n=6) | 0.489 [0.385, 0.593] (n=6) | 0.103 [0.0918, 0.114] (n=5) | 4.81 [3.84, 5.77] (n=5) | 1.43 [1.05, 1.82] (n=6) | 1.54 [1.43, 1.65] (n=6) |
| Megatron Core | 8.34e+03 [8.32e+03, 8.35e+03] (n=6) | 1.2e+04 [1.2e+04, 1.2e+04] (n=6) | 0.481 [0.48, 0.482] (n=6) | 0.059 [0.0579, 0.06] (n=5) | 8.16 [8, 8.32] (n=5) | 1.92 [1.66, 2.17] (n=6) | 1.37 [1.37, 1.37] (n=6) |
| TP | 1.1e+04 [1.1e+04, 1.11e+04] (n=6) | 1.24e+04 [1.04e+04, 1.44e+04] (n=6) | 0.374 [0.315, 0.433] (n=6) | 0.08 [0.0744, 0.0855] (n=5) | 4.89 [3.99, 5.8] (n=5) | 1.96 [1.29, 2.63] (n=6) | 1.89 [1.78, 1.99] (n=6) |

Rank by E3 SYS: [('DDP', 0.5109144057291501, 0.5125797866749169), ('FSDP2', 0.38511512700231243, 0.5934596261186154), ('Megatron Core', 0.48018051451969185, 0.4818020395968064), ('TP', 0.31471224038613943, 0.4334358923876903)]
Adjacent intervals overlap: [('DDP', 'FSDP2', True), ('FSDP2', 'Megatron Core', True), ('Megatron Core', 'TP', False)]

Peak memory per GPU (GiB, allocated): DDP 1 GPU 14.7 [14.7, 14.7] (n=6), 3 GPUs 17.4 [17.4, 17.4] (n=6); FSDP2 1 GPU 12.9 [12.9, 12.9] (n=6), 3 GPUs 7.62 [7.62, 7.62] (n=6); Megatron Core 1 GPU 21.8 [21.8, 21.8] (n=6), 3 GPUs 21.8 [21.8, 21.8] (n=6); TP 1 GPU 10.7 [10.7, 10.7] (n=6), 3 GPUs 8.33 [8.33, 8.33] (n=6)

## 2. CPU, 112 workers, 168 tasks in 4 batches

| Library | steady s/batch | complete session s | launch to exit s | start-up s |
|---|---|---|---|---|
| joblib | 4.123 [4.085, 4.161] (n=10) | 27.1 [26.17, 28.03] (n=10) | 28.64 [27.47, 29.81] (n=10) | 6.458 [6.048, 6.868] (n=10) |
| joblib_threading | 4.729 [4.704, 4.755] (n=10) | 29.86 [28.94, 30.79] (n=10) | 31.34 [30.35, 32.33] (n=10) | 7.035 [6.637, 7.432] (n=10) |
| dask | 4.592 [4.524, 4.66] (n=10) | 32.58 [31.08, 34.08] (n=10) | 33.9 [32.45, 35.35] (n=10) | 9.644 [8.57, 10.72] (n=10) |
| ray | 4.269 [4.221, 4.316] (n=10) | 41.09 [36.2, 45.98] (n=10) | 42.45 [37.49, 47.41] (n=10) | 18.09 [13.78, 22.41] (n=10) |

Reversal check: {"steady_ray_minus_loky_s": 0.14549867388171478, "steady_intervals_separate": true, "session_ray_minus_loky_s": 13.985639206971975, "session_intervals_separate": true, "ray_steady_rank": 2, "ray_session_rank": 4, "steady_rank_intervals": [["joblib", 4.0852244028842915, 4.160960833788268], ["ray", 4.22142129169712, 4.315761292738869], ["dask", 4.524244801773923, 4.659936862520329], ["joblib_threading", 4.7035485045025744, 4.755437507048498]], "session_rank_intervals": [["joblib", 26.171861335357274, 28.030895441769065], ["joblib_threading", 28.93742772814968, 30.79062742833829], ["dask", 31.08224102735081, 34.079667549193566], ["ray", 36.19693230680994, 45.97710288426035]]}

## 3. Window sensitivity (3 GPUs SYS)

| Method | E3 steps 6-35 | E3 steps 6-155 | rho3 6-35 | rho3 6-155 |
|---|---|---|---|---|
| DDP | 0.509 [0.509, 0.51] (n=6) | 0.512 [0.511, 0.513] (n=6) | 1.64 [1.44, 1.85] (n=6) | 1.37 [1.26, 1.48] (n=6) |
| FSDP2 | 0.494 [0.318, 0.669] (n=6) | 0.489 [0.385, 0.593] (n=6) | 1.89 [1.19, 2.58] (n=6) | 1.43 [1.05, 1.82] (n=6) |
| Megatron Core | 0.481 [0.48, 0.481] (n=6) | 0.481 [0.48, 0.482] (n=6) | 2.57 [2.11, 3.04] (n=6) | 1.92 [1.66, 2.17] (n=6) |
| TP | 0.41 [0.349, 0.471] (n=6) | 0.374 [0.315, 0.433] (n=6) | 2.19 [1.38, 3.01] (n=6) | 1.96 [1.29, 2.63] (n=6) |

## 4. GPU testing cost

C = 843 node-seconds over 8 calibration runs; recommendation: ddp_SYS. Jobs of 1,000 and 10,000 steps of 12,288 tokens; R, R* in node-seconds.

Calibration runs: ddp_SYS 73 s, 31410 tok/s; ddp_default 121 s, 3112 tok/s; fsdp2_SYS 105 s, 20521 tok/s; fsdp2_default 116 s, 3867 tok/s; megatron_SYS 168 s, 12038 tok/s; megatron_default 142 s, 1462 tok/s; tp_SYS 50 s, 15163 tok/s; tp_default 67 s, 2391 tok/s

- 1,000 steps: R = 448 node-s, R* = 448, tau = 1.88 reuses, U(10) = 0.84, U(100) = 0.98; H* against each untested default: ddp 0.23, fsdp2 0.34, megatron 0.11, tp 0.20; candidates ddp_SYS 448, fsdp2_SYS 652, tp_SYS 1053, megatron_SYS 1091, fsdp2_default 2952, ddp_default 4123, tp_default 4716, megatron_default 8405
- 10,000 steps: R = 3969 node-s, R* = 3969, tau = 0.21 reuses, U(10) = 0.98, U(100) = 1.00; H* against each untested default: ddp 0.02, fsdp2 0.03, megatron 0.01, tp 0.02; candidates ddp_SYS 3969, fsdp2_SYS 6057, tp_SYS 9974, megatron_SYS 10284, fsdp2_default 29055, ddp_default 40630, tp_default 46431, megatron_default 83364

## 5. W-xl FSDP2, 3 GPUs

- SYS: statuses ['C', 'C', 'C', 'C', 'C']; tok/s 1.22e+03 [1.11e+03, 1.34e+03] (n=5); step s 2.52 [2.29, 2.75] (n=5); share of peak 0.0212 [0.0193, 0.0232] (n=5); peak alloc GiB 13.6 [13.6, 13.6] (n=5); J/token 0.229 [0.212, 0.246] (n=5)
  - measured E (0.197 s / step time) 0.0785 [0.0712, 0.0857] (n=5); predicted no overlap [0.146, 0.177], full overlap [0.17, 0.215]; error vs no-overlap range -0.06704618084671196
- default: statuses ['N', 'N', 'N']; tok/s 119 [59.2, 180] (n=3); step s 26.4 [14.5, 38.3] (n=3); share of peak 0.00207 [0.00103, 0.00312] (n=3); peak alloc GiB 13.6 [13.6, 13.6] (n=3); J/token 1.85 [1.05, 2.65] (n=3)
  - measured E (0.197 s / step time) 0.00766 [0.0038, 0.0115] (n=3); predicted no overlap [0.013, 0.027], full overlap [0.013, 0.027]; error vs no-overlap range -0.005162571083782792
- default / SYS step time: 10.457551657147611 (predicted [5.452344208604725, 13.80266241272714])
- DDP SYS: {'status': 'U', 'failure': 'cuda_out_of_memory', 'peak_alloc_gib': '38.16958713531494'}
- dry run: {'status': 'C', 'peak_alloc_gib': '13.581098556518555'}
