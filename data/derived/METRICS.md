# NNoPP extended benchmark: metrics dataset

Generated 2026-10-17T03:18:21+00:00 by `scripts/build_report.py` from the fragments of five scripts. 2,817 archive files were read (paths and sha256 in metrics.json). Archives were read-only. Novelty is expert-only and has no data here; usefulness numbers are the CPU calibration economics in Section 4.

## 1. GPU performance: DDP W-small (TinyTransformerLM)

Throughput unit: global tokens per second (`throughput_tokens_per_s`; global batch x 1024 tokens / step time). Two per-run estimators: **uniform** = global tokens per step / median measured step time (same on every platform); **registered** = each study's own estimator (mean of per-step tokens/s for the legacy Stampede3 H100, PVC and rented harnesses; median-based for Lonestar6). Intervals are 10,000-replicate percentile bootstraps over runs (seed 20261015) computed here, not the paper's.

### 1.1 Workload identity per platform

| Lane | Model | Per-rank batch | Seq len | Warmup+measured | PyTorch | Rank unit | Flags |
|---|---|---|---|---|---|---|---|
| Stampede3 H100 | TinyTransformerLM 6L/512h/8hd/vocab 8192 | 8 | 1024 | 3+10 | 2.11.0+cu128 | card (capsule topology.rank_semantics) | P=1 is single device (no DDP wrapper); 8-rank run spans 2 nodes; legacy manifest omits NCCL_* env so the 2-node transport is not recorded (aggregate_l6r8.py pairs this lane with the host-staged ladder5gdr lane) |
| Rented H100 SXM (1 node) | tiny_transformer_mature_stack_v1 ?L/?h/?hd/vocab ? | 8 | 1024 | ?+10 | 2.10.0+cu128 | card | MISMATCH vs Stampede3/PVC/LS6: DeepSpeed bf16 engine (bf16 weights, not autocast), gradient_clipping=1.0, ZeRO stage 0, allow_tf32, CUDA-event timer, profiler on, PyTorch 2.10.0, model label tiny_transformer_mature_stack_v1 (same 6/512/8/8192/mlp4 dimensions on the launcher command line), workload_hash differs from the Stampede3/PVC hash |
| Stampede3 PVC (native XCCL) | TinyTransformerLM 6L/512h/8hd/vocab 8192 | 8 | 1024 | 3+10 | 2.13.0+xpu | tile: ZE_FLAT_DEVICE_HIERARCHY=FLAT enumerates 8 devices per node; capsule rank_semantics=tile | rank = tile, not card; 8 ranks = 8 tiles on one node; tile-to-card mapping not recorded in these runs, so per-card values are not established; P=1 single device |
| Lonestar6 A100 | TinyTransformerLM 6L/512h/8hd/vocab 8192, 27,312,128 params | 8 | 1024 | 5+30 | 2.9.1+cu128 | card | baseline is 1 node = 3 ranks under DDP (not 1 GPU); 5 warmup + 30 measured steps vs 3 + 10 elsewhere; PyTorch 2.9.1; ladders scale by nodes (3/6/12/24 GPUs) so no rung matches 1, 4 or 8 ranks |

The Stampede3 H100 and PVC harnesses are the same file apart from the device API; Lonestar6 uses a separate implementation of the same block structure; the rented H100 wave uses a DeepSpeed engine. The rented lane is therefore a **workload-implementation mismatch** (bf16 engine weights instead of autocast, gradient clipping 1.0, CUDA-event timer, torch profiler active during measured steps), even though the model dimensions on its launch command line are the same.

### 1.2 Throughput per scale (uniform estimator)

| Lane | Ranks | Nodes | Total tokens/s | Tokens/s per rank | Runs |
|---|---|---|---|---|---|
| Stampede3 H100 | 1 | 1 | 683,497 | 683,497 | 10 |
| Stampede3 H100 | 2 | 1 | 1,237,105 | 618,552 | 10 |
| Stampede3 H100 | 4 | 1 | 2,439,673 | 609,918 | 10 |
| Stampede3 H100 | 8 | 2 | 4,545,984 | 568,248 | 10 |
| Stampede3 H100 (8-rank host-staged lane) | 8 | 2 | 4,562,572 | 570,321 | 3 |
| Rented H100 SXM (1 node) | 1 | 1 | 300,963 | 300,963 | 3 |
| Rented H100 SXM (1 node) | 2 | 1 | 569,658 | 284,829 | 3 |
| Rented H100 SXM (1 node) | 4 | 1 | 998,007 | 249,502 | 3 |
| Rented H100 SXM (1 node) | 8 | 1 | 1,317,716 | 164,715 | 3 |
| Rented H100 SXM (2 nodes) | 4 | 2 | 1,114,817 | 278,704 | 3 |
| Rented H100 SXM (2 nodes) | 8 | 2 | 1,774,468 | 221,809 | 3 |
| Rented H100 SXM (2 nodes) | 16 | 2 | 2,563,661 | 160,229 | 3 |
| Stampede3 PVC (native XCCL) | 1 | 1 | 237,733 | 237,733 | 3 |
| Stampede3 PVC (native XCCL) | 2 | 1 | 400,356 | 200,178 | 3 |
| Stampede3 PVC (native XCCL) | 4 | 1 | 764,268 | 191,067 | 3 |
| Stampede3 PVC (native XCCL) | 8 | 1 | 1,467,219 | 183,402 | 3 |
| Stampede3 PVC (socket fallback) | 2 | 1 | 120,109 | 60,055 | 3 |
| Stampede3 PVC (socket fallback) | 4 | 1 | 167,553 | 41,888 | 3 |
| Stampede3 PVC (socket fallback) | 8 | 1 | 247,248 | 30,906 | 3 |
| Lonestar6 A100 | 3 | 1 | 136,378 | 45,459 | 5 |
| Lonestar6 A100 | 6 | 2 | 245,899 | 40,983 | 5 |
| Lonestar6 A100 | 12 | 4 | 472,706 | 39,392 | 5 |
| Lonestar6 A100 | 24 | 8 | 847,990 | 35,333 | 5 |
| Rented H100 SXM TP (1 node) | 1 | 1 | 210,655 | 210,655 | 3 |
| Rented H100 SXM TP (1 node) | 2 | 1 | 375,868 | 187,934 | 3 |
| Rented H100 SXM TP (1 node) | 4 | 1 | 694,596 | 173,649 | 3 |
| Rented H100 SXM TP (1 node) | 8 | 1 | 1,017,567 | 127,196 | 3 |
| Rented H100 SXM TP (2 nodes) | 4 | 2 | 755,260 | 188,815 | 3 |
| Rented H100 SXM TP (2 nodes) | 8 | 2 | 1,479,162 | 184,895 | 3 |
| Rented H100 SXM TP (2 nodes) | 16 | 2 | 1,994,413 | 124,651 | 3 |
| Rented H100 SXM PP (1 node) | 2 | 1 | 697,317 | 348,658 | 3 |
| Rented H100 SXM PP (1 node) | 4 | 1 | 718,892 | 179,723 | 3 |
| Rented H100 SXM PP (1 node) | 8 | 1 | 703,956 | 87,995 | 3 |
| Rented H100 SXM PP (2 nodes) | 4 | 2 | 727,024 | 181,756 | 3 |
| Rented H100 SXM PP (2 nodes) | 8 | 2 | 670,230 | 83,779 | 3 |
| Rented H100 SXM PP (2 nodes) | 16 | 2 | 1,293,384 | 80,836 | 3 |
| Stampede3 H100 TP | 1 | 1 | 685,736 | 685,736 | 5 |
| Stampede3 H100 TP | 2 | 1 | 490,239 | 245,120 | 5 |
| Stampede3 H100 TP | 4 | 1 | 846,435 | 211,609 | 5 |
| Stampede3 H100 TP (2 nodes, host-staged) | 8 | 2 | 600,895 | 75,112 | 3 |
| Stampede3 H100 PP (microbatched) | 2 | 1 | 201,623 | 100,812 | 3 |
| Stampede3 H100 PP (microbatched) | 4 | 1 | 277,081 | 69,270 | 3 |

### 1.3 Matched comparison

**Per-rank throughput at the smallest unit** (uniform estimator):

| Platform | Ranks | Tokens/s per rank | Runs | Unit |
|---|---|---|---|---|
| Stampede3 H100 | 1 | 683,497 | 10 | 1 card, single device (no DDP wrapper) |
| Rented H100 SXM (1 node) | 1 | 300,963 | 3 | 1 card, DeepSpeed engine at world size 1 |
| Stampede3 PVC (native XCCL) | 1 | 237,733 | 3 | 1 tile = half a Max 1550 card, single device (no DDP wrapper) |
| Lonestar6 A100 | 3 | 45,459 | 5 | smallest unit is 1 node = 3 A100 under DDP; value = node throughput / 3 |

Stampede3 H100 / rented H100 at 1 card: 2.27x; Stampede3 H100 / Lonestar6 per A100 (3-GPU node / 3): 15.0x; Stampede3 H100 card / PVC tile: 2.88x. The Lonestar6 gap is larger than an A100-PCIe versus H100 hardware difference would suggest for this model; the archive does not explain it, and the LS6 smallest unit is a 3-rank DDP run rather than a single device, so this ratio is **not a matched per-GPU comparison**.

**Per-rank throughput at the largest rank count common to Stampede3 H100, rented H100 and PVC (8 ranks)**:

| Platform | Ranks | Tokens/s per rank | Runs | Topology |
|---|---|---|---|---|
| Stampede3 H100 | 8 | 568,248 | 10 | 2 nodes x 4 H100; NCCL transport not recorded (see flags) |
| Stampede3 H100 (8-rank host-staged lane) | 8 | 570,321 | 3 | 2 nodes x 4 H100, host-staged RDMA (SWRC) |
| Rented H100 SXM (2 nodes) | 8 | 221,809 | 3 | 2 nodes x 4 H100 SXM, RDMA GDR |
| Rented H100 SXM (1 node) | 8 | 164,715 | 3 | 1 node x 8 H100 SXM |
| Stampede3 PVC (native XCCL) | 8 | 183,402 | 3 | 1 node, 8 tiles (4 cards if 2 tiles/card), XCCL |
| Lonestar6 A100 | 6 | 40,983 | 5 | nearest LS6 rungs to 8 ranks (no 8-GPU rung exists): 6 GPUs / 2 nodes |
| Lonestar6 A100 | 12 | 39,392 | 5 | nearest LS6 rungs to 8 ranks: 12 GPUs / 4 nodes |

Lonestar6 has no 8-GPU rung (its ladder is 3/6/12/24 GPUs), so no scale is common to all four platforms. At 8 ranks only the two H100 lanes share a topology (2 nodes x 4 GPUs). PVC 8 ranks are 8 tiles on one node (4 cards only if FLAT enumeration maps two tiles per card, which these runs do not record).

**Weak-scaling efficiency at matched scale factors** (ratio of means; mean T(P) / ((P/P0) x mean T(P0))):

| Lane | Factor | Endpoints | Estimator | Efficiency | 95% CI | Runs |
|---|---|---|---|---|---|---|
| Stampede3 H100 | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.905 | [0.899, 0.911] | 10+10 |
| Stampede3 PVC (native XCCL) | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.842 | [0.834, 0.850] | 3+3 |
| Rented H100 SXM (1 node) | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.946 | [0.863, 0.998] | 3+3 |
| Stampede3 H100 | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.892 | [0.884, 0.901] | 10+10 |
| Stampede3 PVC (native XCCL) | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.804 | [0.797, 0.810] | 3+3 |
| Rented H100 SXM (1 node) | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.829 | [0.811, 0.847] | 3+3 |
| Stampede3 H100 | x8 | 1->8 ranks (1->2 nodes) | uniform | 0.831 | [0.827, 0.836] | 10+10 |
| Stampede3 PVC (native XCCL) | x8 | 1->8 ranks (1->1 nodes) | uniform | 0.771 | [0.765, 0.777] | 3+3 |
| Rented H100 SXM (1 node) | x8 | 1->8 ranks (1->1 nodes) | uniform | 0.547 | [0.521, 0.566] | 3+3 |
| Rented H100 SXM (2 nodes) | x4 | 1->4 ranks (1->2 nodes) | uniform | 0.926 | [0.891, 0.974] | 3+3 |
| Rented H100 SXM (2 nodes) | x8 | 1->8 ranks (1->2 nodes) | uniform | 0.737 | [0.580, 0.842] | 3+3 |
| Rented H100 SXM (2 nodes) | x16 | 1->16 ranks (1->2 nodes) | uniform | 0.532 | [0.505, 0.553] | 3+3 |
| Stampede3 H100 (8-rank host-staged lane) | x8 | 1->8 ranks (1->2 nodes) | uniform | 0.834 | [0.830, 0.839] | 10+3 |
| Stampede3 PVC (socket fallback) | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.253 | [0.236, 0.266] | 3+3 |
| Stampede3 PVC (socket fallback) | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.176 | [0.172, 0.183] | 3+3 |
| Stampede3 PVC (socket fallback) | x8 | 1->8 ranks (1->1 nodes) | uniform | 0.130 | [0.127, 0.135] | 3+3 |
| Lonestar6 A100 | x2 | 3->6 ranks (1->2 nodes) | uniform | 0.902 | [0.893, 0.910] | 5+5 |
| Lonestar6 A100 | x4 | 3->12 ranks (1->4 nodes) | uniform | 0.867 | [0.860, 0.874] | 5+5 |
| Lonestar6 A100 | x8 | 3->24 ranks (1->8 nodes) | uniform | 0.777 | [0.717, 0.836] | 5+5 |
| Rented H100 SXM TP (1 node) | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.892 | [0.863, 0.923] | 3+3 |
| Rented H100 SXM TP (1 node) | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.824 | [0.772, 0.896] | 3+3 |
| Rented H100 SXM TP (1 node) | x8 | 1->8 ranks (1->1 nodes) | uniform | 0.604 | [0.571, 0.639] | 3+3 |
| Rented H100 SXM TP (2 nodes) | x4 | 1->4 ranks (1->2 nodes) | uniform | 0.896 | [0.867, 0.927] | 3+3 |
| Rented H100 SXM TP (2 nodes) | x8 | 1->8 ranks (1->2 nodes) | uniform | 0.878 | [0.852, 0.904] | 3+3 |
| Rented H100 SXM TP (2 nodes) | x16 | 1->16 ranks (1->2 nodes) | uniform | 0.592 | [0.567, 0.618] | 3+3 |
| Stampede3 H100 TP | x2 | 1->2 ranks (1->1 nodes) | uniform | 0.357 | [0.355, 0.360] | 5+5 |
| Stampede3 H100 TP | x4 | 1->4 ranks (1->1 nodes) | uniform | 0.309 | [0.307, 0.310] | 5+5 |
| Stampede3 H100 TP (2 nodes, host-staged) | x8 | 1->8 ranks (1->2 nodes) | uniform | 0.110 | [0.109, 0.111] | 5+3 |
| Stampede3 H100 PP (microbatched) | x2 | 2->4 ranks (1->1 nodes) | uniform | 0.687 | [0.658, 0.713] | 3+3 |
| Rented H100 SXM PP (1 node) | x2 | 2->4 ranks (1->1 nodes) | uniform | 0.515 | [0.484, 0.561] | 3+3 |
| Rented H100 SXM PP (1 node) | x4 | 2->8 ranks (1->1 nodes) | uniform | 0.252 | [0.239, 0.274] | 3+3 |
| Rented H100 SXM PP (2 nodes) | x2 | 2->4 ranks (1->2 nodes) | uniform | 0.521 | [0.498, 0.567] | 3+3 |
| Rented H100 SXM PP (2 nodes) | x4 | 2->8 ranks (1->2 nodes) | uniform | 0.240 | [0.226, 0.261] | 3+3 |
| Rented H100 SXM PP (2 nodes) | x8 | 2->16 ranks (1->2 nodes) | uniform | 0.232 | [0.220, 0.252] | 3+3 |
| Lonestar6 A100 | x2 | 3->6 ranks (1->2 nodes) | registered_block_geomean | 0.902 | [0.895, 0.910] | 5 blocks |
| Lonestar6 A100 | x4 | 3->12 ranks (1->4 nodes) | registered_block_geomean | 0.867 | [0.862, 0.872] | 5 blocks |
| Lonestar6 A100 | x8 | 3->24 ranks (1->8 nodes) | registered_block_geomean | 0.774 | [0.717, 0.835] | 5 blocks |

Matched x4 (uniform): Stampede3 H100 1->4 = 0.892; rented H100 1->4 (one node) = 0.829; PVC 1->4 tiles = 0.804; Lonestar6 3->12 GPUs (1->4 nodes, 3-GPU DDP baseline) = 0.867. Matched x8: Stampede3 H100 1->8 (crosses to 2 nodes) = 0.831; rented 1->8 on one node = 0.547 and on two nodes = 0.737; PVC 1->8 tiles = 0.771; Lonestar6 3->24 GPUs = 0.777.

Caveats: the baseline differs by platform (single device without a DDP wrapper on Stampede3 H100 and PVC; a DeepSpeed engine at world size 1 on the rented H100; a 3-rank DDP node on Lonestar6), so a 'x4' factor does not cross the same communication boundary everywhere. The rented single-node 8-GPU efficiency is lower than its own two-node 8-GPU value, which the archive does not explain. The PVC socket-fallback lane is listed for completeness and is not comparable with native results.

### 1.4 Reproduction of the certified values

| Certificate / analysis | Certified | Recomputed here | |diff| |
|---|---|---|---|
| p2_valid_h100_weak_scaling | 0.890471 | 0.890471 | 0.000000000 |
| p6_rented_h100_ddp_weak_scaling | 0.568693 | 0.568693 | 0.000000000 |
| p6_pvc_native_ddp_weak_scaling | 0.768996 | 0.768996 | 0.000000000 |
| p10_scaling_analysis nodes=2 | 0.901537 | 0.901537 | 0.000000000 |
| p10_scaling_analysis nodes=4 | 0.866552 | 0.866552 | 0.000000000 |
| p10_scaling_analysis nodes=8 | 0.774002 | 0.774002 | 0.000000000 |
| p6_cross_deployment_wsmall_ddp_throughput_ratio | 2.539474 | 2.539474 | - |

The cross-deployment certificate (2.5395) binds the Stampede3 host-staged ladder5gdr runs against the rented two-node 8-rank runs; using the ladder6r8 8-rank runs instead gives 2.5486. The rented TP weak efficiency is withdrawn and is not used; TP and PP are categorical only.

## 2. GPU support states

Counts are unique executions (catalog duplicates collapsed by archive and execution path: archive copy, P6 verification copy, `canonical_` alias, `receipt_` companion record). 'multi-rank' excludes world-size-1 runs, which exercise no collective. The vocabulary maps native_success -> native, success_with_required_changes -> native after site configuration change, fallback_success -> fallback path, unsupported_configuration -> unsupported, failed_* -> failed; a cell with two or more atomic outcomes is reported as mixed.

| Framework | Platform | Label | All executions | Total | Multi-rank executions |
|---|---|---|---|---|---|
| DDP | Lonestar6 A100 | mixed | failed 2; native 106 | 108 | failed 2; native 106 |
| DDP | Rented H100 SXM | native | native 21 | 21 | native 18 |
| DDP | Stampede3 H100 | mixed | failed 10; fallback path 11; native 106; native after site configuration change 51 | 178 | failed 10; fallback path 11; native 86; native after site configuration change 51 |
| DDP | Stampede3 PVC | mixed | fallback path 9; native 27; native after site configuration change 10 | 46 | fallback path 9; native 18; native after site configuration change 10 |
| FSDP2 | Stampede3 H100 | native after site configuration change | native after site configuration change 8 | 8 | native after site configuration change 8 |
| JAX | Stampede3 H100 | native after site configuration change | native after site configuration change 8 | 8 | native after site configuration change 8 |
| Megatron Core | Stampede3 H100 | native after site configuration change | native after site configuration change 16 | 16 | native after site configuration change 16 |
| PP | Rented H100 SXM | mixed | failed 22; native 18 | 40 | failed 22; native 18 |
| PP | Stampede3 H100 | unsupported | unsupported 3 | 3 | unsupported 3 |
| PP | Stampede3 PVC | unsupported | unsupported 18 | 18 | unsupported 18 |
| TP | Rented H100 SXM | native | native 21 | 21 | native 18 |
| TP | Stampede3 H100 | mixed | fallback path 3; native 27; native after site configuration change 3 | 33 | fallback path 3; native 22; native after site configuration change 3 |
| TP | Stampede3 PVC | mixed | native 6; unsupported 18 | 24 | unsupported 18 |
| TP | Lonestar6 A100 | not tested (no execution in the archive) | - | 0 | - |
| PP | Lonestar6 A100 | not tested (no execution in the archive) | - | 0 | - |
| FSDP2 | Rented H100 SXM | not tested (no execution in the archive) | - | 0 | - |
| FSDP2 | Stampede3 PVC | not tested (no execution in the archive) | - | 0 | - |
| FSDP2 | Lonestar6 A100 | not tested (no execution in the archive) | - | 0 | - |
| Megatron Core | Rented H100 SXM | not tested (no execution in the archive) | - | 0 | - |
| Megatron Core | Stampede3 PVC | not tested (no execution in the archive) | - | 0 | - |
| Megatron Core | Lonestar6 A100 | not tested (no execution in the archive) | - | 0 | - |
| JAX | Rented H100 SXM | not tested (no execution in the archive) | - | 0 | - |
| JAX | Stampede3 PVC | not tested (no execution in the archive) | - | 0 | - |
| JAX | Lonestar6 A100 | not tested (no execution in the archive) | - | 0 | - |

Paper-certified counts (Tables XII and XVI), read from the certificates:

| Certificate | Platform | Framework | Certified state | Capsules | Atomic outcomes |
|---|---|---|---|---|---|
| p6_coverage_rented_h100_ddp_native | Rented H100 SXM | DDP | native_success | 21 | {"native_success": 21} |
| p6_coverage_rented_h100_tp_native | Rented H100 SXM | TP | native_success | 21 | {"native_success": 21} |
| p6_coverage_rented_h100_pp_native | Rented H100 SXM | PP | native_success | 18 | {"native_success": 18} |
| p6_coverage_stampede_h100_ddp_native | Stampede3 H100 | DDP | native_success | 40 | {"native_success": 40} |
| p6_coverage_stampede_h100_tp_native | Stampede3 H100 | TP | native_success | 18 | {"native_success": 18} |
| p6_coverage_stampede_h100_pp_unsupported | Stampede3 H100 | PP | unsupported_configuration | 3 | {"unsupported_configuration": 3} |
| p6_coverage_stampede_pvc_ddp_native | Stampede3 PVC | DDP | native_success | 27 | {"native_success": 27} |
| p6_coverage_stampede_pvc_ddp_fallback | Stampede3 PVC | DDP | fallback_success | 9 | {"fallback_success": 9} |
| p6_coverage_stampede_pvc_tp_xccl_unsupported | Stampede3 PVC | TP | unsupported_configuration | 9 | {"unsupported_configuration": 9} |
| p6_coverage_stampede_pvc_pp_xccl_unsupported | Stampede3 PVC | PP | unsupported_configuration | 9 | {"unsupported_configuration": 9} |
| p6_pvc_drmfd_log_derived_outcome | Stampede3 PVC | TP (DRMFD gate) | failed_during_measurement | 1 | {"failed_during_measurement": 1} |
| p6_pvc_tar_native_xccl_support_state | Stampede3 PVC | TP/PP (native XCCL) | unsupported_configuration | 18 | {"unsupported_configuration": 18} |
| p6_h100_support_default_multirail | Stampede3 H100 | DDP (collective support matrix) | mixed | 5 | {"failed_first_collective": 4, "failed_during_measurement": 1} |
| p6_h100_support_isolated_ndr_gdr | Stampede3 H100 | DDP (collective support matrix) | mixed | 5 | {"failed_during_measurement": 3, "failed_first_collective": 2} |
| p6_h100_support_tcp_fallback | Stampede3 H100 | DDP (collective support matrix) | fallback_success | 5 | {"fallback_success": 5} |
| p6_h100_support_isolated_ndr_hoststaged | Stampede3 H100 | DDP (collective support matrix) | success_with_required_changes | 5 | {"success_with_required_changes": 5} |

Configuration changes actually required or recorded:

| Platform | Framework | Change | Why / status |
|---|---|---|---|
| Stampede3 H100 | DDP, FSDP2, Megatron Core, JAX (2 nodes) | NCCL_IB_HCA==mlx5_0 (leading '=' is part of the value) and NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA on the NDR rail) | default multi-rail and isolated-NDR-with-GDR both fail at first collective or during measurement |
| Stampede3 H100 | DDP (2 nodes, ladder2) | NCCL_IB_DISABLE=1 / NCCL_SOCKET_IFNAME (TCP socket path) | registered fallback; completes but about 3.8x slower than host-staged RDMA at W-small (certificate p6_h100_rdma_over_tcp_wsmall_throughput_ratio) |
| Stampede3 PVC | DDP, TP (1 node) | ZE_FLAT_DEVICE_HIERARCHY=FLAT and CCL_ZE_IPC_EXCHANGE=sockets (recorded on every native ladder run) | recorded as native_success although nondefault; the archive does not establish whether DDP fails without them (DRMFD IPC exchange failed during measurement for the TP gate) |
| Stampede3 PVC | DDP fallback | gloo backend with host-staged gradient all-reduce (manual_ddp_gloo_host_staged) | registered fallback |
| Rented H100 SXM | DDP, TP, PP | none required (portability_check required_nondefault_changes empty); site launch env carries 8-rail NCCL tuning |  |
| Lonestar6 A100 | DDP | none required; NCCL_IB_DISABLE toggled only for the socket transport study |  |

Caveats:

- 12 Stampede3 H100 two-node ladder2 executions are labelled native_success, but the archive notes say that lane completed over TCP with NCCL_IB_DISABLE=1; the paper changed these transport labels to unknown. Their 'native' label should not be read as native RDMA.
- The 10 ladder6r8 two-node 8-rank executions are labelled native_success, but legacy manifests omit NCCL_* settings, so the transport and any host-staging change are not recorded (aggregate_l6r8.py pairs this lane with the host-staged ladder5gdr lane).
- 28 of 34 PVC executions labelled native_success (incl. gates and W-medium) record CCL_ZE_IPC_EXCHANGE=sockets (and ZE_FLAT_DEVICE_HIERARCHY=FLAT); whether DDP needs them is not established (the DRMFD setting failed during measurement only in the TP gate). Under a strict reading these are 'native after site configuration change'.
- FSDP2, Megatron Core (dense and MoE) and JAX ran only on Stampede3 H100 (2 nodes, world size 8), all under the host-staged change; the record does not show they fail without it (P9 attempt 3401011 failed without GDR LOC, but that attempt is retained as an invalidated diagnostic, not a capability result). Every other framework x platform cell outside the tested ones is 'not tested', not unsupported.
- Lonestar6 DDP counts include 7 successful preflight executions in addition to the 99 accepted P10 runs; the 2 failures are preflight attempts (failed_first_collective; runs p10_ls6_preflight_a01/attempt-05/p10_ls6_preflight_rdma_off; p10_ls6_preflight_a01/attempt-06/p10_ls6_preflight_rdma_off).
- Rented H100 PP failures are from pre-repair and diagnostic archives that preceded the accepted wave.

## 3. GPU energy

GPU board power from nvidia-smi only (no CPU, DRAM, NIC, switch or cooling). Only the rank-0 node is metered; multi-node cluster power is node-0 power x node count (an assumption). PVC has no power data. J/step = cluster W x median measured step time; mJ/token = J/step / global tokens per step; PPSE_P = S_P / PIR_P within a weak-scaling ladder (S_P is scaled speedup, not strong-scaling speedup).

| Ladder / group | Ranks | Nodes | Runs | Polls/GPU | Window | Measured share of window | W per sampled GPU | Cluster W | Extrapolated | J/step | mJ/token | S_P | PIR_P | PPSE_P |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lonestar6 A100 W-small DDP ladder (nodes 1/2/4/8) | 3 | 1 | 5 | 22.0 | measured steps | n/a | 97.6 | 292.9 | no | 52.79 | 2.1480 | 1.000 | 1.000 | 1.000 |
| Lonestar6 A100 W-small DDP ladder (nodes 1/2/4/8) | 6 | 2 | 5 | 24.2 | measured steps | n/a | 94.5 | 566.8 | yes | 113.30 | 2.3050 | 1.803 | 1.935 | 0.932 |
| Lonestar6 A100 W-small DDP ladder (nodes 1/2/4/8) | 12 | 4 | 5 | 25.0 | measured steps | n/a | 89.1 | 1,069 | yes | 222.33 | 2.2617 | 3.466 | 3.649 | 0.950 |
| Lonestar6 A100 W-small DDP ladder (nodes 1/2/4/8) | 24 | 8 | 5 | 28.2 | measured steps | n/a | 88.9 | 2,134 | yes | 496.50 | 2.5253 | 6.218 | 7.283 | 0.854 |
| Stampede3 H100 legacy ladder6r8 W-small DDP (1/2/4/8) | 1 | 1 | 10 | 4.5 | whole run | 2.6% | 74.6 | 94.2 | no | 1.13 | 0.1379 | 1.000 | 1.000 | 1.000 |
| Stampede3 H100 legacy ladder6r8 W-small DDP (1/2/4/8) | 2 | 1 | 10 | 5.0 | whole run | 2.3% | 86.1 | 209.2 | no | 2.77 | 0.1691 | 1.810 | 2.221 | 0.815 |
| Stampede3 H100 legacy ladder6r8 W-small DDP (1/2/4/8) | 4 | 1 | 10 | 6.0 | whole run | 1.9% | 107.5 | 430.0 | no | 5.78 | 0.1763 | 3.569 | 4.564 | 0.782 |
| Stampede3 H100 legacy ladder6r8 W-small DDP (1/2/4/8) | 8 | 2 | 10 | 6.2 | whole run | 2.1% | 110.0 | 880.2 | yes | 12.69 | 0.1936 | 6.651 | 9.343 | 0.712 |
| Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8) | 1 | 1 | 5 | 7.4 | whole run | 14.3% | 86.3 | 143.2 | no | 7.90 | 1.9283 | 1.000 | 1.000 | 1.000 |
| Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8) | 2 | 1 | 5 | 8.4 | whole run | 13.9% | 112.8 | 316.5 | no | 20.61 | 2.5156 | 1.693 | 2.209 | 0.766 |
| Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8) | 4 | 1 | 5 | 9.6 | whole run | 12.3% | 150.6 | 602.2 | no | 38.87 | 2.3727 | 3.417 | 4.204 | 0.813 |
| Stampede3 H100 legacy W-medium DDP (ladder1 1/2/4 + ladder5gdr 8) | 8 | 2 | 3 | 9.0 | whole run | 20.3% | 148.9 | 1,191 | yes | 120.83 | 3.6875 | 4.348 | 8.314 | 0.523 |
| Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes) | 1 | 1 | 3 | 21.0 | whole run | 3.0% | 121.8 | 121.8 | no | 3.32 | 0.4047 | 1.000 | 1.000 | 1.000 |
| Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes) | 2 | 1 | 3 | 21.3 | whole run | 3.0% | 126.1 | 252.2 | no | 7.28 | 0.4446 | 1.893 | 2.071 | 0.914 |
| Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes) | 4 | 1 | 3 | 25.0 | whole run | 2.9% | 127.6 | 510.2 | no | 16.76 | 0.5113 | 3.316 | 4.190 | 0.792 |
| Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes) | 8 | 1 | 3 | 39.7 | whole run | 2.7% | 126.7 | 1,014 | no | 50.48 | 0.7703 | 4.378 | 8.325 | 0.526 |
| Rented H100 SXM DeepSpeed DDP W-small (1/2/4/8 one node, 16 two nodes) | 16 | 2 | 3 | 41.3 | whole run | 2.8% | 127.8 | 2,045 | yes | 104.71 | 0.7988 | 8.518 | 16.791 | 0.507 |
| Stampede3 H100 legacy ladder1 W-small TP (1/2/4) | 1 | 1 | 5 | 4.0 | whole run | 5.5% | 73.4 | 91.2 | no | 1.09 | 0.1331 | 1.000 | 1.000 | 1.000 |
| Stampede3 H100 legacy ladder1 W-small TP (1/2/4) | 2 | 1 | 5 | 6.0 | whole run | 9.3% | 94.5 | 243.2 | no | 8.13 | 0.4961 | 0.715 | 2.665 | 0.268 |
| Stampede3 H100 legacy ladder1 W-small TP (1/2/4) | 4 | 1 | 5 | 7.0 | whole run | 9.6% | 134.7 | 538.8 | no | 20.86 | 0.6366 | 1.234 | 5.904 | 0.209 |
| Rented H100 SXM DeepSpeed TP W-small (1/2/4/8 one node) | 1 | 1 | 3 | 20.0 | whole run | 4.6% | 123.9 | 123.9 | no | 4.82 | 0.5885 | 1.000 | 1.000 | 1.000 |
| Rented H100 SXM DeepSpeed TP W-small (1/2/4/8 one node) | 2 | 1 | 3 | 23.3 | whole run | 4.6% | 128.4 | 256.8 | no | 11.20 | 0.6834 | 1.784 | 2.073 | 0.861 |
| Rented H100 SXM DeepSpeed TP W-small (1/2/4/8 one node) | 4 | 1 | 3 | 25.7 | whole run | 4.3% | 130.2 | 520.8 | no | 24.66 | 0.7527 | 3.297 | 4.205 | 0.784 |
| Rented H100 SXM DeepSpeed TP W-small (1/2/4/8 one node) | 8 | 1 | 3 | 41.0 | whole run | 3.6% | 130.4 | 1,043 | no | 67.32 | 1.0272 | 4.830 | 8.421 | 0.574 |
| Rented H100 SXM DeepSpeed PP W-small (2/4/8 stages one node; fixed global batch) | 2 | 1 | 3 | 13.0 | whole run | 2.4% | 113.3 | 226.6 | no | 2.64 | 0.3223 | 1.000 | 1.000 | 1.000 |
| Rented H100 SXM DeepSpeed PP W-small (2/4/8 stages one node; fixed global batch) | 4 | 1 | 3 | 18.7 | whole run | 1.4% | 123.5 | 493.9 | no | 5.63 | 0.6878 | 1.031 | 2.180 | 0.473 |
| Rented H100 SXM DeepSpeed PP W-small (2/4/8 stages one node; fixed global batch) | 8 | 1 | 3 | 23.3 | whole run | 1.2% | 124.7 | 997.4 | no | 11.61 | 1.4167 | 1.010 | 4.402 | 0.229 |
| Lonestar6 A100 4-node collector-on (overhead B runs) | 12 | 4 | 32 | 25.0 | measured steps | n/a | 90.9 | 1,091 | yes | 227.30 | 2.3122 | - | - | - |
| Lonestar6 A100 4-node InfiniBand (transport R) | 12 | 4 | 6 | 25.2 | measured steps | n/a | 90.6 | 1,087 | yes | 226.72 | 2.3063 | - | - | - |
| Lonestar6 A100 4-node socket (transport S) | 12 | 4 | 6 | 25.0 | measured steps | n/a | 88.7 | 1,065 | yes | 222.21 | 2.2604 | - | - | - |
| Stampede3 H100 P9 2-node collector-on | 8 | 2 | 32 | 2.0 | measured steps | n/a | 195.4 | 1,564 | yes | 22.43 | 0.3423 | - | - | - |
| Stampede3 H100 P6 1-node instrumentation-on | 4 | 1 | 10 | 1.0 | measured steps | n/a | 170.5 | 681.9 | no | 9.10 | 0.2778 | - | - | - |
| Stampede3 H100 legacy ladder5gdr 2-node host-staged W-small | 8 | 2 | 3 | 6.3 | whole run | 4.0% | 112.0 | 896.0 | yes | 12.87 | 0.1964 | - | - | - |

'W per sampled GPU' on 1- and 2-GPU legacy Stampede3 runs averages idle GPUs too (all 4 GPUs of the node are read); cluster W uses only the active GPUs for those runs. Rented two-node 4- and 8-GPU runs are excluded (6 runs): node 0 sampled 8 GPUs while only 2 or 4 were active.

Cross-platform energy per token:

| Comparison | Platforms | Value | a / b (mJ/token) | Comparability |
|---|---|---|---|---|
| mJ/token at 1 GPU | Stampede3 H100 legacy / Rented H100 SXM | 0.341 | 0.1379 / 0.4047 | window type matches (whole run incl. warmup/init) but window composition differs: measured steps are 2.6% of the Stampede3 run and 3.0% of the rented sampled window; workloads differ (DeepSpeed bf16 engine + profiler on rented). Descriptive only. |
| mJ/token at smallest unit, Lonestar6 | Lonestar6 A100 (3 GPUs, 1 node) | 2.148 | - | NOT comparable with the 1-GPU H100 values: measured-steps window, 3-GPU DDP baseline |
| mJ/token at 8 GPUs | Stampede3 H100 legacy (2 nodes) / Rented H100 SXM (1 node) | 0.251 | 0.1936 / 0.7703 | NOT matched: Stampede3 is 2 nodes with node-1 power extrapolated from node 0; rented is 1 node fully sampled; both windows are whole-run; rented 2-node 8-GPU runs cannot be used (inactive GPUs sampled on node 0) |
| window effect, same platform and scale (Stampede3 H100, 8 GPUs, 2 nodes) | P9 measured-window / legacy whole-run | 1.768 | 0.3423 / 0.1936 | same hardware class and scale; P9 has 2.0 polls per GPU; shows the size of the window effect, not a platform difference |
| window effect, same platform and scale (Stampede3 H100, 4 GPUs, 1 node) | P6 measured-window / legacy whole-run | 1.576 | 0.2778 / 0.1763 | same hardware class and scale; P6 has 1.0 poll per GPU |
| PVC power | Stampede3 PVC | - | - | no power recorded; summary power.status counts {'absent': 57} |

No energy comparison is matched across platforms: the only measured-window ladders are Lonestar6 (A100, 3-GPU nodes) and the single-scale Stampede3 P6/P9 groups, and the whole-run windows are dominated by initialization and warmup. The two same-platform window rows show that the window choice alone changes mJ/token by more than the cross-platform differences being compared.

## 4. CPU (sparse SGD study; Lonestar6 EPYC 7763 and Stampede3 SPR Xeon Max 9480)

Strong scaling, case N = 168 tasks, K = 4 batches (held-out, 4 cohorts, 6 nodes per platform). S = T1/TP and E = S/P against the serial session of the same case; nodes averaged within cohort, cohorts weighted equally. Resident = mean of batches 2..K; complete = whole fresh session.

| Platform | Backend | P | Resident TP (s) | E resident | Complete TP (s) | E complete |
|---|---|---|---|---|---|---|
| Lonestar6 (AMD EPYC 7763) | loky | 14 | 17.493 | 0.967 | 75.085 | 0.906 |
| Lonestar6 (AMD EPYC 7763) | loky | 56 | 5.500 | 0.769 | 28.760 | 0.591 |
| Lonestar6 (AMD EPYC 7763) | loky | 112 | 4.116 | 0.514 | 23.216 | 0.366 |
| Lonestar6 (AMD EPYC 7763) | threading | 14 | 17.644 | 0.959 | 75.364 | 0.903 |
| Lonestar6 (AMD EPYC 7763) | threading | 56 | 5.881 | 0.719 | 28.351 | 0.600 |
| Lonestar6 (AMD EPYC 7763) | threading | 112 | 4.714 | 0.449 | 26.661 | 0.319 |
| Lonestar6 (AMD EPYC 7763) | dask | 14 | 18.498 | 0.915 | 81.557 | 0.834 |
| Lonestar6 (AMD EPYC 7763) | dask | 56 | 5.670 | 0.746 | 30.936 | 0.550 |
| Lonestar6 (AMD EPYC 7763) | dask | 112 | 4.599 | 0.460 | 28.160 | 0.302 |
| Lonestar6 (AMD EPYC 7763) | ray | 14 | 17.897 | 0.945 | 87.748 | 0.775 |
| Lonestar6 (AMD EPYC 7763) | ray | 56 | 5.579 | 0.758 | 39.997 | 0.425 |
| Lonestar6 (AMD EPYC 7763) | ray | 112 | 4.271 | 0.495 | 35.799 | 0.238 |
| Stampede3 SPR (Xeon Max 9480) | loky | 14 | 21.802 | 0.975 | 93.614 | 0.912 |
| Stampede3 SPR (Xeon Max 9480) | loky | 56 | 7.410 | 0.717 | 36.229 | 0.589 |
| Stampede3 SPR (Xeon Max 9480) | loky | 112 | 5.278 | 0.504 | 28.376 | 0.376 |
| Stampede3 SPR (Xeon Max 9480) | threading | 14 | 26.506 | 0.802 | 111.053 | 0.769 |
| Stampede3 SPR (Xeon Max 9480) | threading | 56 | 8.328 | 0.638 | 38.536 | 0.554 |
| Stampede3 SPR (Xeon Max 9480) | threading | 112 | 5.681 | 0.468 | 32.931 | 0.324 |
| Stampede3 SPR (Xeon Max 9480) | dask | 14 | 21.842 | 0.973 | 96.693 | 0.883 |
| Stampede3 SPR (Xeon Max 9480) | dask | 56 | 7.443 | 0.714 | 39.449 | 0.541 |
| Stampede3 SPR (Xeon Max 9480) | dask | 112 | 6.386 | 0.416 | 36.855 | 0.290 |
| Stampede3 SPR (Xeon Max 9480) | ray | 14 | 21.992 | 0.967 | 106.671 | 0.801 |
| Stampede3 SPR (Xeon Max 9480) | ray | 56 | 8.537 | 0.623 | 52.386 | 0.408 |
| Stampede3 SPR (Xeon Max 9480) | ray | 112 | 6.147 | 0.432 | 44.679 | 0.239 |

ET slope (dE/dlog2 P over P = 14, 56, 112; N = 168, K = 4):

| Platform | Backend | Resident | Complete | Complete incl. E1 = 1 |
|---|---|---|---|---|
| Lonestar6 (AMD EPYC 7763) | loky | -0.144 | -0.177 | -0.088 |
| Lonestar6 (AMD EPYC 7763) | threading | -0.163 | -0.188 | -0.092 |
| Lonestar6 (AMD EPYC 7763) | dask | -0.142 | -0.172 | -0.096 |
| Lonestar6 (AMD EPYC 7763) | ray | -0.142 | -0.179 | -0.109 |
| Stampede3 SPR (Xeon Max 9480) | loky | -0.153 | -0.176 | -0.087 |
| Stampede3 SPR (Xeon Max 9480) | threading | -0.107 | -0.142 | -0.093 |
| Stampede3 SPR (Xeon Max 9480) | dask | -0.178 | -0.194 | -0.098 |
| Stampede3 SPR (Xeon Max 9480) | ray | -0.177 | -0.189 | -0.111 |

Cross-platform consistency (1 - VR) for N = 168, K = 4, best time over P per backend:

| Backend | Boundary | Best LS6 (s @P) | Best SPR (s @P) | 1 - VR (raw time) | 1 - VR (speedup-normalized, not NNoPP v1) |
|---|---|---|---|---|---|
| serial | resident | 236.853 @1 | 297.676 @1 | 0.898 | 1.000 |
| loky | resident | 4.116 @112 | 5.278 @112 | 0.890 | 0.990 |
| threading | resident | 4.714 @112 | 5.681 @112 | 0.915 | 0.979 |
| dask | resident | 4.599 @112 | 6.386 @112 | 0.860 | 0.952 |
| ray | resident | 4.271 @112 | 6.147 @112 | 0.847 | 0.937 |
| serial | complete | 952.441 @1 | 1,196 @1 | 0.898 | 1.000 |
| loky | complete | 23.216 @112 | 28.376 @112 | 0.909 | 0.987 |
| threading | complete | 26.661 @112 | 32.931 @112 | 0.905 | 0.992 |
| dask | complete | 28.160 @112 | 36.855 @112 | 0.882 | 0.980 |
| ray | complete | 35.799 @112 | 44.679 @112 | 0.901 | 0.997 |

Across all 6 cases and both boundaries, raw-time consistency ranges 0.759 to 0.960; with two platforms VR cannot exceed 0.5, and the raw-time value mostly reflects the per-core speed difference (serial alone is below 1).

Backend availability: All four backends (loky, threading, dask, ray) and serial have strong-scaling data on both platforms in validation_4. The earlier inventory prose listed CPU-seconds only for loky and ray; dask values exist for both platforms, while threading CPU-seconds cannot be summed because the threading backend records only an overlapping process-wide CPU delta per task (cpu_measurement_scope).

Calibration cost and break-even (original primary tables; node-seconds; break-even H* = profile cost / per-trace saving against fixed loky14, per cohort):

| Platform | Policy | Sessions | Profile node-s | H* range over 4 cohorts (traces) |
|---|---|---|---|---|
| Lonestar6 (AMD EPYC 7763) | Cal112/3 | 26 | 1,634 | 19.9 to 20.5 |
| Lonestar6 (AMD EPYC 7763) | CalBest | 52 | 4,661 | 56.6 to 58.5 |
| Lonestar6 (AMD EPYC 7763) | Resident | 26 | 3,027 | 36.8 to 38.0 |
| Lonestar6 (AMD EPYC 7763) | affine | 52 | 4,661 | 55.4 to 57.2 |
| Lonestar6 (AMD EPYC 7763) | fixed loky14 | 0 | 0.0 | - |
| Lonestar6 (AMD EPYC 7763) | phase-linear | 52 | 4,661 | 55.4 to 57.2 |
| Lonestar6 (AMD EPYC 7763) | phase-wave | 52 | 4,661 | 54.2 to 55.8 |
| Lonestar6 (AMD EPYC 7763) | shared acquisition (union) | - | 4,661 | - |
| Lonestar6 (AMD EPYC 7763) | whole-wave | 52 | 4,661 | 54.2 to 55.8 |
| Stampede3 SPR (Xeon Max 9480) | Cal112/3 | 26 | 2,046 | 19.5 to 19.8 |
| Stampede3 SPR (Xeon Max 9480) | CalBest | 52 | 5,831 | 55.5 to 56.5 |
| Stampede3 SPR (Xeon Max 9480) | Resident | 26 | 3,785 | 36.0 to 36.7 |
| Stampede3 SPR (Xeon Max 9480) | affine | 52 | 5,831 | 55.6 to 58.9 |
| Stampede3 SPR (Xeon Max 9480) | fixed loky14 | 0 | 0.0 | - |
| Stampede3 SPR (Xeon Max 9480) | phase-linear | 52 | 5,831 | 54.5 to 55.5 |
| Stampede3 SPR (Xeon Max 9480) | phase-wave | 52 | 5,831 | 54.2 to 55.8 |
| Stampede3 SPR (Xeon Max 9480) | shared acquisition (union) | - | 5,831 | - |
| Stampede3 SPR (Xeon Max 9480) | whole-wave | 52 | 5,831 | 54.2 to 55.8 |

- Lonestar6 (AMD EPYC 7763): phase-wave overtakes Cal112/3 after 867 four-case traces (extra profile 3,027 node-s / extra saving 3.492 node-s per trace).
- Stampede3 SPR (Xeon Max 9480): phase-wave overtakes Cal112/3 after 1,597 four-case traces (extra profile 3,785 node-s / extra saving 2.370 node-s per trace).
- Lonestar6 (AMD EPYC 7763): hindsight best constant joblib:112 (selected with evaluation data; not deployable).
- Stampede3 SPR (Xeon Max 9480): hindsight best constant joblib:112 (selected with evaluation data; not deployable).

Focused LS6 dense extension (Covertype HGB, N = 32, K = 3, P = 8):

- Profiled policy vs fixed threading: equal-cohort mean saving -8.412 node-s per trace (cohort range -19.575 to 12.385); point break-even {'kind': 'never', 'first_profitable_H': None, 'last_profitable_H': None}; 20 accepted sessions.
- cohort f3_v1: profile 410.25 node-s, saving -19.575 s/trace, net at H = 100 -2,368 node-s.
- cohort f3_v2: profile 410.25 node-s, saving 12.385 s/trace, net at H = 100 828.3 node-s.
- cohort f3_v3: profile 410.25 node-s, saving -18.048 s/trace, net at H = 100 -2,215 node-s.
- placement dask: 1x16 92.29 s vs 2x8 101.10 s (ratio 0.913); exploratory equal-total-worker placement; no 1x8 speedup or efficiency.
- placement ray: 1x16 138.14 s vs 2x8 102.60 s (ratio 1.346); exploratory equal-total-worker placement; no 1x8 speedup or efficiency.
- first-session worker-preparation excess f3_cal0: 27.45 s (first backend dask; post hoc).
- first-session worker-preparation excess f3_v1: 26.29 s (first backend loky; post hoc).
- first-session worker-preparation excess f3_v2: 27.14 s (first backend ray; post hoc).
- first-session worker-preparation excess f3_v3: 25.21 s (first backend loky; post hoc).
- first-session worker-preparation excess f3_placement: 30.25 s (first backend ray 1x16; post hoc).

Allocation utilization (original study): accepted-session node-s 55,492 of 56,368 allocated (98.4%); failed sessions 46.0 node-s; 27.7117 SU of a 35-SU cap. Per-campaign values are in cpu_metrics.csv.

CPU-seconds and memory per backend (N = 168, K = 4; task process CPU delta incl. framework work; not node utilization):

| Platform | Backend | P | Task CPU-s per session | Max worker peak RSS (MiB) | Sum of worker peak RSS (MiB) |
|---|---|---|---|---|---|
| Lonestar6 (AMD EPYC 7763) | dask | 14 | 1,015 | 245 | 3,380 |
| Lonestar6 (AMD EPYC 7763) | dask | 56 | 1,143 | 243 | 13,418 |
| Lonestar6 (AMD EPYC 7763) | dask | 112 | 1,419 | 239 | 25,958 |
| Lonestar6 (AMD EPYC 7763) | loky | 14 | 956.3 | 186 | 2,586 |
| Lonestar6 (AMD EPYC 7763) | loky | 56 | 1,125 | 186 | 10,300 |
| Lonestar6 (AMD EPYC 7763) | loky | 112 | 1,374 | 186 | 20,614 |
| Lonestar6 (AMD EPYC 7763) | threading | 14 | n/a | 319 | n/a |
| Lonestar6 (AMD EPYC 7763) | threading | 56 | n/a | 591 | n/a |
| Lonestar6 (AMD EPYC 7763) | threading | 112 | n/a | 974 | n/a |
| Lonestar6 (AMD EPYC 7763) | ray | 14 | 975.3 | 248 | 3,443 |
| Lonestar6 (AMD EPYC 7763) | ray | 56 | 1,109 | 248 | 13,740 |
| Lonestar6 (AMD EPYC 7763) | ray | 112 | 1,471 | 250 | 27,470 |
| Lonestar6 (AMD EPYC 7763) | serial | 1 | 947.0 | 195 | 195 |
| Stampede3 SPR (Xeon Max 9480) | dask | 14 | 1,207 | 243 | 3,374 |
| Stampede3 SPR (Xeon Max 9480) | dask | 56 | 1,454 | 240 | 13,267 |
| Stampede3 SPR (Xeon Max 9480) | dask | 112 | 1,629 | 239 | 25,903 |
| Stampede3 SPR (Xeon Max 9480) | loky | 14 | 1,192 | 184 | 2,570 |
| Stampede3 SPR (Xeon Max 9480) | loky | 56 | 1,425 | 185 | 10,303 |
| Stampede3 SPR (Xeon Max 9480) | loky | 112 | 1,592 | 185 | 20,550 |
| Stampede3 SPR (Xeon Max 9480) | threading | 14 | n/a | 309 | n/a |
| Stampede3 SPR (Xeon Max 9480) | threading | 56 | n/a | 581 | n/a |
| Stampede3 SPR (Xeon Max 9480) | threading | 112 | n/a | 922 | n/a |
| Stampede3 SPR (Xeon Max 9480) | ray | 14 | 1,207 | 240 | 3,337 |
| Stampede3 SPR (Xeon Max 9480) | ray | 56 | 1,478 | 240 | 13,325 |
| Stampede3 SPR (Xeon Max 9480) | ray | 112 | 1,662 | 240 | 26,514 |
| Stampede3 SPR (Xeon Max 9480) | serial | 1 | 1,186 | 194 | 194 |

Threading rows show n/a for CPU-seconds and summed RSS: the threading backend records an overlapping process-wide CPU delta per task and one shared process, so neither can be attributed per session.

Energy: 74 revision-stage result.json files carry `energy_status` = 'not measured; node-seconds are not joules' (energy_j null: True); no CPU energy, power, PPSE or MBEPR value exists.

## 5. Complexity evidence (facts only, no scores)

'Interventions' counts distinct recorded nondefault configuration changes or registered alternate paths observed on completed runs of the solution (items marked none/unsupported are context). Launcher line counts are non-blank, non-comment lines of the archived, instrumented harnesses; they are not minimal implementations and include BenchGuard instrumentation.

| Family | Solution | Interventions | What | Failure modes | Launcher / code | Dependencies |
|---|---|---|---|---|---|---|
| CPU | loky | 0 | - | 2 failed session record(s); claims: N01 [verified_negative_operational_outcome_gate_failed]; O08 [raw_failure_records_inspected]; C02 [unsupported_despite_recovered_logs_see_O08] | Backend class branch lines attributed to loky: 14 | joblib==1.5.3 |
| CPU | threading | 0 | - | 1 failed session record(s); claims: N03 [audited_terminal_observation_not_completed_validation]; F01 [independently_audited_failed_pilot_not_performance]; F02 [independently_audited_failed_pilot_not_performance]; F03 [independently_audited_failed_pilot_not_performance] | Backend class branch lines attributed to threading: 14 | joblib==1.5.3 |
| CPU | dask | 0 | - | 0 failed session record(s); claims: N04 [audited_terminal_observation_not_completed_validation] | Backend class branch lines attributed to dask: 16 | dask==2026.8.0, distributed==2026.8.0 |
| CPU | ray | 1 | shorter temporary directory for the Ray head (Unix socket path > 107 bytes), fixed in revalid agents.py before F5 | 0 failed session record(s); claims: R5_03 [independently_verified_qualification_only]; G07 [independently_captured_operational_failure] | Backend class branch lines attributed to ray: 8; plus 1 module-level RAY_ constant line(s) | ray==2.58.0 |
| GPU | DDP | 5 | Stampede3 H100 2 nodes: host-staged RDMA (NCCL_IB_HCA==mlx5_0, NCCL_NET_GDR_LEVEL=LOC); default multi-rail and isolated NDR with GDR fail; Stampede3 H100 2 nodes: TCP socket fallback (NCCL_IB_DISABLE=1) -> fallback_success; Stampede3 H100 2 nodes: RoCE auto (NCCL_IB_GID_INDEX=auto) -> fallback_success (socket path); Stampede3 PVC: ZE_FLAT_DEVICE_HIERARCHY=FLAT + CCL_ZE_IPC_EXCHANGE=sockets recorded on every native run (labelled native_success; necessity for DDP not established); Stampede3 PVC: gloo host-staged gradient all-reduce fallback ladder; none required on Rented H100 and Lonestar6 | 12 failed executions | anchor harness 376 non-blank lines shared with TP/PP (run_ddp_or_tp 72 lines incl. TP branch); rented DeepSpeed harness 1238; LS6 instrumented harness 1619 | base PyTorch only (rented adds DeepSpeed) |
| GPU | TP | 2 | Stampede3 H100 2 nodes: same host-staged RDMA change (ladder5gdr TP = success_with_required_changes); Stampede3 H100 2 nodes: RoCE auto -> fallback_success (ladder3roce TP); unsupported: Stampede3 PVC native XCCL TP at 2-8 tiles; the DRMFD IPC gate failed during measurement; none required on Rented H100 | no failed executions in the counted set | torch.distributed.tensor.parallel plan (ColwiseParallel fc1 / RowwiseParallel fc2) inside run_ddp_or_tp | base PyTorch |
| GPU | PP | 2 | unsupported: Stampede3 H100 and PVC torch.distributed.pipelining recorded unsupported_configuration; Rented H100: PP repair between the pre-repair archive (failed_initialization) and the accepted wave (archive names pre_pp_repair, two_node_pp_port_collision, scale16_hang); Stampede3 H100: runtime substitution to a separate DeepSpeed PipelineModule harness (ds_pp_bench.py) | 22 failed executions | run_pp 60 lines; ds_pp_bench.py 135 non-blank lines | DeepSpeed for the working PP paths |
| GPU | FSDP2 | 3 | NCCL_IB_HCA==mlx5_0 + NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA), required for all three adapters; LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib (P8 linker correction); P8 launcher correction: remove invalid step gres, bind accelerator by SLURM_LOCALID | no failed executions in the counted set; failed attempt 3401011: lane remained in first live collective until supervisor expiry | sbatch 97 non-blank lines; harness functions 202 lines over 1 functions (BenchGuard-instrumented harness, not a minimal launcher) | no overlay (base torch) |
| GPU | Megatron Core | 3 | NCCL_IB_HCA==mlx5_0 + NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA), required for all three adapters; LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib (P8 linker correction); P8 launcher correction: remove invalid step gres, bind accelerator by SLURM_LOCALID | no failed executions in the counted set; failed attempt 3401011: lane remained in first live collective until supervisor expiry | sbatch 120 non-blank lines; harness functions 370 lines over 4 functions (BenchGuard-instrumented harness, not a minimal launcher) | 1 pinned overlay packages: megatron-core |
| GPU | JAX | 4 | NCCL_IB_HCA==mlx5_0 + NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA), required for all three adapters; LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib (P8 linker correction); JAX_PLATFORMS=cuda, XLA_PYTHON_CLIENT_PREALLOCATE=false; P8 launcher correction: remove invalid step gres, bind accelerator by SLURM_LOCALID | no failed executions in the counted set; failed attempt 3401011: JAX lane: IBV_WC_LOC_PROT_ERR(4) on mlx5_0 after post_init | sbatch 119 non-blank lines; harness functions 492 lines over 11 functions (BenchGuard-instrumented harness, not a minimal launcher) | 7 pinned overlay packages: jax, jaxlib, jax-cuda12-plugin, jax-cuda12-pjrt, ml_dtypes, opt_einsum, scipy |

Full failure-mode lists (with claim texts and statuses) are in complexity_evidence.csv. The CPU claim C02 (OOM as the cause of the loky worker replacement) is marked unsupported in the claim table and is listed only as a claim, not as a cause.

## 6. Known gaps

- No GPU scale is common to all four platforms: Lonestar6 rungs are 3/6/12/24 GPUs; the other three share 1/2/4/8 ranks.
- Smallest units differ: single device without DDP (Stampede3 H100, PVC), DeepSpeed engine at world size 1 (rented), 3-rank DDP node (Lonestar6).
- The rented H100 wave uses a different implementation (DeepSpeed bf16 engine, gradient clipping, profiler on, CUDA-event timer); its throughput is not a like-for-like workload comparison.
- Lonestar6 per-GPU throughput is far below the H100 values for the same model dimensions; the archive does not explain the gap.
- PVC ranks are tiles; tile-to-card mapping is not recorded for the legacy ladders, so per-card PVC values are not established. PVC has no power data.
- Stampede3 H100 two-node transport is not recorded for ladder6r8, and ladder2 'native' runs used TCP per the archive notes.
- Energy: rank-0-node GPU board power only; multi-node power is extrapolated; Stampede3 measured windows hold 1-2 polls; whole-run windows are dominated by initialization; no strong-scaling ladder exists, so PPSE uses scaled speedup.
- FSDP2, Megatron Core and JAX have outcome evidence only (Stampede3 H100, 2 nodes, world size 8, host-staged); no throughput, energy or scaling values.
- TP and PP are categorical only (rented TP efficiency withdrawn; rented PP schedule drift: planned microbatches differ from resolved gradient accumulation).
- CPU: three worker counts within one node; cohorts are temporal replicates with no reported intervals; no CPU energy; threading CPU-seconds and summed RSS not attributable; focused extension is LS6-only, dense HGB, one P.
- Some revision-stage CPU failure facts are cited from claim texts rather than recomputed from raw logs (N01, N05, F01-F04, R5_03, G07).
- An RTX 5090 branch (rebuild/pvc/results/rtx5090_seq1024) exists but is outside scope; archive notes say it lacks per-rank batch and names a different backend.

