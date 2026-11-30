# BenchGuard archive: support states, configuration interventions, code size, resource ledgers

Read-only findings, 2026-10-15. Paths are relative to:
- ROOT = raw\benchguard
- SNAP = ROOT\review_bundle_2026-09-21\snapshot\BenchGuard

The capsule catalogs are in SNAP\capsules\ (p9_catalog.json, 858 entries). p10_analysis_inputs.json is at ROOT\lonestar6\releases\p10_ls6_final_2026-09-15\derived\.

## Support-state vocabulary
run_capsule_v1.schema.json outcome.status enum: native_success, success_with_required_changes (SWRC), fallback_success, failed_initialization (FI), failed_first_collective (FFC), failed_during_measurement (FDM), unsupported_configuration. Aggregate-only: mixed, incomplete (ROOT\evaluation\p9_taxonomy_protocol.json; precedence unsupported > fallback > required_changes > native > stage-specific failure).

Rented H100 task208 portability_check.json: ddp 21 success/native; pp 18 success/native + 1 build_ok/partial; tp 21 success/partial; required_nondefault_changes empty in all.

## Framework x platform x outcome (per-run capsules)
| Platform | Mode | native | SWRC | fallback | FI | FFC | FDM | unsup | Note |
|---|---|---|---|---|---|---|---|---|---|
| Rented H100 | DDP | 45 | | | | | | | |
| Rented H100 | TP | 42 | | | | | | | |
| Rented H100 | PP | 36 | | | 18 | 4 | | | failures pre-repair archive |
| S3 H100 legacy | DDP | 116 | 15 | 12 | | | | | ladder3roce fallback; ladder5gdr SWRC |
| S3 H100 legacy | TP | 45 | 3 | 3 | | | | | |
| S3 H100 legacy | PP | | | | | | | 6 | |
| S3 H100 legacy | gates | 1 | 1 | 1 | | 4 | | | |
| S3 H100 P6 | DDP boundary/instr | 30 | | | | | | | |
| S3 H100 P6 | DDP replay | | 40 | | | | | | host staged |
| S3 H100 P6 | collective support matrix | | 5 | 5 | | 6 | 4 | | default_multirail 4 FFC+1 FDM; isolated GDR 2 FFC+3 FDM; host-staged 5 SWRC; tcp 5 fallback |
| S3 H100 P9 | FSDP2 | | 8 | | | | | | 2 nodes x 4 GPUs |
| S3 H100 P9 | Megatron dense | | 8 | | | | | | |
| S3 H100 P9 | Megatron MoE | | 8 | | | | | | |
| S3 H100 P9 | JAX | | 8 | | | | | | |
| S3 H100 P8 | FSDP2/Megatron/JAX | 0 | 0 | 0 | | | | | 3 attempts, all pre-harness failures |
| S3 PVC legacy | DDP | 54 | | 18 | | | | | gloo fallback 18 |
| S3 PVC legacy | TP | 6 | | | | | 2 | 27 | FDM = drmfd gate |
| S3 PVC legacy | PP | | | | | | | 27 | |
| S3 PVC P6 | DDP manual host-staged | | 10 | | | | | | composite card 5, flat tile 5 |
| LS6 A100 | DDP | 110 | | | | 2 | | | FFC = preflight rdma_off |

P6 coverage certificates: rented ddp 21, pp 18, tp 21 native; S3 H100 ddp 40 native, tp 18 native, pp 3 unsupported; PVC ddp 27 native + 9 fallback, tp 9 unsupported, pp 9 unsupported.

P9 adapters (32 capsules): all SWRC, observed_transport host_staged, deciding env NCCL_NET_GDR_LEVEL. Required environment {NCCL_IB_HCA: "=mlx5_0", NCCL_NET_GDR_LEVEL: LOC}; JAX also JAX_PLATFORMS=cuda, XLA_PYTHON_CLIENT_PREALLOCATE=false; all add LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib.

## Configuration interventions
- Distinct non-SLURM environment keys: rented H100 21 (8-rail NCCL tuning, all runs); S3 H100 legacy 5; S3 H100 P6 matrix 27; S3 H100 P9 adapters 57 (59 JAX); PVC legacy 6 (ZE_FLAT_DEVICE_HIERARCHY, CCL_ZE_IPC_EXCHANGE=sockets vs drmfd); PVC P6 14; LS6 about 8 (transport toggle only; no required change).
- S3 H100 RDMA gate cascade: RoCE auto passed on socket fallback; mlx auto/all failed; GDR off gave host-staged SWRC.
- P6 support matrix: 10 failures under default and isolated-GDR; fixed by 2 environment variables.
- PVC: drmfd TP gate failed during measurement (2 runs); fix CCL_ZE_IPC_EXCHANGE=sockets; native xccl TP/PP unsupported (54 capsules).
- P8: 3 attempts, 2 corrections (linker LD_LIBRARY_PATH; gres binding), 0 scientific samples, final attempt exhausted.
- P9: JAX first collective failed IBV_WC_LOC_PROT_ERR on mlx5_0 (shared GDR defect) fixed by host staging for all 3 adapters; per-framework receipt deltas FSDP2 2, Megatron 1, JAX 1; 15 other control-plane corrections.

## Code size and dependencies
- Launchers: p8_fsdp2.sbatch 113, p8_megatron.sbatch 138, p8_jax.sbatch 137 lines; shared p8_harness.py 2269 lines (used by P9).
- Per-framework spans in p8_harness.py: run_fsdp2 204; run_megatron 300 + about 209 helper lines; run_jax 296 + about 218 helper lines; capability smokes fsdp2 76, megatron 91, jax 85.
- Dependencies: FSDP2 no overlay (base torch 2.11.0+cu128, NCCL 2.28.9, CUDA 12.8); Megatron overlay megatron-core 0.18.2 (1 package); JAX overlay 7 packages (about 315 MB wheels).

## Resources
- Peak memory observation.memory_bytes: rented 0.68-2.19 GB; S3 H100 2.32-35.7 GB; PVC 2.25-12.1 GB; LS6 about 2.38 GB.
- No TFLOPs/MFU field anywhere. DCGM bandwidth counters failed; fabric counters permission blocked. GPU utilization only in rented task208 device_metrics.csv.
- SU: P6 11.36 SU; P8 3.0 SU operational, 0 scientific; P9 terminal wave 18.0 SU; LS6 committed 122.50 SU of 165 cap (3 SU per A100 node-hour), 48 allocations.
