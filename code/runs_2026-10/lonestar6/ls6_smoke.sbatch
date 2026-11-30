#!/bin/bash
#SBATCH -J nnopp-ext-ls6-smoke
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:20:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 20 min x 3 SU/node-hour (check the rate) = 2 SU. Short runs of the FSDP2, Megatron Core and JAX
# harnesses on one node (3 GPUs) and two nodes (6 GPUs) before the measured Lonestar6 runs.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
LAD=$EXT/smoke; mkdir -p "$LAD"
S="--measured-steps 40"
torch_1n fsdp2    smoke_fsdp2_1n    r01 3 $S
torch_1n megatron smoke_megatron_1n r01 3 $S
jax_run  smoke_jax_1n r01 1 3 $S
torch_mn fsdp2    smoke_fsdp2_2n    r01 2 $S
torch_mn megatron smoke_megatron_2n r01 2 $S
jax_run  smoke_jax_2n r01 2 6 $S
for f in $(find "$LAD" -name summary_metrics.json | sort); do echo "OK $f"; done
for f in $(find "$LAD" -name failure_report.json | sort); do echo "FAIL $f"; done
