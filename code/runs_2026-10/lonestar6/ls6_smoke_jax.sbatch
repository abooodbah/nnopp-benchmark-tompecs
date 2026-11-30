#!/bin/bash
#SBATCH -J nnopp-ext-ls6-smokejax
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:12:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 20 min x 3 SU/node-hour (check the rate) = 1.2 SU. JAX retest after adding ptxas;
# harnesses on one node (3 GPUs) and two nodes (6 GPUs) before the measured Lonestar6 runs.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
LAD=$EXT/smoke; mkdir -p "$LAD"; mkdir -p $EXT/smoke_failed_noptxas; mv $LAD/smoke_jax_1n $LAD/smoke_jax_2n $EXT/smoke_failed_noptxas/ 2>/dev/null || true
S="--measured-steps 40"
jax_run  smoke_jax_1n r01 1 3 $S
jax_run  smoke_jax_2n r01 2 6 $S
for f in $(find "$LAD" -name summary_metrics.json | sort); do echo "OK $f"; done
for f in $(find "$LAD" -name failure_report.json | sort); do echo "FAIL $f"; done
