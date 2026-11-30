#!/bin/bash
#SBATCH -J nnopp-ext-ls6-1n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:45:00
#SBATCH --no-requeue
# Ceiling: 1 node x 45 min x 3 SU/node-hour (gpu-a100; check the rate) = 2.3 SU.
# Consistency baseline on Lonestar6 A100: FSDP2, Megatron Core and JAX on one node (3 GPUs), 3 runs each.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
for R in r01 r02 r03; do
  torch_1n fsdp2    ext_fsdp2_ls6_1node    $R 3
  torch_1n megatron ext_megatron_ls6_1node $R 3
  jax_run  ext_jax_ls6_1node $R 1 3
done
echo "SUMMARIES $(find "$LAD" -name summary_metrics.json | wc -l)  FAILURES $(find "$LAD" -name failure_report.json | wc -l)"
