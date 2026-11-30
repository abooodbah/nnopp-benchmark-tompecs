#!/bin/bash
#SBATCH -J nnopp-ext-ls6-4n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100
#SBATCH -N 4
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:50:00
#SBATCH --no-requeue
# Ceiling: 4 nodes x 50 min x 3 SU/node-hour (gpu-a100; check the rate) = 10 SU.
# Four times the one-node unit (12 A100 GPUs) for FSDP2, Megatron Core and JAX, 3 runs each; all nodes metered.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
for R in r01 r02 r03; do
  torch_mn fsdp2    ext_fsdp2_ls6_4node    $R 4
  torch_mn megatron ext_megatron_ls6_4node $R 4
  jax_run  ext_jax_ls6_4node $R 4 12
done
echo "SUMMARIES $(find "$LAD" -name summary_metrics.json | wc -l)  FAILURES $(find "$LAD" -name failure_report.json | wc -l)"
