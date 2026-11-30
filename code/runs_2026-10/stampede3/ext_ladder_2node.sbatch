#!/bin/bash
#SBATCH -J nnopp-ext-l2n
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:55:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 55 min x 4 SU/node-hour = 7.3 SU. Two-node rungs, 3 runs each: FSDP2, Megatron Core and JAX
# at 8 GPUs, and the microbatched pipeline at 8 stages. Both nodes are metered in every run.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
# self-testing: a method whose first run fails is skipped for the rest of the job
first_ok() { [ ! -f "$LAD/$1/r01/failure_report.json" ] && { [ "$2" = r01 ] || [ -f "$LAD/$1/r01/summary_metrics.json" ]; }; }
for R in r01 r02 r03; do
  first_ok ext_fsdp2_2node_scale_8 $R    && torch_2n fsdp2    ext_fsdp2_2node_scale_8    $R
  first_ok ext_megatron_2node_scale_8 $R && torch_2n megatron ext_megatron_2node_scale_8 $R
  first_ok ext_jax_2node_scale_8 $R      && jax_run  ext_jax_2node_scale_8 $R 2 8
  first_ok ext_pp_2node_stages8 $R       && pp_run   ext_pp_2node_stages8 $R 2 8
done
echo "SUMMARIES $(find "$LAD" -name summary_metrics.json | wc -l)  FAILURES $(find "$LAD" -name failure_report.json | wc -l)"
