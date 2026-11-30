#!/bin/bash
#SBATCH -J nnopp-ext-l1n
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 01:45:00
#SBATCH --no-requeue
# Ceiling: 1 node x 1.75 h x 4 SU/node-hour = 7 SU. Single-node rungs, 3 runs each:
# FSDP2, Megatron Core, JAX and tensor parallelism at 1, 2 and 4 GPUs; microbatched pipeline at 2 and 4 stages.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
# self-testing: a method whose first run (r01 at its smallest scale) fails is skipped for the rest of the job
first_ok() { [ ! -f "$LAD/$1/r01/failure_report.json" ] && { [ "$2" = r01 ] || [ -f "$LAD/$1/r01/summary_metrics.json" ]; }; }
for R in r01 r02 r03; do
  for K in 1 2 4; do
    first_ok ext_fsdp2_1node_scale_1 $R    && torch_1n fsdp2    ext_fsdp2_1node_scale_$K    $R $K
    first_ok ext_megatron_1node_scale_1 $R && torch_1n megatron ext_megatron_1node_scale_$K $R $K
    first_ok ext_jax_1node_scale_1 $R      && jax_run  ext_jax_1node_scale_$K $R 1 $K
    first_ok ext_tp_1node_scale_1 $R       && torch_1n tp       ext_tp_1node_scale_$K       $R $K
  done
  for ST in 2 4; do first_ok ext_pp_1node_stages2 $R && pp_run ext_pp_1node_stages$ST $R 1 $ST; done
done
echo "SUMMARIES $(find "$LAD" -name summary_metrics.json | wc -l)  FAILURES $(find "$LAD" -name failure_report.json | wc -l)"
