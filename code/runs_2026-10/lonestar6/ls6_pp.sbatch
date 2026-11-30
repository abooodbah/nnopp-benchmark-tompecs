#!/bin/bash
#SBATCH -J nnopp-ext-ls6-pp
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:45:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 45 min x 3 SU/node-hour = 4.5 SU. Microbatched DeepSpeed pipeline (8 microbatches, torch AdamW),
# the same schedule as the Stampede3 ladder: 2 stages on one node and 4 stages on two nodes (2 GPUs each), 3 runs each,
# every node metered. Gives pipeline parallelism a like-for-like second platform for consistency.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
for R in r01 r02 r03; do
  { [ "$R" = r01 ] || [ -f "$LAD/ext_pp_ls6_stages2/r01/summary_metrics.json" ]; } && pp_run ext_pp_ls6_stages2 $R 1 2
  { [ "$R" = r01 ] || [ -f "$LAD/ext_pp_ls6_stages4/r01/summary_metrics.json" ]; } && pp_run ext_pp_ls6_stages4 $R 2 4
done
echo "PP SUMMARIES $(find "$LAD" -path '*ext_pp_ls6*' -name summary_metrics.json | wc -l)"
