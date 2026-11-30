#!/bin/bash
#SBATCH -J nnopp-ext-pp
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:30:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 30 min x 4 SU/node-hour = 4 SU (expected about 1.5). Microbatched pipeline with torch AdamW:
# 2 and 4 stages on the first node, then 8 stages over both nodes, 3 runs each; every node metered.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
for R in r01 r02 r03; do
  ok() { [ "$R" = r01 ] || [ -f "$LAD/$1/r01/summary_metrics.json" ]; }
  for ST in 2 4; do ok ext_pp_1node_stages2 && pp_run ext_pp_1node_stages$ST $R 1 $ST; done
  ok ext_pp_2node_stages8 && pp_run ext_pp_2node_stages8 $R 2 8
done
echo "PP SUMMARIES $(find "$LAD" -path '*ext_pp_*' -name summary_metrics.json | wc -l)"
