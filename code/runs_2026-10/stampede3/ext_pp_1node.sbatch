#!/bin/bash
#SBATCH -J nnopp-ext-pp1n
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:30:00
#SBATCH --no-requeue
# Ceiling: 1 node x 30 min x 4 SU/node-hour = 2 SU. Rerun of the microbatched pipeline at 2 and 4 stages (3 runs each)
# after the first attempt failed to build DeepSpeed's fused Adam with the system compiler.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
first_ok() { [ ! -f "$LAD/$1/r01/failure_report.json" ] && { [ "$2" = r01 ] || [ -f "$LAD/$1/r01/summary_metrics.json" ]; }; }
for R in r01 r02 r03; do
  for ST in 2 4; do { [ "$R" = r01 ] || [ -f "$LAD/ext_pp_1node_stages2/r01/summary_metrics.json" ]; } && pp_run ext_pp_1node_stages$ST $R 1 $ST; done
done
echo "PP SUMMARIES $(find "$LAD" -path '*ext_pp_*' -name summary_metrics.json | wc -l)"
