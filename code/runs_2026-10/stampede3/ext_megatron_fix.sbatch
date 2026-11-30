#!/bin/bash
#SBATCH -J nnopp-ext-megfix
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:30:00
#SBATCH --no-requeue
# Ceiling: 1 node x 0.5 h x 4 SU/node-hour = 2 SU. Megatron Core with the optimizer hand-off fixed
# (p.grad = p.main_grad; the earlier Stampede3 runs skipped every parameter) at 1, 2 and 4 GPUs on one node, three runs
# each, the same protocol and metering as ext_ladder_1node.sbatch, so it can be ranked with the other methods.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
for R in r01 r02 r03; do
  for K in 1 2 4; do torch_1n megatron ext_megatron_fix_1node_scale_$K $R $K; done
done
echo "SUMMARIES $(find "$LAD" -path '*megatron_fix*' -name summary_metrics.json | wc -l)"
