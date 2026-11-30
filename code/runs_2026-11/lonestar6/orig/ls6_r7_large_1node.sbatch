#!/bin/bash
#SBATCH -J nnopp-r7-large-1n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:15:00
#SBATCH --no-requeue
# Ceiling: 1 node x 1.58 h x 3 SU/node-hour = 4.8 SU.
# W-large (0.69B parameters, compute-bound): DDP, FSDP2, Megatron Core (fixed optimizer hand-off) and TP within the
# node, at 1 and 3 GPUs, five runs each, every GPU metered, peak memory recorded. Then W-xl (2.5B): FSDP2 at 3 GPUs
# (fits) and DDP at 3 GPUs (expected not to fit), recorded as outcomes.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export NNOPP_SIZE=large
for R in r01 r02 r03 r04 r05; do
  for WS in 1 3; do
    torch_1n ddp      ext_large_ddp_ls6_$WS      $R $WS --micro-batch-size 4
    torch_1n fsdp2    ext_large_fsdp2_ls6_$WS    $R $WS --micro-batch-size 4
    torch_1n tp       ext_large_tp_ls6_$WS       $R $WS --micro-batch-size 1
  done
done
export NNOPP_SIZE=xl
for R in r01 r02 r03; do torch_1n fsdp2 ext_xl_fsdp2_ls6_3 $R 3 --micro-batch-size 1 --measured-steps 50; done
torch_1n ddp ext_xl_ddp_ls6_3 r01 3 --micro-batch-size 1 --measured-steps 50
echo "SUMMARIES $(find "$LAD" -path '*ext_large*' -name summary_metrics.json | wc -l) XL $(find "$LAD" -path '*ext_xl*' -name summary_metrics.json | wc -l) FAILURES $(find "$LAD" \( -path '*ext_large*' -o -path '*ext_xl*' \) -name failure_report.json | wc -l)"
