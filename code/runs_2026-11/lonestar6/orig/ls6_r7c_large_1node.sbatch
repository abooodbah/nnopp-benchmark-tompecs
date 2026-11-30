#!/bin/bash
#SBATCH -J nnopp-r7c-large-1n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:45:00
#SBATCH --no-requeue
# Ceiling: 1 node x 1.75 h x 3 SU/node-hour = 5.3 SU.
# W-large (0.69B parameters) on one Lonestar6 A100 node: DDP, FSDP2, TP (within the node) at 4 sequences per GPU
# (TP: 1 per GPU, replicated batch) and Megatron Core (fixed) at 2 per GPU, at 1 and 3 GPUs, three runs each,
# 3 warm-up and 30 measured steps at every scale (a W-large step exchanges 2.8 GB of gradients, which takes seconds
# between the node's GPUs, so 200 steps do not fit the per-run limit), every GPU metered, peak memory recorded.
# Then W-xl (2.5B): FSDP2 at 3 GPUs (fits) and DDP at 3 GPUs (does not), 2 warm-up and 5 measured steps.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export TMO=900
ST="--warmup-steps 3 --measured-steps 30"
export NNOPP_SIZE=large
for R in r01 r02 r03; do
  for WS in 1 3; do
    torch_1n ddp      ext_large30_ddp_ls6_$WS      $R $WS --micro-batch-size 4 $ST
    torch_1n fsdp2    ext_large30_fsdp2_ls6_$WS    $R $WS --micro-batch-size 4 $ST
    torch_1n megatron ext_large30_megatron_ls6_$WS $R $WS --micro-batch-size 2 $ST
    torch_1n tp       ext_large30_tp_ls6_$WS       $R $WS --micro-batch-size 1 $ST
  done
done
export NNOPP_SIZE=xl
for R in r01 r02; do torch_1n fsdp2 ext_xl_fsdp2_ls6_3 $R 3 --micro-batch-size 1 --warmup-steps 2 --measured-steps 5; done
torch_1n ddp ext_xl_ddp_ls6_3 r01 3 --micro-batch-size 1 --warmup-steps 2 --measured-steps 5
echo "SUMMARIES $(find "$LAD" \( -path '*ext_large30*' -o -path '*ext_xl*' \) -name summary_metrics.json | wc -l) FAILURES $(find "$LAD" \( -path '*ext_large30*' -o -path '*ext_xl*' \) -name failure_report.json | wc -l)"
