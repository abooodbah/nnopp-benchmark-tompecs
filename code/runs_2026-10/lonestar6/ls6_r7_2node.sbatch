#!/bin/bash
#SBATCH -J nnopp-r7-2n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:00:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 1 h x 3 SU/node-hour = 6 SU.
# W-large at 6 GPUs over two nodes (DDP, FSDP2, Megatron Core fixed), five runs each, every node metered; W-small
# Megatron Core fixed at 6 GPUs, three runs; W-small DDP at 6 GPUs with default NCCL and with the socket path forced
# (NCCL_IB_DISABLE=1), three runs each, for the fallback slowdown on a third platform. Megatron Core runs W-large at
# 2 sequences per GPU: its unfused attention runs out of the A100's 40 GB at 4 (job 3533176).
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
for R in r01 r02 r03 r04 r05; do
  NNOPP_SIZE=large torch_mn ddp      ext_large_ddp_ls6_6      $R 2 --micro-batch-size 4
  NNOPP_SIZE=large torch_mn fsdp2    ext_large_fsdp2_ls6_6    $R 2 --micro-batch-size 4
  NNOPP_SIZE=large torch_mn megatron ext_large_megatron_ls6_mb2_6 $R 2 --micro-batch-size 2
done
for R in r01 r02 r03; do
  torch_mn megatron ext_megatron_ls6_fix_6 $R 2
  torch_mn ddp      ext_ddp_ls6_6          $R 2
  NCCL_IB_DISABLE=1 torch_mn ddp ext_ddp_ls6_6_socket $R 2
done
echo "SUMMARIES $(find "$LAD" \( -path '*_ls6_6*' -o -path '*fix_6*' \) -name summary_metrics.json | wc -l) FAILURES $(find "$LAD" \( -path '*_ls6_6*' -o -path '*fix_6*' \) -name failure_report.json | wc -l)"
