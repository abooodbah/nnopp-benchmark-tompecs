#!/bin/bash
#SBATCH -J nnopp-r7c-2n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:15:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 1.25 h x 3 SU/node-hour = 7.5 SU. W-large at 6 GPUs over two nodes (DDP, FSDP2,
# Megatron Core fixed at 2 sequences per GPU), three runs, 3 warm-up and 30 measured steps, every node metered; W-small
# Megatron Core fixed at 6 GPUs, three runs; W-small DDP at 6 GPUs with default NCCL and with the socket path forced
# (NCCL_IB_DISABLE=1), three runs each.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export TMO=900
ST="--warmup-steps 3 --measured-steps 30"
for R in r01 r02 r03; do
  NNOPP_SIZE=large torch_mn ddp      ext_large30_ddp_ls6_6      $R 2 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_mn fsdp2    ext_large30_fsdp2_ls6_6    $R 2 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_mn megatron ext_large30_megatron_ls6_6 $R 2 --micro-batch-size 2 $ST
done
for R in r01 r02 r03; do
  torch_mn megatron ext_megatron_ls6_fix_6 $R 2
  torch_mn ddp      ext_ddp_ls6_6          $R 2
  NCCL_IB_DISABLE=1 torch_mn ddp ext_ddp_ls6_6_socket $R 2
done
echo "SUMMARIES $(find "$LAD" \( -path '*large30*_6*' -o -path '*fix_6*' -o -path '*ddp_ls6_6*' \) -name summary_metrics.json | wc -l)"
