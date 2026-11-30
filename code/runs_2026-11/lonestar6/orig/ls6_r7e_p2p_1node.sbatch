#!/bin/bash
#SBATCH -J nnopp-r7e-p2p-1n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:00:00
#SBATCH --no-requeue
# Ceiling: 1 node x 1 h x 3 SU/node-hour = 3 SU. The probe of job 3533459 showed that default NCCL on a
# Lonestar6 A100 node routes GPU-to-GPU traffic through host shared memory (0.9 to 1.9 GB/s bus bandwidth), because
# the node's three GPUs sit on two sockets; NCCL_P2P_LEVEL=SYS enables direct CUDA peer copies (11.8 to 14.9 GB/s).
# This job repeats the three-GPU runs with that one site change, three runs each: W-large DDP, FSDP2, Megatron Core
# (fixed, 2 sequences per GPU) and TP with 3 warm-up and 30 measured steps; W-small Megatron Core (fixed) and W-small
# DDP and FSDP2 over 1,000 steps. The one-GPU runs need no exchange, so the default-setting one-GPU runs stay the base.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export NCCL_P2P_LEVEL=SYS
export TMO=900
ST="--warmup-steps 3 --measured-steps 30"
for R in r01 r02 r03; do
  NNOPP_SIZE=large torch_1n ddp      ext_large30p_ddp_ls6_3      $R 3 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_1n fsdp2    ext_large30p_fsdp2_ls6_3    $R 3 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_1n megatron ext_large30p_megatron_ls6_3 $R 3 --micro-batch-size 2 $ST
  NNOPP_SIZE=large torch_1n tp       ext_large30p_tp_ls6_3       $R 3 --micro-batch-size 1 $ST
  torch_1n megatron ext_megatron_ls6_fixp_3 $R 3
  torch_1n ddp      ext_ddp_ls6_longp_3     $R 3 --measured-steps 1000
  torch_1n fsdp2    ext_fsdp2_ls6_longp_3   $R 3 --measured-steps 1000
done
echo "SUMMARIES $(find "$LAD" \( -path '*large30p*' -o -path '*fixp*' -o -path '*longp*' \) -name summary_metrics.json | wc -l)"
