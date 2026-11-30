#!/bin/bash
#SBATCH -J nnopp-r7e-p2p-2n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:50:00
#SBATCH --no-requeue
# Ceiling: 2 nodes x 0.83 h x 3 SU/node-hour = 5 SU. The six-GPU runs over two Lonestar6 nodes repeated
# with NCCL_P2P_LEVEL=SYS (direct CUDA peer copies inside each node; see ls6_r7e_p2p_1node.sbatch), three runs each:
# W-large DDP, FSDP2 and Megatron Core (fixed) with 3 warm-up and 30 measured steps, W-small Megatron Core (fixed) and
# W-small DDP.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export NCCL_P2P_LEVEL=SYS
export TMO=900
ST="--warmup-steps 3 --measured-steps 30"
for R in r01 r02 r03; do
  NNOPP_SIZE=large torch_mn ddp      ext_large30p_ddp_ls6_6      $R 2 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_mn fsdp2    ext_large30p_fsdp2_ls6_6    $R 2 --micro-batch-size 4 $ST
  NNOPP_SIZE=large torch_mn megatron ext_large30p_megatron_ls6_6 $R 2 --micro-batch-size 2 $ST
  torch_mn megatron ext_megatron_ls6_fixp_6 $R 2
  torch_mn ddp      ext_ddp_ls6_6p          $R 2
done
echo "SUMMARIES $(find "$LAD" \( -path '*large30p*_6*' -o -path '*fixp_6*' -o -path '*ddp_ls6_6p*' \) -name summary_metrics.json | wc -l)"
