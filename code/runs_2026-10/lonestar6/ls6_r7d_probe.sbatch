#!/bin/bash
#SBATCH -J nnopp-r7d-probe
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -t 00:20:00
#SBATCH --no-requeue
# Ceiling: 1 node x 0.33 h x 3 SU/node-hour = 1 SU. Why one Lonestar6 node exchanges gradients at about
# 0.7 GB/s. All-reduce bandwidth on three A100s under the launch used for the ls6_r7 runs and under alternatives.
W=/scratch/08447/<user>/nnopp-ext-ls6
source $W/venv/bin/activate
cd $W/ext
nvidia-smi topo -m
P="torchrun --standalone --nproc-per-node=3 allreduce_probe.py"
# A: torchrun directly in the batch step, whole node (128 CPUs)
$P --label direct_full_node
# B: as the ls6_r7 runs: srun --overlap -c 126 inside this allocation
srun --overlap -N1 -n1 -c 126 bash -c "source $W/venv/bin/activate && cd $W/ext && $P --label srun_overlap_c126"
# C: the step pinned to 1 CPU, to show what CPU starvation does
srun --overlap -N1 -n1 -c 1 bash -c "source $W/venv/bin/activate && cd $W/ext && $P --label srun_c1"
# D: NCCL transport variants, whole node
NCCL_P2P_DISABLE=1 $P --label p2p_disabled
NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1 $P --label shm_p2p_disabled
NCCL_P2P_LEVEL=SYS $P --label p2p_level_sys
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH $P --label debug 2>&1 | grep -E "PROBE|via|Channel 00|P2P|SHM|NET" | head -40
