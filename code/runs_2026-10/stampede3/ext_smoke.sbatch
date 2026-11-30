#!/bin/bash
#SBATCH -J nnopp-ext-smoke
#SBATCH -o /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/ext2610/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:25:00
#SBATCH --no-requeue
# Ceiling: 1 node x 25 min x 4 SU/node-hour = 1.7 SU. One short run of every harness before the measured ladders.
source /scratch/08447/<user>/nnopp-h100/ext2610/ext_common.sh
LAD=$EXT/smoke; mkdir -p "$LAD"
S="--measured-steps 40"
torch_1n fsdp2    smoke_fsdp2_w1    r01 1 $S
torch_1n fsdp2    smoke_fsdp2_w2    r01 2 $S
torch_1n megatron smoke_megatron_w1 r01 1 $S
torch_1n megatron smoke_megatron_w2 r01 2 $S
torch_1n tp       smoke_tp_w2       r01 2 $S
jax_run  smoke_jax_w1 r01 1 1 $S
jax_run  smoke_jax_w2 r01 1 2 $S
pp_run   smoke_pp_s2  r01 1 2 --measured-steps 40
for f in $(find "$LAD" -name summary_metrics.json | sort); do echo "OK $f"; done
for f in $(find "$LAD" -name failure_report.json | sort); do echo "FAIL $f"; done
