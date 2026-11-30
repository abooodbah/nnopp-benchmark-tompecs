#!/bin/bash
#SBATCH -J nnopp-fu-wxl
#SBATCH -o /scratch/08447/<user>/nnopp-tompecs/gpu_followup/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-tompecs/gpu_followup/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -w c301-002
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 02:00:00
#SBATCH --no-requeue
# Follow-up jobs 2 and 3 (2026-11-19 evening), one job because the queue allows 3 submitted jobs per user.
# Ceiling 2 h x 3 SU = 6 SU; expected about 1.1 to 1.3 h.
# Job 3: W-xl FSDP2, 3 GPUs, direct copies, 5 + 150 steps (155, as the W-large runs), main-run settings, 5 repeats,
#        to see whether the loss ends below its first-step value over a longer run.
# Why the W-xl FSDP2 step (2.52 s with direct copies, today) took about twice the predicted 1.1 to 1.35 s. Runs on
# c301-002, the node of today's W-xl runs and of the October bandwidth probe (job 3533459). The prediction file is
# not touched; whatever this finds is a diagnosis made after the outcome.
# Primary: (a) W-xl forward and backward on one GPU in bf16, one sequence, plus AdamW on a one-third fp32 shard,
#          3 repeats; (b) collective times at W-xl's per-block and root sizes and a 1 MB to 1 GB sweep, with the
#          probe's method and its 1.41 GB all-reduce repeated, direct copies and default settings, 2 repeats each.
# Corroboration (last, never fatal): W-xl FSDP2, 3 GPUs, direct copies, 5 + 25 steps with the GPU kernels of the
#          last 5 steps recorded (NCCL time, other GPU time, their overlap), 3 repeats.
WALL=7200
source /scratch/08447/<user>/nnopp-tompecs/gpu_followup/code/followup_common.sh
preflight
# smoke runs of every new code path (2 steps each)
wsplit s0_compute_large_r01 1 default large 300 compute --warmup 1 --steps 2
wsplit s0_coll_large_SYS_r01 3 SYS large 300 coll --iters 2 --sweep-mb 1
XARGS="--profile-last 2" run 0 g0_smoke_large_fsdp2_3g_SYS_prof_r01 r01 large fsdp2 3 SYS 4 1 3 400

for i in 1 2 3; do wsplit s1_compute_xl_r0$i 1 default xl 600 compute; done
for i in 1 2; do
  wsplit s2_coll_xl_SYS_r0$i     3 SYS     xl 600 coll
  wsplit s2_coll_xl_default_r0$i 3 default xl 900 coll
done
for i in 1 2 3 4 5; do
  run 3 g3_xl_fsdp2_3g_SYS_long_r0$i r0$i xl fsdp2 3 SYS 1 5 150 900
done
for i in 1 2 3; do
  XARGS="--profile-last 5" run 2 g2_xl_fsdp2_3g_SYS_prof_r0$i r0$i xl fsdp2 3 SYS 1 5 25 900
done
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls -d $RUNS/g*/DONE 2>/dev/null | wc -l) splits=$(ls $SPL/*.json 2>/dev/null | wc -l)"
