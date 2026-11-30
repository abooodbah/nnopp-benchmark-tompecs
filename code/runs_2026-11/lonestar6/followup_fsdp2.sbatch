#!/bin/bash
#SBATCH -J nnopp-fu-fsdp2
#SBATCH -o /scratch/08447/<user>/nnopp-tompecs/gpu_followup/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-tompecs/gpu_followup/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -w c301-004
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 02:00:00
#SBATCH --no-requeue
# Follow-up job 1 (2026-11-19 evening). Ceiling 2 h x 3 SU = 6 SU; expected 1.1 to 1.4 h.
# Why FSDP2 on one GPU ran at 11.4k to 15.8k tokens/s today (node c301-002) against 18.0k to 18.6k in October (node
# c301-004, 30-step and 200-step runs, same torch 2.11.0+cu128, same launch). Runs on c301-004, October's node.
# Phase 1: W-large FSDP2, 1 GPU, 5 + 150 steps, 2 x 2 design, 4 repeats, cell order rotated each repeat:
#          loss read back every step (today) or only at the end (October); 10 Hz power log on (today) or off.
# Phase 2: DDP, 1 GPU, control: today's settings and both switches off, 3 repeats.
# Phase 3: FSDP2, 3 GPUs, direct copies: today's settings and both switches off, 3 repeats.
# Phase 4: order flip: Megatron Core 3 GPUs (direct copies) before 1 GPU, 3 rounds (today 1 GPU always ran first).
source /scratch/08447/<user>/nnopp-tompecs/gpu_followup/code/followup_common.sh
preflight
PLOG=0 XARGS="--loss-readback end" run 0 f0_smoke_fsdp2_1g_rbend_nolog_r01 r01 large fsdp2 1 default 4 1 2 400

CELLS=("step 1" "end 1" "step 0" "end 0")
for i in 1 2 3 4; do
  R=r0$i
  for k in 0 1 2 3; do
    set -- ${CELLS[$(( (i - 1 + k) % 4 ))]}
    RB=$1 LG=$2; LN=log; [ "$LG" = 0 ] && LN=nolog
    PLOG=$LG XARGS="--loss-readback $RB" run 1 f1_large_fsdp2_1g_default_rb${RB}_${LN}_$R $R large fsdp2 1 default 4 5 150 600
  done
  if [ $i -le 3 ]; then
    if [ $((i % 2)) = 1 ]; then ORD="today off"; else ORD="off today"; fi
    for v in $ORD; do
      if [ $v = today ]; then PL=1 XA="--loss-readback step" S=rbstep_log; else PL=0 XA="--loss-readback end" S=rbend_nolog; fi
      PLOG=$PL XARGS="$XA" run 2 f2_large_ddp_1g_default_${S}_$R   $R large ddp   1 default 4 5 150 600
      PLOG=$PL XARGS="$XA" run 3 f3_large_fsdp2_3g_SYS_${S}_$R     $R large fsdp2 3 SYS     4 5 150 900
    done
    run 4 f4_large_megatron_3g_SYS_$R     $R large megatron 3 SYS     2 5 150 900
    run 4 f4_large_megatron_1g_default_$R $R large megatron 1 default 2 5 150 600
  fi
done
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls -d $RUNS/f*/DONE 2>/dev/null | wc -l)"
