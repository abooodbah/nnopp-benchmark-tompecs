#!/bin/bash
#SBATCH -J nnopp-tompecs-gpu
#SBATCH -o /scratch/08447/<user>/nnopp-tompecs/gpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-tompecs/gpu/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 02:00:00
#SBATCH --no-requeue
# 2026-11-19 runs, GPU part, on one Lonestar6 A100 node (3 GPUs). Ceiling 2 h x 3 SU.
# Order: pre-flight; phase 1 calibration; phase 5 W-xl (rounds interleaved within the phase); then phases 2,
# 3 and 4 interleaved by round (round r of every W-large configuration before round r+1; within a round, method order
# rotates and each method runs 1 GPU, 3 GPUs direct copies, 3 GPUs default back to back, so the efficiency of round r
# pairs runs made minutes apart). Every run is skipped when its DONE marker exists, so a second copy of this job
# (submitted with afterany) resumes where the first stopped. A run starts only if the job has time left for it
# (1.3 x the last duration of the same configuration, or its timeout the first time); otherwise the job exits cleanly.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-7200}
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh   # VENV, MEG_OVERLAY, EXT, HEAD, CUDA_HOME
unset NCCL_P2P_LEVEL
PY=$VENV/bin/python
G=/scratch/08447/<user>/nnopp-tompecs/gpu
CODE=$G/code
RUNS=$G/runs; STEPS=$G/steps; PWR=$G/power; PF=$G/preflight; DUR=$G/durations
mkdir -p "$RUNS" "$STEPS" "$PWR" "$PF" "$DUR"
SUM=$G/run_summary.csv
LX=$G/launch_exit.csv
[ -f "$LX" ] || echo "run_id,round,phase,model,method,gpus,nccl_p2p_level,t_launch_ns,t_exit_ns,exit_code,rapl_uj_start,rapl_uj_end,job_id,host" > "$LX"
rapl() { cat /sys/class/powercap/intel-rapl:*/energy_uj 2>/dev/null | paste -sd';' -; }
echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"

# run PHASE RUN_ID ROUND SIZE MODE GPUS NCCL(default|SYS) MB WARM MEAS TMO
run() {
  local PH=$1 ID=$2 R=$3 SZ=$4 MODE=$5 WS=$6 NC=$7 MB=$8 WU=$9 MS=${10} TMO=${11}
  local OUT=$RUNS/$ID
  [ -f "$OUT/DONE" ] && return 0
  local NEED=$TMO; [ -f "$DUR/${ID%_r[0-9][0-9]}" ] && NEED=$(( $(cat "$DUR/${ID%_r[0-9][0-9]}") * 13 / 10 + 30 ))
  local LEFT=$(( WALL - ($(date +%s) - T_JOB0) - 90 ))
  if [ "$NEED" -gt "$LEFT" ]; then echo "STOP before $ID: needs ${NEED}s, ${LEFT}s left"; exit 0; fi
  mkdir -p "$OUT"
  local PYP=$CODE; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$CODE
  local NCX="unset NCCL_P2P_LEVEL"; [ "$NC" = SYS ] && NCX="export NCCL_P2P_LEVEL=SYS"
  $PY "$CODE/power_log.py" "$PWR/power_$ID.csv" & local PL=$!
  sleep 0.5
  local RA=$(rapl) T0=$(date +%s%N)
  timeout --kill-after=15s ${TMO}s srun --overlap -N1 -n1 -c 126 -w "$HEAD" bash -c \
    "source $VENV/bin/activate && cd $CODE && $NCX && export NNOPP_SIZE=$SZ PYTHONPATH=$PYP && \
     torchrun --standalone --nproc-per-node=$WS nnopp_tompecs_bench.py --mode $MODE --run-id $ID --round $R \
     --output-dir $OUT --summary-csv $SUM --steps-csv $STEPS/steps_$ID.csv --micro-batch-size $MB \
     --warmup-steps $WU --measured-steps $MS" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  local RC=$? T1=$(date +%s%N) RB=$(rapl)
  sleep 0.5; kill -TERM $PL 2>/dev/null; wait $PL 2>/dev/null
  echo "$ID,$R,$PH,W-$SZ,$MODE,$WS,$NC,$T0,$T1,$RC,$RA,$RB,$SLURM_JOB_ID,$(hostname)" >> "$LX"
  if ! grep -q "^$ID," "$SUM" 2>/dev/null; then  # the harness did not write its row (killed or hung): record it here
    [ -f "$SUM" ] || echo "run_id,round,model,method,gpus,nccl_p2p_level,status,t_session_start,t_warmup_start,t_steady_start,t_steady_end,t_session_end,tokens_steady,loss_first,loss_last,peak_mem_alloc_gib,peak_mem_res_gib,warmup_steps,measured_steps,tokens_per_step,steady_s,steady_tok_s,failure_class,job_id,host" > "$SUM"
    local FC=exit_$RC; [ "$RC" = 124 ] || [ "$RC" = 137 ] && FC=timeout_${TMO}s
    grep -qi "out of memory" "$OUT/stderr.log" && FC="cuda_out_of_memory;$FC"
    local ST=X; [[ "$FC" == cuda_out_of_memory* ]] && ST=U
    echo "$ID,$R,W-$SZ,$MODE,$WS,$NC,$ST,,,,,,,,,,,$WU,$MS,,,,$FC,$SLURM_JOB_ID,$(hostname)" >> "$SUM"
  fi
  echo $(( (T1 - T0) / 1000000000 )) > "$DUR/${ID%_r[0-9][0-9]}"
  local STC=$(grep "^$ID," "$SUM" | tail -n1 | cut -d, -f7)
  local NA=$(( $(cat "$OUT/ATTEMPTS" 2>/dev/null || echo 0) + 1 )); echo $NA > "$OUT/ATTEMPTS"
  if [ "$STC" = X ]; then
    # a failure that is not out of memory: stop the job if it happens in the pre-flight or the calibration sweep
    # (likely a harness or environment error); elsewhere retry once in the next job, then keep the outcome
    if [ "$PH" -le 1 ]; then echo "ABORT: $ID status X in phase $PH; see $OUT"; exit 2; fi
    [ "$NA" -ge 2 ] && touch "$OUT/DONE"
  else
    touch "$OUT/DONE"
  fi
  echo "RUN $ID exit=$RC $(( (T1 - T0) / 1000000 )) ms $(tail -n1 "$OUT/stdout.log" 2>/dev/null)"
}

# ---------------- pre-flight ----------------
if [ ! -f "$PF/DONE" ]; then
  {
    echo "== powercap $(date -u +%FT%TZ)"; ls -la /sys/class/powercap/ 2>&1
    echo "== cat /sys/class/powercap/intel-rapl:0/energy_uj"; cat /sys/class/powercap/intel-rapl:0/energy_uj 2>&1
    echo "exit=$?"
    echo "== lscpu model"; lscpu | grep -i "model name" 2>&1
    echo "== nvidia-smi"; nvidia-smi -L 2>&1; nvidia-smi topo -m 2>&1
  } > "$PF/preflight.log"
  $PY "$CODE/power_log.py" "$PF/power_10s_idle.csv" & PL=$!
  sleep 10; kill -TERM $PL; wait $PL 2>/dev/null
  $PY - "$PF/power_10s_idle.csv" >> "$PF/preflight.log" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["nvsmi_timestamp"] != "#"]
print("== 10 Hz power log check:", len(rows), "lines")
by = {}
for r in rows:
    by.setdefault(r["gpu_index"], []).append(int(r["host_ns"]))
for g, ts in sorted(by.items()):
    d = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    if d:
        print(f"gpu {g}: {len(ts)} samples, mean gap {sum(d)/len(d):.1f} ms, max gap {max(d):.1f} ms, gaps > 200 ms: {sum(x > 200 for x in d)}")
EOF
  $PY -c "
for name, h, nh in (('W-large', 1536, 24), ('W-xl', 2560, 40)):
    print('== TP on 3 GPUs', name, 'heads', nh, nh % 3 == 0, 'hidden', h, h % 3 == 0, 'MLP width', 4 * h, (4 * h) % 3 == 0)
" >> "$PF/preflight.log"
  run 0 pf_xl_fsdp2_3g_sys_dry r01 xl fsdp2 3 SYS 1 1 2 600
  echo "== W-xl FSDP2 dry run (1 + 2 steps, SYS, micro-batch 1): $(grep '^pf_xl' "$SUM" | cut -d, -f7,16,17,23)" >> "$PF/preflight.log"
  cat "$PF/preflight.log"
  NPW=$(grep -vc '#' "$PF/power_10s_idle.csv" 2>/dev/null || echo 0)
  if [ "$NPW" -lt 50 ]; then echo "ABORT: 10 Hz power log wrote $NPW lines in 10 s"; exit 2; fi
  touch "$PF/DONE"
fi

# ---------------- Phase 1: calibration sweep (W-large, 3 GPUs, 3 + 15 steps, 1 run) ----------------
for NC in SYS default; do
  run 1 p1_large_ddp_3g_${NC}_r01      r01 large ddp      3 $NC 4 3 15 600
  run 1 p1_large_fsdp2_3g_${NC}_r01    r01 large fsdp2    3 $NC 4 3 15 600
  run 1 p1_large_megatron_3g_${NC}_r01 r01 large megatron 3 $NC 2 3 15 600
  run 1 p1_large_tp_3g_${NC}_r01       r01 large tp       3 $NC 1 3 15 600
done

# ---------------- Phase 5: W-xl (5a FSDP2 SYS 5+50 x5; 5b FSDP2 default 3+15 x3; 5c DDP SYS 1 step x1) ----------------
for i in 1 2 3 4 5; do
  R=r0$i
  run 5 p5a_xl_fsdp2_3g_SYS_$R r$(printf %02d $i) xl fsdp2 3 SYS 1 5 50 900
  [ $i -le 3 ] && run 5 p5b_xl_fsdp2_3g_default_$R r$(printf %02d $i) xl fsdp2 3 default 1 3 15 1200
  [ $i -eq 1 ] && run 5 p5c_xl_ddp_3g_SYS_$R r01 xl ddp 3 SYS 1 0 1 420
done

# ---------------- Phases 2, 3, 4 interleaved by round ----------------
M=(ddp fsdp2 megatron tp)
declare -A MB=([ddp]=4 [fsdp2]=4 [megatron]=2 [tp]=1)
for i in 1 2 3 4 5 6; do
  R=r0$i
  for k in 0 1 2 3; do
    m=${M[$(( (i - 1 + k) % 4 ))]}
    run 2 p2_large_${m}_1g_default_$R $R large $m 1 default ${MB[$m]} 5 150 600
    run 3 p3_large_${m}_3g_SYS_$R     $R large $m 3 SYS     ${MB[$m]} 5 150 900
    [ $i -le 5 ] && run 4 p4_large_${m}_3g_default_$R $R large $m 3 default ${MB[$m]} 3 30 900
  done
done
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls -d $RUNS/*/DONE 2>/dev/null | wc -l)"
