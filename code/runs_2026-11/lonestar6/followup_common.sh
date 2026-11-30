#!/bin/bash
# Shared launcher for the 2026-11-19 follow-up jobs (sourced by followup_fsdp2.sbatch and followup_wxl.sbatch).
# Same launch as the main runs (tompecs_gpu.sbatch): srun --overlap -c 126 on the node, torchrun, the 10 Hz power log
# started before and stopped after the run, RAPL read at launch and exit. Records go to a separate root, so the
# main runs' files are never touched. Two switches per run: PLOG=0 runs without the power log; XARGS adds harness flags.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-7200}
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh   # VENV, MEG_OVERLAY, HEAD, CUDA_HOME
unset NCCL_P2P_LEVEL
PY=$VENV/bin/python
G=/scratch/08447/<user>/nnopp-tompecs/gpu_followup
CODE=$G/code
RUNS=$G/runs; STEPS=$G/steps; PWR=$G/power; PF=$G/preflight_$SLURM_JOB_ID; DUR=$G/durations; SPL=$G/split
mkdir -p "$RUNS" "$STEPS" "$PWR" "$PF" "$DUR" "$SPL"
SUM=$G/run_summary.csv
LX=$G/launch_exit.csv
[ -f "$LX" ] || echo "run_id,round,phase,model,method,gpus,nccl_p2p_level,t_launch_ns,t_exit_ns,exit_code,rapl_uj_start,rapl_uj_end,job_id,host,power_log,harness_args" > "$LX"
rapl() { cat /sys/class/powercap/intel-rapl:*/energy_uj 2>/dev/null | paste -sd';' -; }
echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"

left_ok() {  # left_ok KEY TIMEOUT: enough time left for this configuration?
  local NEED=$2; [ -f "$DUR/$1" ] && NEED=$(( $(cat "$DUR/$1") * 13 / 10 + 30 ))
  local LEFT=$(( WALL - ($(date +%s) - T_JOB0) - 90 ))
  if [ "$NEED" -gt "$LEFT" ]; then echo "STOP before $1: needs ${NEED}s, ${LEFT}s left"; exit 0; fi
}

# run PHASE RUN_ID ROUND SIZE MODE GPUS NCCL(default|SYS) MB WARM MEAS TMO      (env: PLOG=1|0, XARGS="...")
run() {
  local PH=$1 ID=$2 R=$3 SZ=$4 MODE=$5 WS=$6 NC=$7 MB=$8 WU=$9 MS=${10} TMO=${11}
  local OUT=$RUNS/$ID PL=${PLOG:-1} XA=${XARGS:-}
  [ -f "$OUT/DONE" ] && return 0
  left_ok "${ID%_r[0-9][0-9]}" "$TMO"
  mkdir -p "$OUT"
  local PYP=$CODE; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$CODE
  local NCX="unset NCCL_P2P_LEVEL"; [ "$NC" = SYS ] && NCX="export NCCL_P2P_LEVEL=SYS"
  local PLP=""
  if [ "$PL" = 1 ]; then $PY "$CODE/power_log.py" "$PWR/power_$ID.csv" & PLP=$!; fi
  sleep 0.5
  local RA=$(rapl) T0=$(date +%s%N)
  timeout --kill-after=15s ${TMO}s srun --overlap -N1 -n1 -c 126 -w "$HEAD" bash -c \
    "source $VENV/bin/activate && cd $CODE && $NCX && export NNOPP_SIZE=$SZ PYTHONPATH=$PYP && \
     torchrun --standalone --nproc-per-node=$WS nnopp_tompecs_bench.py --mode $MODE --run-id $ID --round $R \
     --output-dir $OUT --summary-csv $SUM --steps-csv $STEPS/steps_$ID.csv --micro-batch-size $MB \
     --warmup-steps $WU --measured-steps $MS $XA" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  local RC=$? T1=$(date +%s%N) RB=$(rapl)
  sleep 0.5
  if [ -n "$PLP" ]; then kill -TERM $PLP 2>/dev/null; wait $PLP 2>/dev/null; fi
  echo "$ID,$R,$PH,W-$SZ,$MODE,$WS,$NC,$T0,$T1,$RC,$RA,$RB,$SLURM_JOB_ID,$(hostname),$PL,$XA" >> "$LX"
  if ! grep -q "^$ID," "$SUM" 2>/dev/null; then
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
    if [ "$PH" = 0 ]; then echo "ABORT: smoke run $ID status X; see $OUT"; exit 2; fi
    [ "$NA" -ge 2 ] && touch "$OUT/DONE"
  else
    touch "$OUT/DONE"
  fi
  echo "RUN $ID exit=$RC $(( (T1 - T0) / 1000000 )) ms $(tail -n1 "$OUT/stdout.log" 2>/dev/null)"
}

# wsplit ID NPROC NCCL(default|SYS) SIZE TMO CMD [args]   (wxl_split.py; never fatal)
wsplit() {
  local ID=$1 NP=$2 NC=$3 SZ=$4 TMO=$5; shift 5
  [ -f "$SPL/$ID.json" ] && return 0
  left_ok "split_${ID%_r[0-9][0-9]}" "$TMO"
  local NCX="unset NCCL_P2P_LEVEL"; [ "$NC" = SYS ] && NCX="export NCCL_P2P_LEVEL=SYS"
  local T0=$(date +%s%N)
  timeout --kill-after=15s ${TMO}s srun --overlap -N1 -n1 -c 126 -w "$HEAD" bash -c \
    "source $VENV/bin/activate && cd $CODE && $NCX && export NNOPP_SIZE=$SZ PYTHONPATH=$CODE && \
     torchrun --standalone --nproc-per-node=$NP wxl_split.py $* --label $ID --out $SPL/$ID.json" \
    > "$SPL/$ID.stdout.log" 2> "$SPL/$ID.stderr.log"
  local RC=$? T1=$(date +%s%N)
  echo $(( (T1 - T0) / 1000000000 )) > "$DUR/split_${ID%_r[0-9][0-9]}"
  echo "SPLIT $ID exit=$RC $(( (T1 - T0) / 1000000 )) ms $(grep '^SPLIT' "$SPL/$ID.stdout.log" | cut -c1-300)"
}

preflight() {
  {
    echo "== $(date -u +%FT%TZ) $(hostname) job $SLURM_JOB_ID"
    echo "== cat /sys/class/powercap/intel-rapl:0/energy_uj"; cat /sys/class/powercap/intel-rapl:0/energy_uj 2>&1
    echo "== nvidia-smi"; nvidia-smi -L 2>&1; nvidia-smi --query-gpu=index,clocks.max.sm,power.limit,temperature.gpu --format=csv 2>&1
  } > "$PF/preflight.log"
  $PY "$CODE/power_log.py" "$PF/power_10s_idle.csv" & local PLX=$!
  sleep 10; kill -TERM $PLX; wait $PLX 2>/dev/null
  local NPW=$(grep -vc '#' "$PF/power_10s_idle.csv" 2>/dev/null || echo 0)
  echo "== 10 s power log lines: $NPW" >> "$PF/preflight.log"
  cat "$PF/preflight.log"
  if [ "$NPW" -lt 50 ]; then echo "ABORT: 10 Hz power log wrote $NPW lines in 10 s"; exit 2; fi
}
