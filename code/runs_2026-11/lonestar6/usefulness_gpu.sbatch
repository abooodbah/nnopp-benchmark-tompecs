#!/bin/bash
#SBATCH -J nnopp-use-gpu
#SBATCH -o /scratch/08447/<user>/nnopp-usefulness/gpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-usefulness/gpu/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 02:00:00
#SBATCH --no-requeue
# Usefulness per method, one Lonestar6 A100 node.
# Same harness as the 11-19 main runs (nnopp_tompecs_bench.py, copied unchanged from nnopp-tompecs/gpu/code), W-large,
# same micro-batches, 10 Hz power log, loss record and launch/exit stamps. Run function copied from tompecs_gpu.sbatch.
# Methods DDP, FSDP2, Megatron Core, TP. Candidates per method: 1 GPU; 2 and 3 GPUs at default settings; 2 and 3 GPUs
# with direct copies (NCCL_P2P_LEVEL=SYS). Order: pre-flight (2-GPU dry runs of TP and Megatron Core, 1 + 2 steps);
# phase 1 calibration (one run per candidate, 3 + 15 steps); the recommendation file; phase 2 reuse (3 rounds,
# 5 + 60 steps; method and candidate order rotated by the round index). Every run is skipped when its DONE marker
# exists, so the next link (afterany) resumes; a run starts only if the job has time for it.
# DRYRUN=1 bash usefulness_gpu.sbatch prints the run list and does nothing else.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-7200}
DRY=${DRYRUN:-0}
G=/scratch/08447/<user>/nnopp-usefulness/gpu
CODE=$G/code
RUNS=$G/runs; STEPS=$G/steps; PWR=$G/power; PF=$G/preflight; DUR=$G/durations
SUM=$G/run_summary.csv
LX=$G/launch_exit.csv
NPLAN=0
if [ "$DRY" != 1 ]; then
  source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh   # VENV, MEG_OVERLAY, EXT, HEAD, CUDA_HOME
  unset NCCL_P2P_LEVEL
  PY=$VENV/bin/python
  mkdir -p "$RUNS" "$STEPS" "$PWR" "$PF" "$DUR"
  [ -f "$LX" ] || echo "run_id,round,phase,model,method,gpus,nccl_p2p_level,t_launch_ns,t_exit_ns,exit_code,rapl_uj_start,rapl_uj_end,job_id,host" > "$LX"
  echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"
fi
rapl() { cat /sys/class/powercap/intel-rapl:*/energy_uj 2>/dev/null | paste -sd';' -; }

# run PHASE RUN_ID ROUND SIZE MODE GPUS NCCL(default|SYS) MB WARM MEAS TMO
run() {
  local PH=$1 ID=$2 R=$3 SZ=$4 MODE=$5 WS=$6 NC=$7 MB=$8 WU=$9 MS=${10} TMO=${11}
  NPLAN=$((NPLAN + 1))
  if [ "$DRY" = 1 ]; then echo "PLAN $NPLAN $ID phase=$PH $MODE gpus=$WS nccl=$NC mb=$MB steps=$WU+$MS tmo=$TMO"; return 0; fi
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
    # a failure that is not out of memory: stop the job if it happens in the pre-flight (likely a harness or
    # environment error); elsewhere retry once in the next link, then keep the outcome
    if [ "$PH" -le 0 ]; then echo "ABORT: $ID status X in phase $PH; see $OUT"; exit 2; fi
    [ "$NA" -ge 2 ] && touch "$OUT/DONE"
  else
    touch "$OUT/DONE"
  fi
  echo "RUN $ID exit=$RC $(( (T1 - T0) / 1000000 )) ms $(tail -n1 "$OUT/stdout.log" 2>/dev/null)"
}

M=(ddp fsdp2 megatron tp)
declare -A MB=([ddp]=4 [fsdp2]=4 [megatron]=2 [tp]=1)
CAND=("1 default" "2 default" "2 SYS" "3 default" "3 SYS")

# ---------------- pre-flight: node check and 2-GPU dry runs (not counted in C) ----------------
if [ "$DRY" = 1 ] || [ ! -f "$PF/DONE" ]; then
  if [ "$DRY" != 1 ]; then
    { echo "== $(date -u +%FT%TZ) $(hostname)"; nvidia-smi -L 2>&1; nvidia-smi topo -m 2>&1
      echo "== code md5"; md5sum "$CODE"/*.py; } > "$PF/preflight.log"
  fi
  run 0 pf_large_tp_2g_SYS_dry r01 large tp 2 SYS 1 1 2 600
  run 0 pf_large_megatron_2g_SYS_dry r01 large megatron 2 SYS 2 1 2 600
  if [ "$DRY" != 1 ]; then cat "$PF/preflight.log"; touch "$PF/DONE"; fi
fi

# ---------------- phase 1: calibration, one run per candidate, 3 + 15 steps ----------------
for k in 0 1 2 3; do
  m=${M[$k]}
  for c in 0 1 2 3 4; do
    read -r WS NC <<< "${CAND[$c]}"
    run 1 c_large_${m}_${WS}g_${NC}_r01 r01 large $m $WS $NC ${MB[$m]} 3 15 600
  done
done
if [ "$DRY" != 1 ] && [ ! -f "$G/recommendation_gpu.json" ]; then
  $PY - "$SUM" "$G/recommendation_gpu.json" <<'EOF'
import csv, json, sys, time
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["run_id"].startswith("c_large_")]
best = {}
for r in rows:
    if r["status"] not in ("N", "C") or not r["steady_tok_s"]:
        continue
    m, cand = r["method"], f"{r['gpus']}g_{r['nccl_p2p_level']}"
    best.setdefault(m, {})[cand] = float(r["steady_tok_s"])
rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": "highest calibration tokens/s",
       "methods": {m: {"recommendation": max(v, key=v.get), "calibration_tok_s": v} for m, v in best.items()}}
json.dump(rec, open(sys.argv[2], "w"), indent=1)
print(json.dumps(rec, indent=1))
EOF
fi

# ---------------- phase 2: reuse, 3 rounds, 5 + 60 steps ----------------
for i in 1 2 3; do
  R=r0$i
  for k in 0 1 2 3; do
    m=${M[$(( (i - 1 + k) % 4 ))]}
    for c in 0 1 2 3 4; do
      read -r WS NC <<< "${CAND[$(( (i - 1 + c) % 5 ))]}"
      TMO=900; [ "$WS" = 1 ] && TMO=600
      run 2 u_large_${m}_${WS}g_${NC}_$R $R large $m $WS $NC ${MB[$m]} 5 60 $TMO
    done
  done
done
if [ "$DRY" = 1 ]; then echo "PLANNED $NPLAN runs"; exit 0; fi
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls -d $RUNS/*/DONE 2>/dev/null | wc -l)"
