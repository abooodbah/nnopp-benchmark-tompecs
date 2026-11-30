#!/bin/bash
#SBATCH -J nnopp-use-cpu
#SBATCH -A <account>
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 01:00:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-usefulness/cpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-usefulness/cpu/%x.%j.err
# Usefulness per method. One CPU node, 1 h per link.
# Same harness (run in place), venv, snapshot, data and thread limits as runs_2026-11/lonestar6/tompecs_cpu.sbatch.
# Order: probe of each library's default worker count (once, frozen in defaults.env); calibration (one-case strategy
# restricted to one method: N=112, K=3, two fresh sessions per candidate, the default included); the recommendation
# file; then 3 reuse rounds of every candidate on the four cases (N=56/168, K=1/4), method, candidate and case order
# rotated by the round index. Every run is one fresh session and is skipped when its DONE marker exists, so the next
# link (afterany) resumes. A run starts only if the job has time for it (1.3 x the last duration of the same
# configuration + 20 s, or 240 s the first time). Output files carry the attempt number, so a run killed at the wall
# limit never counts as done. A failed run is retried once in a later link, then its outcome is kept.
# DRYRUN=1 bash usefulness_cpu.sbatch prints the run list and does nothing else.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-3600}
U=/scratch/08447/<user>/nnopp-usefulness/cpu
OUT=$U/results; DONE=$U/done; DUR=$U/durations; CODE=$U/code
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
H=/scratch/08447/<user>/nnopp-ext-ls6/cpu/src/benchmark_harness_cputime.py
PY=$P/venv/bin/python
CSV=$OUT/launch_exit.csv
DRY=${DRYRUN:-0}
if [ "$DRY" = 1 ]; then
  DEF_joblib=128; DEF_joblib_threading=128; DEF_dask=128; DEF_ray=128
else
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
  export TMPDIR=/tmp/nnopp_use_cpu_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
  module load python/3.12.11
  mkdir -p "$OUT" "$DONE" "$DUR"
  [ -f "$CSV" ] || echo "run_id,attempt,phase,round,backend,workers,tasks,batches,t_launch_ns,t_exit_ns,exit_code,status,end_to_end_s,output,job_id,host" > "$CSV"
  echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"
  # ---------------- default worker counts, probed once on the compute node ----------------
  if [ ! -f "$U/defaults.env" ]; then
    srun -N1 -n1 -c128 --cpu-bind=none $PY "$CODE/probe_defaults.py" "$U/defaults.json" "$U/defaults.env.tmp" \
      > "$U/defaults_probe.log" 2>&1
    RC=$?
    if [ $RC -ne 0 ] || [ ! -s "$U/defaults.env.tmp" ]; then echo "ABORT: default probe failed (exit $RC), see $U/defaults_probe.log"; exit 2; fi
    mv "$U/defaults.env.tmp" "$U/defaults.env"
    cat "$U/defaults.json"
  fi
  # shellcheck disable=SC1091
  source "$U/defaults.env"
fi
NPLAN=0

# run PHASE RUN_ID ROUND BACKEND WORKERS TASKS BATCHES
run() {
  local PH=$1 ID=$2 R=$3 B=$4 W=$5 N=$6 K=$7
  NPLAN=$((NPLAN + 1))
  if [ "$DRY" = 1 ]; then echo "PLAN $NPLAN $ID phase=$PH round=$R $B workers=$W N=$N K=$K"; return 0; fi
  [ -f "$DONE/$ID" ] && return 0
  local CFG=${ID%_[rs][0-9]*}
  local NEED=240; [ -f "$DUR/$CFG" ] && NEED=$(( $(cat "$DUR/$CFG") * 13 / 10 + 20 ))
  local LEFT=$(( WALL - ($(date +%s) - T_JOB0) - 60 ))
  if [ "$NEED" -gt "$LEFT" ]; then echo "STOP before $ID: needs ${NEED}s, ${LEFT}s left"; exit 0; fi
  local NA=$(( $(cat "$U/attempts/$ID" 2>/dev/null || echo 0) + 1 )); mkdir -p "$U/attempts"; echo $NA > "$U/attempts/$ID"
  local F=$OUT/${ID}_a${NA}.json
  local T0=$(date +%s%N)
  timeout --kill-after=15s 700s srun -N1 -n1 -c128 --cpu-bind=none $PY "$H" --backend "$B" --workers "$W" \
    --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_$N.json --batches "$K" --output "$F" \
    --evidence-label confirmatory --timeout-seconds 600 > "$U/logs_${ID}_a${NA}.txt" 2>&1
  local RC=$? T1=$(date +%s%N)
  local ST E2E
  read -r ST E2E < <($PY -c "import json,sys
try:
    j=json.load(open(sys.argv[1])); print(j.get('status'), j.get('timings',{}).get('end_to_end_seconds',''))
except Exception as e:
    print('missing', '')" "$F")
  echo "$ID,$NA,$PH,$R,$B,$W,$N,$K,$T0,$T1,$RC,$ST,$E2E,$F,$SLURM_JOB_ID,$(hostname)" >> "$CSV"
  echo $(( (T1 - T0) / 1000000000 )) > "$DUR/$CFG"
  if [ "$ST" = ok ] || [ "$NA" -ge 2 ]; then echo "$F" > "$DONE/$ID"; fi
  echo "RUN $ID a$NA exit=$RC status=$ST e2e=$E2E $(( (T1 - T0) / 1000000 )) ms"
}

LIBS=(joblib joblib_threading dask ray)
cands() {  # the method's candidates: the ladder and its untested default (skipped if it equals a ladder value)
  local B=$1 V="DEF_$1"; local D=${!V}
  local C=(14 56 112); [[ " 14 56 112 " == *" $D "* ]] || C+=("$D")
  echo "${C[@]}"
}

# ---------------- calibration: N=112, K=3, two sessions per candidate ----------------
for S in 1 2; do
  for k in 0 1 2 3; do
    B=${LIBS[$(( (S - 1 + k) % 4 ))]}
    read -r -a CC <<< "$(cands "$B")"
    n=${#CC[@]}
    for j in $(seq 0 $((n - 1))); do
      W=${CC[$(( (S - 1 + j) % n ))]}
      run cal "cal_n112_k3_${B}_${W}_s${S}" "s$S" "$B" "$W" 112 3
    done
  done
done
if [ "$DRY" != 1 ] && [ ! -f "$U/recommendation_cpu.json" ]; then
  $PY "$CODE/recommend_cpu.py" "$OUT" "$DONE" "$U/recommendation_cpu.json" || { echo "ABORT: recommendation failed"; exit 2; }
fi

# ---------------- reuse: 3 rounds, every candidate on the four cases ----------------
CASES=("168 4" "56 4" "168 1" "56 1")
for i in 1 2 3; do
  R=r0$i
  for k in 0 1 2 3; do
    B=${LIBS[$(( (i - 1 + k) % 4 ))]}
    read -r -a CC <<< "$(cands "$B")"
    n=${#CC[@]}
    for j in $(seq 0 $((n - 1))); do
      W=${CC[$(( (i - 1 + j) % n ))]}
      for c in 0 1 2 3; do
        read -r N K <<< "${CASES[$(( (i - 1 + c) % 4 ))]}"
        run reuse "n${N}_k${K}_${B}_${W}_${R}" "$R" "$B" "$W" "$N" "$K"
      done
    done
  done
done
if [ "$DRY" = 1 ]; then echo "PLANNED $NPLAN runs"; exit 0; fi
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls "$DONE" | wc -l)"
