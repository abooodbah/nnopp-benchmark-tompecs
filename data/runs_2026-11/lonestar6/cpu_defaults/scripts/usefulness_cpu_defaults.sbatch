#!/bin/bash
#SBATCH -J nnopp-cpu-def
#SBATCH -A <account>
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 01:00:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-usefulness/cpu_defaults/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-usefulness/cpu_defaults/%x.%j.err
# CPU library defaults against the benchmark's settings.
# Built from usefulness_cpu.sbatch. Same venv, snapshot, data and thread limits. Two candidates per library, both at
# 112 task slots: "benchmark" (the harness settings behind the paper) and "default" (library defaults at the same
# scale), run through benchmark_harness_cputime_settings.py --settings. Order: versions and md5 log (once); pre-flight
# (one N=56, K=1 run of each library in default mode; any failure writes ABORT and stops every link); calibration
# (N=112, K=3, two fresh sessions per candidate); recommendation_cpu_defaults.json; then 3 reuse rounds of both
# candidates on the four cases (N=56/168, K=1/4), library, candidate and case order rotated by the round index.
# Every run is one fresh session and is skipped when its DONE marker exists, so the next link (afterany) resumes. A
# run starts only if the job has time for it (1.3 x the last duration of the same configuration + 20 s, or 240 s the
# first time). Output files carry the attempt number. A failed run is retried once in a later link, then its outcome
# is kept. DRYRUN=1 bash usefulness_cpu_defaults.sbatch prints the run list and does nothing else.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-3600}
U=/scratch/08447/<user>/nnopp-usefulness/cpu_defaults
OUT=$U/results; DONE=$U/done; DUR=$U/durations; CODE=$U/code
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
H0=/scratch/08447/<user>/nnopp-ext-ls6/cpu/src/benchmark_harness_cputime.py
H=$CODE/benchmark_harness_cputime_settings.py
PY=$P/venv/bin/python
CSV=$OUT/launch_exit.csv
W=112
DRY=${DRYRUN:-0}
if [ "$DRY" != 1 ]; then
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
  export TMPDIR=/tmp/nnopp_cpu_def_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
  module load python/3.12.11
  mkdir -p "$OUT" "$DONE" "$DUR"
  echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"
  if [ -f "$U/ABORT" ]; then echo "ABORT marker present, nothing run:"; cat "$U/ABORT"; exit 2; fi
  [ -f "$CSV" ] || echo "run_id,attempt,phase,round,backend,settings,workers,tasks,batches,t_launch_ns,t_exit_ns,exit_code,status,end_to_end_s,output,job_id,host" > "$CSV"
  echo "md5: $(md5sum "$H0") | $(md5sum "$H")"
  if [ ! -f "$U/versions.txt" ]; then
    { echo "utc $(date -u +%FT%TZ) job $SLURM_JOB_ID host $(hostname)"; md5sum "$H0" "$H"
      $PY - <<'EOF'
import inspect, joblib, distributed, dask, ray, sklearn
from distributed.deploy.utils import nprocesses_nthreads
from distributed import LocalCluster
import dask.config as c
print("joblib", joblib.__version__, "Parallel", inspect.signature(joblib.Parallel.__init__))
print("dask", dask.__version__, "distributed", distributed.__version__, "nprocesses_nthreads(112) =", nprocesses_nthreads(112))
print("LocalCluster", inspect.signature(LocalCluster.__init__))
print("worker-saturation", c.get("distributed.scheduler.worker-saturation"), "work-stealing", c.get("distributed.scheduler.work-stealing"))
print("ray", ray.__version__, "sklearn", sklearn.__version__)
EOF
    } > "$U/versions.txt" 2>&1
  fi
  cat "$U/versions.txt"
fi
NPLAN=0

# run PHASE RUN_ID ROUND BACKEND SETTINGS TASKS BATCHES
run() {
  local PH=$1 ID=$2 R=$3 B=$4 SET=$5 N=$6 K=$7
  NPLAN=$((NPLAN + 1))
  if [ "$DRY" = 1 ]; then echo "PLAN $NPLAN $ID phase=$PH round=$R $B settings=$SET workers=$W N=$N K=$K"; return 0; fi
  [ -f "$DONE/$ID" ] && return 0
  local CFG=${ID%_[rs][0-9]*}
  local NEED=240; [ -f "$DUR/$CFG" ] && NEED=$(( $(cat "$DUR/$CFG") * 13 / 10 + 20 ))
  local LEFT=$(( WALL - ($(date +%s) - T_JOB0) - 60 ))
  if [ "$NEED" -gt "$LEFT" ]; then echo "STOP before $ID: needs ${NEED}s, ${LEFT}s left"; exit 0; fi
  local NA=$(( $(cat "$U/attempts/$ID" 2>/dev/null || echo 0) + 1 )); mkdir -p "$U/attempts"; echo $NA > "$U/attempts/$ID"
  local F=$OUT/${ID}_a${NA}.json
  local T0=$(date +%s%N)
  timeout --kill-after=15s 700s srun -N1 -n1 -c128 --cpu-bind=none $PY "$H" --backend "$B" --workers "$W" \
    --settings "$SET" --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_$N.json --batches "$K" --output "$F" \
    --evidence-label confirmatory --timeout-seconds 600 > "$U/logs_${ID}_a${NA}.txt" 2>&1
  local RC=$? T1=$(date +%s%N)
  local ST E2E
  read -r ST E2E < <($PY -c "import json,sys
try:
    j=json.load(open(sys.argv[1])); print(j.get('status'), j.get('timings',{}).get('end_to_end_seconds',''))
except Exception as e:
    print('missing', '')" "$F")
  echo "$ID,$NA,$PH,$R,$B,$SET,$W,$N,$K,$T0,$T1,$RC,$ST,$E2E,$F,$SLURM_JOB_ID,$(hostname)" >> "$CSV"
  echo $(( (T1 - T0) / 1000000000 )) > "$DUR/$CFG"
  LAST_STATUS=$ST
  if [ "$ST" = ok ] || [ "$NA" -ge 2 ]; then echo "$F" > "$DONE/$ID"; fi
  echo "RUN $ID a$NA exit=$RC status=$ST e2e=$E2E $(( (T1 - T0) / 1000000 )) ms"
}

LIBS=(joblib joblib_threading dask ray)
SETS=(benchmark default)

# ---------------- pre-flight: default mode, N=56, K=1, one run per library ----------------
for B in "${LIBS[@]}"; do
  LAST_STATUS=skipped
  run pre "pre_n56_k1_${B}_default" pre "$B" default 56 1
  if [ "$DRY" != 1 ] && [ "$LAST_STATUS" != skipped ] && [ "$LAST_STATUS" != ok ]; then
    echo "pre-flight $B default failed (status $LAST_STATUS), see $U/logs_pre_n56_k1_${B}_default_a*.txt" > "$U/ABORT"
    echo "ABORT: $(cat "$U/ABORT")"; exit 2
  fi
done

# ---------------- calibration: N=112, K=3, two sessions per candidate ----------------
for S in 1 2; do
  for k in 0 1 2 3; do
    B=${LIBS[$(( (S - 1 + k) % 4 ))]}
    for j in 0 1; do
      SET=${SETS[$(( (S - 1 + j) % 2 ))]}
      run cal "cal_n112_k3_${B}_${SET}_s${S}" "s$S" "$B" "$SET" 112 3
    done
  done
done
if [ "$DRY" != 1 ] && [ ! -f "$U/recommendation_cpu_defaults.json" ]; then
  $PY "$CODE/recommend_cpu_defaults.py" "$OUT" "$DONE" "$U/recommendation_cpu_defaults.json" || { echo "ABORT: recommendation failed"; exit 2; }
fi

# ---------------- reuse: 3 rounds, both candidates on the four cases ----------------
CASES=("168 4" "56 4" "168 1" "56 1")
for i in 1 2 3; do
  R=r0$i
  for k in 0 1 2 3; do
    B=${LIBS[$(( (i - 1 + k) % 4 ))]}
    for j in 0 1; do
      SET=${SETS[$(( (i - 1 + j) % 2 ))]}
      for c in 0 1 2 3; do
        read -r N K <<< "${CASES[$(( (i - 1 + c) % 4 ))]}"
        run reuse "n${N}_k${K}_${B}_${SET}_${R}" "$R" "$B" "$SET" "$N" "$K"
      done
    done
  done
done
if [ "$DRY" = 1 ]; then echo "PLANNED $NPLAN runs"; exit 0; fi
echo "ALL DONE $(date -u +%FT%TZ) runs=$(ls "$DONE" | wc -l)"
