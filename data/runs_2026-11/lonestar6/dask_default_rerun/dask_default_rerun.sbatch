#!/bin/bash
#SBATCH -J nnopp-dask-rerun
#SBATCH -A <account>
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 01:00:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-usefulness/dask_default_rerun/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-usefulness/dask_default_rerun/%x.%j.err
# Dask default (14 x 8) against the paper's Dask setting (112 x 1) on the paper's own CPU workload (20 Newsgroups,
# N=168 tasks, K=4 batches), with one serial session as the same-job reference.
# Built from usefulness_cpu_defaults.sbatch (11-23): same venv, snapshot, dataset, thread limits and srun line, and the
# same harness copy benchmark_harness_cputime_settings.py, byte-identical (md5 checked below; a mismatch writes ABORT).
# Order:
#   1. versions.txt (once).
#   2. Pre-flight, N=56, K=1: Dask default, Dask 112 x 1, serial. Any failure writes ABORT and stops every link.
#   3. 12 pairs of N=168, K=4 sessions, default and 112 x 1. Odd pairs run default first, even pairs 112 x 1 first.
#   4. One serial N=168, K=4 session (the reference for U).
#   5. A second pass over steps 3 and 4 that retries any failed run once, in the same link.
# Every run is one fresh session and is skipped when its DONE marker exists, so a later link (afterany) resumes. A run
# starts only if the job has time for it: 1.3 x the last duration of the same configuration + 20 s, or the first time
# 240 s for Dask, 130 s for the serial pre-flight (1.3 x 84.18 s + 20 s) and 1274 s for the serial session
# (1.3 x 964.47 s + 20 s; 84.18 s and 964.47 s are the slowest campaign serial sessions of those cases).
# Output files carry the attempt number. A run that fails twice keeps its outcome; nothing is filled.
# DRYRUN=1 bash dask_default_rerun.sbatch prints the run list and does nothing else.
set -uo pipefail
T_JOB0=$(date +%s); WALL=${WALL:-3600}
U=/scratch/08447/<user>/nnopp-usefulness/dask_default_rerun
OUT=$U/results; DONE=$U/done; DUR=$U/durations; CODE=$U/code
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
H=$CODE/benchmark_harness_cputime_settings.py
H_MD5=b83a411ca7bcc985e6f8543404b8a3ae
PY=$P/venv/bin/python
CSV=$OUT/launch_exit.csv
NPAIRS=12
DRY=${DRYRUN:-0}
NPLAN=0
LAST_STATUS=skipped

if [ "$DRY" != 1 ]; then
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
  export TMPDIR=/tmp/nnopp_dask_rerun_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
  module load python/3.12.11
  mkdir -p "$OUT" "$DONE" "$DUR" "$U/attempts"
  echo "JOB $SLURM_JOB_ID start $(date -u +%FT%TZ) host $(hostname)"
  if [ -f "$U/ABORT" ]; then echo "ABORT marker present, nothing run:"; cat "$U/ABORT"; exit 2; fi
  HM=$(md5sum < "$H" | cut -d' ' -f1)
  if [ "$HM" != "$H_MD5" ]; then
    echo "harness md5 $HM is not the 11-23 copy $H_MD5" > "$U/ABORT"; echo "ABORT: $(cat "$U/ABORT")"; exit 2
  fi
  [ -f "$CSV" ] || echo "run_id,attempt,phase,pair,backend,settings,workers,tasks,batches,t_launch_ns,t_exit_ns,exit_code,status,end_to_end_s,t_ss_s,output,job_id,host" > "$CSV"
  echo "harness md5 $HM"
  if [ -f "$U/prediction/prediction_dask_default_rerun_2026-11-24.sha256" ]; then
    (cd "$U/prediction" && sha256sum -c prediction_dask_default_rerun_2026-11-24.sha256)
  else
    echo "prediction hash file missing"
  fi
  if [ ! -f "$U/versions.txt" ]; then
    { echo "utc $(date -u +%FT%TZ) job $SLURM_JOB_ID host $(hostname)"; md5sum "$H"
      lscpu | grep -E "^Model name|^CPU\(s\)|^Socket|^NUMA node\(s\)"; free -g | head -n 2; df -h /dev/shm | tail -n 1
      $PY - <<'EOF'
import inspect, joblib, distributed, dask, ray, sklearn
from distributed.deploy.utils import nprocesses_nthreads
from distributed import LocalCluster
import dask.config as c
print("dask", dask.__version__, "distributed", distributed.__version__, "nprocesses_nthreads(112) =", nprocesses_nthreads(112))
print("LocalCluster", inspect.signature(LocalCluster.__init__))
print("worker-saturation", c.get("distributed.scheduler.worker-saturation"), "work-stealing", c.get("distributed.scheduler.work-stealing"))
print("joblib", joblib.__version__, "ray", ray.__version__, "sklearn", sklearn.__version__)
EOF
    } > "$U/versions.txt" 2>&1
  fi
  cat "$U/versions.txt"
fi

# run PHASE RUN_ID PAIR BACKEND SETTINGS WORKERS TASKS BATCHES HARNESS_TIMEOUT_S FIRST_NEED_S
run() {
  local PH=$1 ID=$2 PR=$3 B=$4 SET=$5 WK=$6 N=$7 K=$8 TMO=$9 NEED0=${10}
  NPLAN=$((NPLAN + 1))
  if [ "$DRY" = 1 ]; then
    echo "PLAN $NPLAN $ID phase=$PH pair=$PR $B settings=$SET workers=$WK N=$N K=$K timeout=${TMO}s first_need=${NEED0}s"
    return 0
  fi
  LAST_STATUS=skipped
  [ -f "$DONE/$ID" ] && return 0
  local CFG=${PH}_${B}_${SET}_n${N}_k${K}
  local NEED=$NEED0; [ -f "$DUR/$CFG" ] && NEED=$(( $(cat "$DUR/$CFG") * 13 / 10 + 20 ))
  local LEFT=$(( WALL - ($(date +%s) - T_JOB0) - 60 ))
  if [ "$NEED" -gt "$LEFT" ]; then echo "STOP before $ID: needs ${NEED}s, ${LEFT}s left"; exit 0; fi
  local NA=$(( $(cat "$U/attempts/$ID" 2>/dev/null || echo 0) + 1 ))
  echo $NA > "$U/attempts/$ID"
  local F=$OUT/${ID}_a${NA}.json
  local T0; T0=$(date +%s%N)
  timeout --kill-after=15s $((TMO + 100))s srun -N1 -n1 -c128 --cpu-bind=none $PY "$H" --backend "$B" --workers "$WK" \
    --settings "$SET" --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_$N.json --batches "$K" --output "$F" \
    --evidence-label confirmatory --timeout-seconds "$TMO" > "$U/logs_${ID}_a${NA}.txt" 2>&1
  local RC=$? T1; T1=$(date +%s%N)
  local ST E2E TSS
  read -r ST E2E TSS < <($PY -c "import json, sys, statistics
try:
    j = json.load(open(sys.argv[1])); t = j.get('timings', {}); r = t.get('resident_batch_seconds') or []
    print(j.get('status'), t.get('end_to_end_seconds', 'na'), statistics.mean(r) if r else 'na')
except Exception:
    print('missing', 'na', 'na')" "$F")
  echo "$ID,$NA,$PH,$PR,$B,$SET,$WK,$N,$K,$T0,$T1,$RC,$ST,$E2E,$TSS,$F,$SLURM_JOB_ID,$(hostname)" >> "$CSV"
  echo $(( (T1 - T0) / 1000000000 )) > "$DUR/$CFG"
  LAST_STATUS=$ST
  if [ "$ST" = ok ] || [ "$NA" -ge 2 ]; then echo "$F" > "$DONE/$ID"; fi
  echo "RUN $ID a$NA exit=$RC status=$ST e2e=$E2E t_ss=$TSS $(( (T1 - T0) / 1000000 )) ms"
}

# Pre-flight: N=56, K=1, both Dask settings and serial
for SPEC in "dask default 112 600 240" "dask benchmark 112 600 240" "serial benchmark 1 600 130"; do
  read -r B SET WK TMO NEED0 <<< "$SPEC"
  run pre "pre_n56_k1_${B}_${SET}" pre "$B" "$SET" "$WK" 56 1 "$TMO" "$NEED0"
  if [ "$DRY" != 1 ] && [ "$LAST_STATUS" != skipped ] && [ "$LAST_STATUS" != ok ]; then
    echo "pre-flight $B $SET failed (status $LAST_STATUS), see $U/logs_pre_n56_k1_${B}_${SET}_a*.txt" > "$U/ABORT"
    echo "ABORT: $(cat "$U/ABORT")"; exit 2
  fi
done

# Main runs: 12 pairs, alternating order, then the serial reference session
main_runs() {
  local i PR ORDER SET
  for i in $(seq 1 "$NPAIRS"); do
    PR=$(printf 'p%02d' "$i")
    if [ $((i % 2)) -eq 1 ]; then ORDER="default benchmark"; else ORDER="benchmark default"; fi
    for SET in $ORDER; do
      run pair "n168_k4_dask_${SET}_${PR}" "$PR" dask "$SET" 112 168 4 600 240
    done
  done
  run ref n168_k4_serial_ref ref serial benchmark 1 168 4 1500 1274
}
main_runs
if [ "$DRY" = 1 ]; then echo "PLANNED $NPLAN runs"; exit 0; fi
echo "second pass (retries failed runs once) $(date -u +%FT%TZ)"
main_runs
echo "ALL DONE $(date -u +%FT%TZ) done_markers=$(ls "$DONE" | wc -l)"
