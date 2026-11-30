#!/bin/bash
#SBATCH -J nnopp-tompecs-cpu
#SBATCH -A <account>
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 01:00:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-tompecs/cpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-tompecs/cpu/%x.%j.err
# 2026-11-19 runs, CPU part. Ceiling: 1 CPU node x 1 h, about 1 SU.
# The paper's main CPU case (168 tasks, four batches, 112 workers) for the four libraries, 10 interleaved rounds
# (library order rotates each round), same harness, tasks, data and thread limits as the CPU study. The harness
# records first-batch, resident (steady-state) batch and end-to-end times; this script adds the launch and exit
# stamps of every run (ns) to launch_exit.csv, so steady-state and whole-job times come from the same runs.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
export TMPDIR=/tmp/nnopp_cpu_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
module load python/3.12.11
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
OUT=/scratch/08447/<user>/nnopp-tompecs/cpu/results; mkdir -p "$OUT"
H=/scratch/08447/<user>/nnopp-ext-ls6/cpu/src/benchmark_harness_cputime.py
CSV=$OUT/launch_exit.csv
[ -f "$CSV" ] || echo "run_id,round,backend,workers,t_launch_ns,t_exit_ns,exit_code,job_id,host" > "$CSV"
run() {  # backend round
  local ID=n168_k4_$1_112_r$2 F=$OUT/n168_k4_$1_112_r$2.json
  [ -f "$F" ] && { echo "skip $ID"; return 0; }
  local T0=$(date +%s%N)
  srun -N1 -n1 -c128 --cpu-bind=none $P/venv/bin/python "$H" --backend "$1" --workers 112 \
    --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_168.json --batches 4 --output "$F" \
    --evidence-label confirmatory --timeout-seconds 900
  local RC=$? T1=$(date +%s%N)
  echo "$ID,$2,$1,112,$T0,$T1,$RC,$SLURM_JOB_ID,$(hostname)" >> "$CSV"
  echo "RUN $ID exit=$RC $(( (T1 - T0) / 1000000 )) ms"
}
LIBS=(joblib ray joblib_threading dask)
for R in 01 02 03 04 05 06 07 08 09 10; do
  i=$((10#$R - 1))
  for k in 0 1 2 3; do run ${LIBS[$(( (i + k) % 4 ))]} $R; done
done
echo "DONE $(ls $OUT/*.json | wc -l) files"
