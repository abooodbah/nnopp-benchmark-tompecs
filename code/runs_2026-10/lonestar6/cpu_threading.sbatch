#!/bin/bash
#SBATCH -J nnopp-cpu-threading
#SBATCH -A <account>
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 00:40:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/cpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/cpu/%x.%j.err
# Ceiling: 1 node x 40 min x 1 SU/node-hour (normal queue; check the rate) = about 0.7 SU.
# The CPU study's 168-task, 4-batch case: serial once, joblib threading at 112 workers three times, each with
# whole-process CPU time per batch (benchmark_harness_cputime.py; one added measurement, nothing else changed).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
export TMPDIR=/tmp/nnopp_cpu_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
module load python/3.12.11
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
C=/scratch/08447/<user>/nnopp-ext-ls6/cpu
OUT=$C/results; mkdir -p "$OUT"
H=$C/src/benchmark_harness_cputime.py
run() {  # backend workers label
  local F=$OUT/n168_k4_$3.json
  [ -f "$F" ] && { echo "skip $F"; return 0; }
  srun -N1 -n1 -c128 --cpu-bind=none $P/venv/bin/python "$H" --backend "$1" --workers "$2" \
    --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_168.json --batches 4 --output "$F" \
    --evidence-label confirmatory --timeout-seconds 1500 || echo "FAILED $3"
}
run serial 1 serial_1
for R in r01 r02 r03; do run joblib_threading 112 joblib_threading_112_$R; done
