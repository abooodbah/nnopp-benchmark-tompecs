#!/bin/bash
#SBATCH -J nnopp-cpu-r7b
#SBATCH -A <account>
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=128
#SBATCH -t 02:00:00
#SBATCH --no-requeue
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/cpu/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/cpu/%x.%j.err
# Continuation of cpu_r7 (skips finished results; sixteen-batch runs first). Ceiling: 1 node x 2 h on the development queue (Lonestar6 CPU nodes, the CPU study's platform), about 1.3 SU.
# (1) a dense worker ladder (2, 4, 7, 14, 28, 56, 112) for the four libraries, 168 tasks in four
# batches, to test how much S_log depends on the measured points; (2) retention at four times the job length:
# 112 workers with sixteen batches instead of four. Same harness, tasks and thread limits as the CPU study.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 PYTHONHASHSEED=0
export TMPDIR=/tmp/nnopp_cpu_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"
module load python/3.12.11
P=/work/08447/<user>/ls6/journal_benchmark_cpu_20260925
SNAP=$P/snapshots/validation_ls6_01_5b3aaa01cf1a
C=/scratch/08447/<user>/nnopp-ext-ls6/cpu
OUT=$C/results_r7; mkdir -p "$OUT"
H=$C/src/benchmark_harness_cputime.py
run() {  # backend workers batches label
  local F=$OUT/n168_k$3_$4.json
  grep -q '"status": "ok"' "$F" 2>/dev/null && { echo "skip $F"; return 0; }
  rm -f "$F"; rm -rf "${F%.json}_batches"
  srun -N1 -n1 -c128 --cpu-bind=none $P/venv/bin/python "$H" --backend "$1" --workers "$2" \
    --dataset-dir $P/data/prepared/20newsgroups --workload 20newsgroups \
    --task-manifest $SNAP/configs/news_tasks_168.json --batches "$3" --output "$F" \
    --evidence-label confirmatory --timeout-seconds 6000 && echo "OK $4 k$3" || echo "FAILED $4 k$3"
}
for B in joblib joblib_threading dask ray; do run $B 112 16 ${B}_112; done
run serial 1 16 serial_1
run serial 1 4 serial_1
for B in joblib joblib_threading dask ray; do
  for W in 112 56 28 14 7 4 2; do run $B $W 4 ${B}_$W; done
done
echo "DONE $(ls $OUT/*.json | wc -l) files"
