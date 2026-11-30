#!/bin/bash
# Shared launch functions for the October 2026 NNoPP extension runs on Stampede3 H100.
# Every launch has its own timeout and is skipped when its summary already exists, so a requeue resumes.
W=/scratch/08447/<user>/nnopp-h100
EXT=$W/ext2610
LAD=$EXT/results
VENV=$W/venv
MEG_OVERLAY=$W/p8-envs/megatron-overlay
JAX_OVERLAY=$W/p8-envs/jax-overlay
mkdir -p "$LAD"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
PORT=$((21000 + SLURM_JOB_ID % 17000))
export NCCL_IB_HCA='=mlx5_0'          # host-staged RDMA, the site change two-node runs need (complexity records)
export NCCL_NET_GDR_LEVEL=LOC
unset NCCL_IB_DISABLE NCCL_SOCKET_IFNAME

log_done() { echo "RUN $1 $2 exit=$3 $(date -u +%FT%TZ)"; }

# torch harness, one node: torch_1n MODE CONFIG REPEAT WORLD [extra args]
torch_1n() {
  local MODE=$1 CFG=$2 R=$3 WS=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  local PYP=$EXT; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$EXT
  timeout --kill-after=15s 420s srun -N1 -n1 -c 96 -w "$HEAD" bash -c \
    "source $VENV/bin/activate && cd $EXT && PYTHONPATH=$PYP torchrun --standalone --nproc-per-node=$WS \
     nnopp_ext_bench.py --mode $MODE --config-id $CFG --repeat-id $R --output-dir $OUT --node-count 1 $*" \
    > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  log_done "$CFG" "$R" $?
}

# torch harness, two nodes x 4 GPUs: torch_2n MODE CONFIG REPEAT [extra args]
torch_2n() {
  local MODE=$1 CFG=$2 R=$3; shift 3
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  local PYP=$EXT; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$EXT
  PORT=$((PORT + 1))
  timeout --kill-after=15s 480s srun -N2 -n2 --ntasks-per-node=1 -c 96 bash -c \
    "source $VENV/bin/activate && cd $EXT && PYTHONPATH=$PYP torchrun --nnodes 2 --nproc-per-node 4 \
     --node-rank \$SLURM_NODEID --rdzv_backend c10d --rdzv_endpoint $HEAD:$PORT --rdzv_id ${SLURM_JOB_ID}_${CFG}_${R} \
     nnopp_ext_bench.py --mode $MODE --config-id $CFG --repeat-id $R --output-dir $OUT --node-count 2 $*" \
    > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  log_done "$CFG" "$R" $?
}

# JAX harness, one process per GPU (ptxas and libdevice from the nvidia-cuda-nvcc-cu12 12.8 wheel in $W/cuda-nvcc): jax_run CONFIG REPEAT NODES WORLD [extra args]
jax_run() {
  local CFG=$1 R=$2 NN=$3 WS=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  PORT=$((PORT + 1))
  local PER=$((WS / NN))
  timeout --kill-after=15s 480s srun -N"$NN" -n"$WS" --ntasks-per-node="$PER" -c 24 bash -c \
    "source $VENV/bin/activate && cd $EXT && export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID \
     JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PATH=$W/cuda-nvcc/nvidia/cuda_nvcc/bin:\$PATH XLA_FLAGS=--xla_gpu_cuda_data_dir=$W/cuda-nvcc/nvidia/cuda_nvcc LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib \
     PYTHONPATH=$JAX_OVERLAY:$EXT && python nnopp_jax_bench.py --config-id $CFG --repeat-id $R --output-dir $OUT \
     --node-count $NN --coordinator $HEAD:$PORT $*" \
    > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  log_done "$CFG" "$R" $?
}

# microbatched DeepSpeed pipeline (gcc 13 so DeepSpeed can JIT-build fused Adam, as in the archived ladder): pp_run CONFIG REPEAT NODES STAGES [extra args]
pp_run() {
  local CFG=$1 R=$2 NN=$3 ST=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  PORT=$((PORT + 1))
  local PER=$((ST / NN))
  if [ "$NN" = 1 ]; then
    timeout --kill-after=15s 420s srun -N1 -n1 -c 96 -w "$HEAD" bash -c \
      "source /etc/profile >/dev/null 2>&1; module load gcc/13.2.0 >/dev/null 2>&1; source $VENV/bin/activate && cd $EXT && torchrun --standalone --nproc-per-node=$ST ds_pp_power_bench.py \
       --stages $ST --node-count 1 --out-dir $OUT $*" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  else
    timeout --kill-after=15s 480s srun -N"$NN" -n"$NN" --ntasks-per-node=1 -c 96 bash -c \
      "source /etc/profile >/dev/null 2>&1; module load gcc/13.2.0 >/dev/null 2>&1; source $VENV/bin/activate && cd $EXT && torchrun --nnodes $NN --nproc-per-node $PER --node-rank \$SLURM_NODEID \
       --rdzv_backend c10d --rdzv_endpoint $HEAD:$PORT --rdzv_id ${SLURM_JOB_ID}_${CFG}_${R} ds_pp_power_bench.py \
       --stages $ST --node-count $NN --out-dir $OUT $*" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  fi
  log_done "$CFG" "$R" $?
}


# One-time addition (2026-10-21): data-parallel runs with whole-run timing at 1 and 4 GPUs (3 runs each), executed on
# the first node of the queued pipeline job 3623572 before its own runs, so they need no separate allocation.
if [ "${SLURM_JOB_ID:-}" = 3623572 ]; then
  for R in r01 r02 r03; do for K in 1 4; do torch_1n ddp ext_ddp_1node_scale_$K $R $K; done; done
fi
