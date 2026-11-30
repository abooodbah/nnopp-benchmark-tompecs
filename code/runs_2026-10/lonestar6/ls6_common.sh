#!/bin/bash
# Shared launch functions for the October 2026 NNoPP extension runs on Lonestar6 A100 (derived from ext_common.sh).
# Every launch has its own timeout and is skipped when its summary already exists, so a requeue resumes.
W=/scratch/08447/<user>/nnopp-ext-ls6
EXT=$W/ext
LAD=$EXT/results
VENV=$W/venv
MEG_OVERLAY=$W/megatron-overlay
JAX_OVERLAY=$W/jax-overlay
mkdir -p "$LAD"
# DeepSpeed checks the CUDA toolkit major version at import on GPU nodes; point it at the system CUDA 12 without
# loading the module, so torch keeps its own CUDA 12.8 libraries (no ops are compiled: the harness uses torch AdamW)
export CUDA_HOME=/opt/apps/cuda/12.0
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
PORT=$((21000 + SLURM_JOB_ID % 17000))
GPN=3   # A100 GPUs per Lonestar6 node; default NCCL over InfiniBand, as in the P10 ladder

unset NCCL_IB_DISABLE NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_NET_GDR_LEVEL

log_done() { echo "RUN $1 $2 exit=$3 $(date -u +%FT%TZ)"; }

# torch harness, one node: torch_1n MODE CONFIG REPEAT WORLD [extra args]
torch_1n() {
  local MODE=$1 CFG=$2 R=$3 WS=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  local PYP=$EXT; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$EXT
  timeout --kill-after=15s ${TMO:-420}s srun --overlap -N1 -n1 -c 126 -w "$HEAD" bash -c \
    "source $VENV/bin/activate && cd $EXT && PYTHONPATH=$PYP torchrun --standalone --nproc-per-node=$WS \
     ${HARNESS:-nnopp_ext_bench.py} --mode $MODE --config-id $CFG --repeat-id $R --output-dir $OUT --node-count 1 $*" \
    > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  log_done "$CFG" "$R" $?
}

# torch harness, two nodes x 4 GPUs: torch_2n MODE CONFIG REPEAT [extra args]
torch_mn() {  # torch harness on NNODES_RUN nodes x 3 GPUs: torch_mn MODE CONFIG REPEAT NODES [extra args]
  local MODE=$1 CFG=$2 R=$3; NNODES_RUN=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  local PYP=$EXT; [ "$MODE" = megatron ] && PYP=$MEG_OVERLAY:$EXT
  PORT=$((PORT + 1))
  timeout --kill-after=15s ${TMO:-480}s srun --overlap -N$NNODES_RUN -n$NNODES_RUN --ntasks-per-node=1 -c 126 bash -c \
    "source $VENV/bin/activate && cd $EXT && PYTHONPATH=$PYP torchrun --nnodes $NNODES_RUN --nproc-per-node $GPN \
     --node-rank \$SLURM_NODEID --rdzv_backend c10d --rdzv_endpoint $HEAD:$PORT --rdzv_id ${SLURM_JOB_ID}_${CFG}_${R} \
     ${HARNESS:-nnopp_ext_bench.py} --mode $MODE --config-id $CFG --repeat-id $R --output-dir $OUT --node-count $NNODES_RUN $*" \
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
  timeout --kill-after=15s 480s srun -N"$NN" -n"$WS" --ntasks-per-node="$PER" -c 42 bash -c \
    "source $VENV/bin/activate && cd $EXT && export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID \
     JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false PATH=$W/cuda-nvcc/nvidia/cuda_nvcc/bin:\$PATH XLA_FLAGS=--xla_gpu_cuda_data_dir=$W/cuda-nvcc/nvidia/cuda_nvcc LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib \
     PYTHONPATH=$JAX_OVERLAY:$EXT && python nnopp_jax_bench.py --config-id $CFG --repeat-id $R --output-dir $OUT \
     --node-count $NN --coordinator $HEAD:$PORT $*" \
    > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  log_done "$CFG" "$R" $?
}

# microbatched DeepSpeed pipeline: pp_run CONFIG REPEAT NODES STAGES [extra args]
pp_run() {
  local CFG=$1 R=$2 NN=$3 ST=$4; shift 4
  local OUT=$LAD/$CFG/$R
  [ -f "$OUT/summary_metrics.json" ] && return 0
  mkdir -p "$OUT"
  PORT=$((PORT + 1))
  local PER=$((ST / NN))
  if [ "$NN" = 1 ]; then
    timeout --kill-after=15s ${TMO:-420}s srun --overlap -N1 -n1 -c 126 -w "$HEAD" bash -c \
      "source $VENV/bin/activate && cd $EXT && torchrun --standalone --nproc-per-node=$ST ds_pp_power_bench.py \
       --stages $ST --node-count 1 --out-dir $OUT $*" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  else
    timeout --kill-after=15s 480s srun -N"$NN" -n"$NN" --ntasks-per-node=1 -c 126 bash -c \
      "source $VENV/bin/activate && cd $EXT && torchrun --nnodes $NN --nproc-per-node $PER --node-rank \$SLURM_NODEID \
       --rdzv_backend c10d --rdzv_endpoint $HEAD:$PORT --rdzv_id ${SLURM_JOB_ID}_${CFG}_${R} ds_pp_power_bench.py \
       --stages $ST --node-count $NN --out-dir $OUT $*" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
  fi
  log_done "$CFG" "$R" $?
}
