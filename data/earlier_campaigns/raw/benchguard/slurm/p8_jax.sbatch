#!/bin/bash
#SBATCH -J bg-p8-jax
#SBATCH -o /scratch/08447/<user>/nnopp-h100/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 2
#SBATCH -n 8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH -t 00:30:00
#SBATCH --no-requeue

# Ceiling: two nodes x 0.5 hour x 4 SU/node-hour = 4 SUs.
# Terminal envelope: 10 serial launches x (140s outer + 10s kill grace)
# plus 300s setup/sealing reserve = 1,800s, exactly the allocation wall limit.
set -euo pipefail

P8_REVIEWED_SOURCE_ROOT=${BENCHGUARD_P8_SOURCE_ROOT:?}
P8_REVIEWED_SOURCE_MANIFEST=$P8_REVIEWED_SOURCE_ROOT/p8-stage-manifest.sha256
P8_REVIEWED_SOURCE_SHA256=${P8_STAGE_MANIFEST_SHA256:?}
[[ "$P8_REVIEWED_SOURCE_SHA256" =~ ^[0-9a-f]{64}$ ]]
[[ -d "$P8_REVIEWED_SOURCE_ROOT" && ! -L "$P8_REVIEWED_SOURCE_ROOT" ]]
[[ -f "$P8_REVIEWED_SOURCE_MANIFEST" && ! -L "$P8_REVIEWED_SOURCE_MANIFEST" && \
  $(stat -c %h "$P8_REVIEWED_SOURCE_MANIFEST") == 1 ]]
[[ $(sha256sum "$P8_REVIEWED_SOURCE_MANIFEST" | awk '{print $1}') == \
  "$P8_REVIEWED_SOURCE_SHA256" ]]
p8_inline_manifest_paths() {
  LC_ALL=C awk '
    {
      digest = substr($0, 1, 64)
      path = substr($0, 67)
      if (length($0) < 67 || length(digest) != 64 ||
          digest !~ /^[0-9a-f]+$/ || substr($0, 65, 2) != "  " ||
          path == "" || path ~ /^\// || path ~ /\\/ ||
          path ~ /[[:cntrl:]]/ || path ~ /^[[:space:]]/ ||
          path ~ /[[:space:]]$/ || path ~ /(^|\/)\.\.?($|\/)/ ||
          path ~ /\/\//) { exit 1 }
      if (NR > 1 && ("x" path) <= ("x" previous)) { exit 1 }
      previous = path
      print path
    }
    END { if (NR == 0) exit 1 }
  ' "$1"
}
p8_inline_manifest_paths "$P8_REVIEWED_SOURCE_MANIFEST" >/dev/null
cmp -s <(p8_inline_manifest_paths "$P8_REVIEWED_SOURCE_MANIFEST") \
  <(p8_inline_manifest_paths "$P8_REVIEWED_SOURCE_MANIFEST" | LC_ALL=C sort -u)
[[ -z $(find -P "$P8_REVIEWED_SOURCE_ROOT" -mindepth 1 \
  \( -type l -o \( ! -type d -a ! -type f \) \) -print -quit) ]]
[[ -z $(find -P "$P8_REVIEWED_SOURCE_ROOT" -type f -links +1 -print -quit) ]]
cmp -s <(p8_inline_manifest_paths "$P8_REVIEWED_SOURCE_MANIFEST") \
  <(cd "$P8_REVIEWED_SOURCE_ROOT" && find -P . -mindepth 1 -type f \
    ! -path './p8-stage-manifest.sha256' -printf '%P\n' | LC_ALL=C sort)
(cd "$P8_REVIEWED_SOURCE_ROOT" && \
  sha256sum --strict --quiet -c p8-stage-manifest.sha256)
source "${BENCHGUARD_P8_SOURCE_ROOT:?}/slurm/p8_job_common.sh"
p8_verify_source
p8_verify_base_environment "${P8_BASE_LOCK_SHA256:?}"
p8_verify_overlay "$P8_JAX_OVERLAY" "${P8_JAX_OVERLAY_SHA256:?}"
p8_use_jax_overlay
p8_source_artifacts "$P8_SOURCE_ROOT/slurm/p8_jax.sbatch"
LADDER=$P8_WORK_ROOT/p8/jax
mkdir -p "$LADDER"
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
BASE_PORT=$((20000 + 10#$SLURM_JOB_ID % 18000))
FRAMEWORK_VERSION=$("$SUPERVISOR_PYTHON" -c 'import jax; print(jax.__version__)')
RUNTIME_VERSION=$("$SUPERVISOR_PYTHON" -c 'import jaxlib; print(jaxlib.__version__)')
[[ "$FRAMEWORK_VERSION" == 0.11.0 ]]
[[ "$RUNTIME_VERSION" == 0.11.0 ]]
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NCCL_IB_HCA='=mlx5_0'
unset NCCL_IB_DISABLE NCCL_SOCKET_IFNAME NCCL_NET_GDR_LEVEL
SUPERVISOR_TIMEOUT_SECONDS=135
LAUNCH_TIMEOUT_SECONDS=140
KILL_GRACE_SECONDS=10
LAUNCH_COUNT=10
OVERHEAD_RESERVE_SECONDS=300
(( LAUNCH_COUNT * (LAUNCH_TIMEOUT_SECONDS + KILL_GRACE_SECONDS) + \
   OVERHEAD_RESERVE_SECONDS <= 1800 ))

LAUNCH_INDEX=0
for CONDITION in cube slab; do
  for INDEX in $(seq 1 5); do
    LAUNCH_INDEX=$((LAUNCH_INDEX + 1))
    REPEAT_ID=$(printf 'r%02d' "$INDEX")
    CONFIG_ID="p8_jax_mesh_$CONDITION"
    RUN_DIR=$LADDER/$CONFIG_ID/$REPEAT_ID
    mkdir -p "$RUN_DIR"
    "$SUPERVISOR_PYTHON" "$P8_SOURCE_ROOT/slurm/p8_prepare_request.py" \
      --output "$RUN_DIR/requested.json" \
      --config-id "$CONFIG_ID" \
      --repeat-id "$REPEAT_ID" \
      --mode jax_mesh \
      --nodes 2 \
      --world-size 8 \
      --condition "$CONDITION" \
      --framework-version "$FRAMEWORK_VERSION" \
      --runtime-version "$RUNTIME_VERSION" \
      --base-environment-lock-sha256 "$P8_BASE_LOCK_SHA256" \
      --environment-lock-sha256 "$P8_JAX_OVERLAY_SHA256"
    p8_rank_artifacts "$RUN_DIR" 8
    p8_heartbeat_artifacts "$RUN_DIR" 8
    PORT=$((BASE_PORT + LAUNCH_INDEX))
    COORDINATOR=$HEAD_NODE:$PORT
    "$SUPERVISOR_PYTHON" -m benchguard.p6_supervisor \
      --requested-config "$RUN_DIR/requested.json" \
      --run-dir "$RUN_DIR" \
      --timeout-seconds "$SUPERVISOR_TIMEOUT_SECONDS" \
      --post-run-manifest "$RUN_DIR/post_run_manifest.json" \
      --metric "$RUN_DIR/raw_metrics.json" \
      --rank-record-dir "$RUN_DIR/rank_records" \
      "${P8_SOURCE_ARTIFACT_ARGS[@]}" \
      "${P8_RANK_ARTIFACT_ARGS[@]}" \
      "${P8_HEARTBEAT_ARTIFACT_ARGS[@]}" \
      --artifact "$P8_BASE_LOCK" \
      --artifact "$P8_JAX_OVERLAY/p8-overlay-manifest.sha256" \
      --artifact "$RUN_DIR/framework_receipt.json" \
      --artifact "$RUN_DIR/hardware_inventory.json" \
      --artifact "$RUN_DIR/runtime_execution_receipt.json" \
      --runtime-sidecar "$RUN_DIR/runtime_sidecar.json" \
      --working-directory "$P8_SOURCE_ROOT" \
      --code-root "$P8_SOURCE_ROOT" \
      --environment-prefix JAX_ \
      --environment-prefix NCCL_ \
      --environment-prefix XLA_ \
      -- timeout --kill-after="${KILL_GRACE_SECONDS}s" \
        "${LAUNCH_TIMEOUT_SECONDS}s" \
        srun --nodes=2 --ntasks=8 --ntasks-per-node=4 \
        --kill-on-bad-exit=1 \
        "$P8_SOURCE_ROOT/slurm/p8_run_jax_task.sh" \
        "$SUPERVISOR_PYTHON" "$COORDINATOR" "$RUN_DIR" jax_mesh \
        "$CONFIG_ID" "$REPEAT_ID" 2
    p8_status_success "$RUN_DIR"
  done
done
