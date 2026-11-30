#!/bin/bash
#SBATCH -J bg-p8-megatron
#SBATCH -o /scratch/08447/<user>/nnopp-h100/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-h100/%x.%j.err
#SBATCH -A <account>
#SBATCH -p h100
#SBATCH -N 2
#SBATCH -n 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH -t 00:30:00
#SBATCH --no-requeue

# Ceiling: two nodes x 0.5 hour x 4 SU/node-hour = 4 SUs.
# Timeout envelope: 15 launches x (95s outer + 15s kill grace) = 1,650s,
# leaving 150s for allocation-level setup and per-launch evidence sealing.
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
p8_verify_overlay "$P8_MEGATRON_OVERLAY" "${P8_MEGATRON_OVERLAY_SHA256:?}"
p8_use_megatron_overlay
p8_source_artifacts "$P8_SOURCE_ROOT/slurm/p8_megatron.sbatch"
LADDER=$P8_WORK_ROOT/p8/megatron
mkdir -p "$LADDER"
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
BASE_PORT=$((20000 + 10#$SLURM_JOB_ID % 17000))
FRAMEWORK_VERSION=$("$SUPERVISOR_PYTHON" -c \
  'import importlib.metadata; print(importlib.metadata.version("megatron-core"))')
RUNTIME_VERSION=$("$SUPERVISOR_PYTHON" -c 'import torch; print(torch.__version__)')
[[ "$FRAMEWORK_VERSION" == 0.18.2 ]]
[[ "$RUNTIME_VERSION" == 2.11.0+cu128 ]]
export NCCL_IB_HCA='=mlx5_0'
unset NCCL_IB_DISABLE NCCL_SOCKET_IFNAME NCCL_NET_GDR_LEVEL

LAUNCH_INDEX=0
for MODE in megatron_dense megatron_moe; do
  if [[ "$MODE" == megatron_dense ]]; then
    CONDITIONS=(none)
  else
    CONDITIONS=(balanced skew)
  fi
  for CONDITION in "${CONDITIONS[@]}"; do
    for INDEX in $(seq 1 5); do
      LAUNCH_INDEX=$((LAUNCH_INDEX + 1))
      REPEAT_ID=$(printf 'r%02d' "$INDEX")
      if [[ "$CONDITION" == none ]]; then
        CONFIG_ID=p8_megatron_dense
        CONDITION_ARGS=()
      else
        CONFIG_ID="p8_megatron_moe_$CONDITION"
        CONDITION_ARGS=(--condition "$CONDITION")
      fi
      RUN_DIR=$LADDER/$CONFIG_ID/$REPEAT_ID
      mkdir -p "$RUN_DIR"
      "$SUPERVISOR_PYTHON" "$P8_SOURCE_ROOT/slurm/p8_prepare_request.py" \
        --output "$RUN_DIR/requested.json" \
        --config-id "$CONFIG_ID" \
        --repeat-id "$REPEAT_ID" \
        --mode "$MODE" \
        --nodes 2 \
        --world-size 8 \
        --framework-version "$FRAMEWORK_VERSION" \
        --runtime-version "$RUNTIME_VERSION" \
        --base-environment-lock-sha256 "$P8_BASE_LOCK_SHA256" \
        --environment-lock-sha256 "$P8_MEGATRON_OVERLAY_SHA256" \
        "${CONDITION_ARGS[@]}"
      p8_rank_artifacts "$RUN_DIR" 8
      p8_heartbeat_artifacts "$RUN_DIR" 8
      PORT=$((BASE_PORT + LAUNCH_INDEX))
      "$SUPERVISOR_PYTHON" -m benchguard.p6_supervisor \
        --requested-config "$RUN_DIR/requested.json" \
        --run-dir "$RUN_DIR" \
        --timeout-seconds 90 \
        --post-run-manifest "$RUN_DIR/post_run_manifest.json" \
        --metric "$RUN_DIR/raw_metrics.json" \
        --rank-record-dir "$RUN_DIR/rank_records" \
        "${P8_SOURCE_ARTIFACT_ARGS[@]}" \
        "${P8_RANK_ARTIFACT_ARGS[@]}" \
        "${P8_HEARTBEAT_ARTIFACT_ARGS[@]}" \
        --artifact "$P8_BASE_LOCK" \
        --artifact "$P8_MEGATRON_OVERLAY/p8-overlay-manifest.sha256" \
        --artifact "$RUN_DIR/framework_receipt.json" \
        --artifact "$RUN_DIR/hardware_inventory.json" \
        --artifact "$RUN_DIR/runtime_execution_receipt.json" \
        --runtime-sidecar "$RUN_DIR/runtime_sidecar.json" \
        --working-directory "$P8_SOURCE_ROOT" \
        --code-root "$P8_SOURCE_ROOT" \
        --environment-prefix NCCL_ \
        --environment-prefix TORCH_ \
        -- timeout --kill-after=15s 95s \
          srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 \
          "$P8_SOURCE_ROOT/slurm/p8_run_torch_node.sh" \
          "$SUPERVISOR_PYTHON" 4 2 "$HEAD_NODE" "$PORT" "$RUN_DIR" \
          "$MODE" "$CONFIG_ID" "$REPEAT_ID" 2
      p8_status_success "$RUN_DIR"
    done
  done
done
