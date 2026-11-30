"""Outcome counts of the October 2026 multi-GPU runs (analysis/gpu_ext2610.csv), merged into Table V and coverage.

Every run with a throughput row completed (the extension harness writes a summary only for a completed run).
Classification:
- Megatron Core runs made before the optimizer hand-off was fixed (Stampede3 H100 and the first Lonestar6 ladder)
  completed but did not train: their final loss is bit-identical across scales and repeats (analysis/round7.json, loss audit). They count as "completed, did not train", which is neither native
  nor completed in the coverage shares.
- Lonestar6 reruns with NCCL_P2P_LEVEL=SYS (direct CUDA peer copies between the node's GPUs) measure one performance
  setting; the default-setting runs already ran, so the reruns are left out like the as-recorded lane.
- Runs with the socket path forced (NCCL_IB_DISABLE=1) completed on a fallback path.
- Stampede3 H100: other one-node runs are native; two-node runs used the host-staged RDMA settings (NCCL_IB_HCA,
  NCCL_NET_GDR_LEVEL in runs_2026-10/stampede3/ext_common.sh), so they are native after a site change.
- Lonestar6 A100: data parallelism, FSDP2, Megatron Core (fixed), JAX and tensor parallelism ran with default settings
  (native); pipeline parallelism needed CUDA_HOME for DeepSpeed (runs_2026-10/lonestar6/ls6_common.sh), so it is
  native after a site change.
- The "as recorded" Megatron lane re-runs the defect on purpose to measure its bias, so it is left out.
- Failed attempts with a failure report (for example the W-xl data-parallel attempt that ran out of memory) count as
  failed, read from runs_2026-10/results.
Only multi-GPU runs count, as in Table V: single-GPU rungs (scale 1) are left out.
"""
import csv
import json
from pathlib import Path

NATIVE, SITE = "native", "native after site configuration change"
FALLBACK, FAILED, NOTRAIN = "fallback path", "failed", "completed, did not train"
PLATFORM = {"stampede3": "Stampede3 H100", "lonestar6": "Lonestar6 A100"}
NOTRAIN_LANES = {"Stampede3 H100 Megatron Core", "Lonestar6 A100 Megatron Core"}
# the as-recorded lane re-runs the Megatron defect on purpose, to measure its bias; it is not an attempt at the solution
SKIP_LANES = {"Lonestar6 A100 Megatron Core (as recorded)"}
# failed attempts recorded by the harness (failure_report.json): config prefix -> (method, cluster)
FAILED_CONFIGS = {"ext_xl_ddp_ls6_3": ("DDP", "lonestar6")}


def oct2026_outcomes(analysis_dir):
    path = Path(analysis_dir) / "gpu_ext2610.csv"
    out = {}
    if not path.exists():
        return out

    def add(m, cl, state, n):
        st = out.setdefault((m, PLATFORM[cl]), {})
        st[state] = st.get(state, 0) + n

    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["row_type"] != "throughput" or float(r["scale"]) <= 1:
                continue
            cl, m, lane = r["cluster"], r["method"], r["lane"]
            nodes, n = int(float(r["nodes"])), int(float(r["n_runs"]))
            if lane in SKIP_LANES or "P2P)" in lane:
                continue
            if lane in NOTRAIN_LANES:
                state = NOTRAIN
            elif "(socket)" in lane:
                state = FALLBACK
            elif cl == "stampede3":
                state = NATIVE if nodes == 1 else SITE
            else:
                state = SITE if m == "PP" else NATIVE
            add(m, cl, state, n)
    results = Path(analysis_dir).parent / "runs_2026-10"
    for cfg, (m, cl) in FAILED_CONFIGS.items():
        d = results / cl / cfg
        if d.is_dir():
            n = sum(1 for rep in d.iterdir() if (rep / "failure_report.json").exists())
            if n:
                add(m, cl, FAILED, n)
    # pipeline attempts on Lonestar6 that failed before any timed step (jobs 3525642 and 3525803: DeepSpeed needed
    # CUDA_HOME, then the bf16 mask cast); their folders were kept as _failed_<job>_stages<n>
    lp = results / "lonestar6"
    if lp.is_dir():
        n = sum(1 for d in lp.iterdir() if d.is_dir() and d.name.startswith("_failed_") and "stages" in d.name)
        if n:
            add("PP", "lonestar6", FAILED, n)
    return out


def merge(archived, extra):
    """Add the October counts to a platform's archived outcome counts."""
    st = dict(archived or {})
    for k, v in (extra or {}).items():
        st[k] = st.get(k, 0) + v
    return st
