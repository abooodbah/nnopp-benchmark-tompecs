"""Observed operational evidence per solution (CPU: loky, threading, dask, ray; GPU: DDP, FSDP2, Megatron Core,
JAX, TP, PP). Facts only, no scores. Read-only over both archives.

GPU inputs:
  analysis/_fragments/gpu_support_states.json (written by gpu_support_states.py; its source files and sha256 are
      carried into this script's manifest) for per-solution outcome and failure-stage counts.
  BenchGuard slurm/p8_{fsdp2,megatron,jax}.sbatch, slurm/p8_harness.py (function spans via ast),
      slurm/p8_{jax,megatron}_requirements.lock (pinned packages),
      evaluation/p9_generated/h9_5_live_evidence/cases/*/source_capsule.json (framework-specific environment),
      evaluation/p8_runtime_linker_correction.json, p8_runtime_launcher_correction.json, p8_terminal_acceptance.json,
      03-experiment-design/p9-e0-host-staged-correction-addendum.md (failed attempt 3401011),
      review_bundle .../rebuild/h100/h100_anchor_bench.py, ds_pp_bench.py, tools/task207_mature_stack_anchor_bench.py,
      lonestar6/scripts/p10_ls6_workload.py (line counts),
      RENTED runs/pp_*/repeats/*/pp_schedule.json + resolved_deepspeed_config.json (PP schedule drift).
CPU inputs (ORIG = CPU study root):
  ORIG/src/benchmark_harness.py (Backend class branch lines via ast), ORIG/requirements-tacc-cpu.txt (pins),
  ORIG/configs/budget_ledger.json + failed session JSONs under the ledger campaign directories.

Usage: python -I complexity_evidence.py   (run gpu_support_states.py first)
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (ANALYSIS, CPU_ROOT, FRAGMENTS, RENTED, SNAP_BU, Sources, bg, cpu,  # noqa: E402
                     write_csv, write_fragment)

src = Sources()


def nonblank_lines(text):
    return sum(1 for line in text.splitlines() if line.strip() and not line.strip().startswith("#"))


def fn_spans(path, prefixes):
    tree = ast.parse(src.text(path))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(prefixes):
            out[node.name] = node.end_lineno - node.lineno + 1
    return out


def lock_packages(path):
    return [m.group(1) for line in src.text(path).splitlines()
            if (m := re.match(r"^([A-Za-z0-9_.\-]+)==", line.strip()))]


# ------------------------------------------------------------------ GPU
def gpu_rows():
    frag_path = os.path.join(FRAGMENTS, "gpu_support_states.json")
    with open(frag_path, encoding="utf-8") as fh:
        sup = json.load(fh)
    for s in sup["sources"]:
        src.files.setdefault(s["path"], s["sha256"])
    detail = sup["detail"]

    def outcomes(fw_match):
        c = Counter()
        for r in detail:
            if r.get("framework", "").split(" (")[0] in fw_match:
                c[(r["platform"], r["outcome_status"])] += r["count"]
        return {f"{p}: {o}": n for (p, o), n in sorted(c.items())}

    def failures(fw_match):
        c = Counter()
        for r in detail:
            if r.get("framework", "").split(" (")[0] in fw_match and str(r["outcome_status"]).startswith("failed"):
                c[f"{r['platform']} {r['outcome_status']} ({r['config_id']})"] += r["count"]
        return dict(c)

    rows = []
    # code size
    h100 = bg(SNAP_BU + "/rebuild/h100/h100_anchor_bench.py")
    dspp = bg(SNAP_BU + "/rebuild/h100/ds_pp_bench.py")
    t207 = bg(SNAP_BU + "/tools/task207_mature_stack_anchor_bench.py")
    ls6 = bg("lonestar6/scripts/p10_ls6_workload.py")
    p8h = bg("slurm/p8_harness.py")
    anchor_spans = fn_spans(h100, ("run_",))
    p8_spans = fn_spans(p8h, ("run_", "_megatron", "_jax", "_fsdp"))
    lines = {k: nonblank_lines(src.text(p)) for k, p in
             (("h100_anchor_bench.py", h100), ("ds_pp_bench.py", dspp), ("task207_mature_stack_anchor_bench.py", t207),
              ("p10_ls6_workload.py", ls6), ("p8_harness.py", p8h))}
    sb = {fw: nonblank_lines(src.text(bg(f"slurm/p8_{fw}.sbatch"))) for fw in ("fsdp2", "megatron", "jax")}
    jax_lock = lock_packages(bg("slurm/p8_jax_requirements.lock"))
    meg_lock = lock_packages(bg("slurm/p8_megatron_requirements.lock"))

    # framework-specific env in P9 source capsules
    base = bg("evaluation/p9_generated/h9_5_live_evidence/cases")
    fw_env = defaultdict(set)
    for case in src.listdir(base):
        cap = src.json(os.path.join(base, case, "source_capsule.json"))
        env = cap["software"].get("nondefault_environment") or {}
        fw = case.split("-")[1]
        for k, v in env.items():
            if k.startswith(("NCCL_IB", "NCCL_NET", "JAX_", "XLA_")) or k == "LD_LIBRARY_PATH":
                fw_env[fw].add(f"{k}={v}")
    linker = src.json(bg("evaluation/p8_runtime_linker_correction.json"))
    launcher = src.json(bg("evaluation/p8_runtime_launcher_correction.json"))
    term = src.json(bg("evaluation/p8_terminal_acceptance.json"))
    addendum = src.text(bg("03-experiment-design/p9-e0-host-staged-correction-addendum.md"))
    jax_err = "IBV_WC_LOC_PROT_ERR(4)" in addendum
    hang = "remained in their first live collective" in addendum

    # rented PP schedule drift
    drift = Counter()
    rp = bg(RENTED + "/runs")
    for cfg in src.listdir(rp):
        if not cfg.startswith("pp_") or "pre_hybrid" in cfg:
            continue
        for rep in src.listdir(os.path.join(rp, cfg, "repeats")):
            d = os.path.join(rp, cfg, "repeats", rep)
            ps, ds = os.path.join(d, "pp_schedule.json"), os.path.join(d, "resolved_deepspeed_config.json")
            if src.exists(ps) and src.exists(ds):
                sched, conf = src.json(ps), src.json(ds)
                mb = sched.get("microbatch_count")
                ga = conf.get("gradient_accumulation_steps")
                drift["runs_checked"] += 1
                if mb is not None and ga is not None and mb != ga:
                    drift["planned_microbatches_ne_resolved_grad_accum"] += 1

    p8_note = (f"P8 capability attempts: final attempt ordinal {term['final_attempt']['attempt_ordinal']}, "
               f"{term['final_attempt']['scientific_sample_count']} scientific samples, exhausted; corrections: "
               f"linker ({linker['diagnosis']['failed_dependency']} not found: {linker['diagnosis']['cause']}) and launcher "
               f"({launcher['capability_c1_failure']['scheduler_diagnostic']})")
    common_p9 = "NCCL_IB_HCA==mlx5_0 + NCCL_NET_GDR_LEVEL=LOC (host-staged RDMA), required for all three adapters"

    def add(solution, interventions, failure_modes, launcher_note, deps, extra=None):
        # an intervention is one recorded nondefault configuration change or registered alternate path observed on a
        # completed run of this solution; items starting with "none" or "unsupported" are context, not counted
        counted = [i for i in interventions if not i.lower().startswith(("none", "unsupported", "context"))]
        r = dict(row_type="solution", family="GPU", solution=solution, configuration_interventions=interventions,
                 distinct_interventions=len(counted), failure_modes=failure_modes, launcher_code=launcher_note,
                 dependencies=deps)
        r.update(extra or {})
        rows.append(r)

    add("DDP", [
        "Stampede3 H100 2 nodes: host-staged RDMA (NCCL_IB_HCA==mlx5_0, NCCL_NET_GDR_LEVEL=LOC); default multi-rail and "
        "isolated NDR with GDR fail",
        "Stampede3 H100 2 nodes: TCP socket fallback (NCCL_IB_DISABLE=1) -> fallback_success",
        "Stampede3 H100 2 nodes: RoCE auto (NCCL_IB_GID_INDEX=auto) -> fallback_success (socket path)",
        "Stampede3 PVC: ZE_FLAT_DEVICE_HIERARCHY=FLAT + CCL_ZE_IPC_EXCHANGE=sockets recorded on every native run "
        "(labelled native_success; necessity for DDP not established)",
        "Stampede3 PVC: gloo host-staged gradient all-reduce fallback ladder",
        "none required on Rented H100 and Lonestar6"],
        dict(outcome_counts=outcomes({"DDP"}), failures=failures({"DDP"})),
        f"anchor harness {lines['h100_anchor_bench.py']} non-blank lines shared with TP/PP (run_ddp_or_tp "
        f"{anchor_spans.get('run_ddp_or_tp')} lines incl. TP branch); rented DeepSpeed harness "
        f"{lines['task207_mature_stack_anchor_bench.py']}; LS6 instrumented harness {lines['p10_ls6_workload.py']}",
        "base PyTorch only (rented adds DeepSpeed)")
    add("TP", [
        "Stampede3 H100 2 nodes: same host-staged RDMA change (ladder5gdr TP = success_with_required_changes)",
        "Stampede3 H100 2 nodes: RoCE auto -> fallback_success (ladder3roce TP)",
        "unsupported: Stampede3 PVC native XCCL TP at 2-8 tiles; the DRMFD IPC gate failed during measurement",
        "none required on Rented H100"],
        dict(outcome_counts=outcomes({"TP"}), failures=failures({"TP"})),
        "torch.distributed.tensor.parallel plan (ColwiseParallel fc1 / RowwiseParallel fc2) inside run_ddp_or_tp",
        "base PyTorch", dict(note="rented TP efficiency withdrawn (unique work not established); categorical only"))
    add("PP", [
        "unsupported: Stampede3 H100 and PVC torch.distributed.pipelining recorded unsupported_configuration",
        "Rented H100: PP repair between the pre-repair archive (failed_initialization) and the accepted wave "
        "(archive names pre_pp_repair, two_node_pp_port_collision, scale16_hang)",
        "Stampede3 H100: runtime substitution to a separate DeepSpeed PipelineModule harness (ds_pp_bench.py)",
        # October 2026 metered microbatched harness (ds_pp_power_bench.py), completed on Lonestar6 A100 (job 3525913)
        "DeepSpeed AdamW with torch_adam=True: the fused Adam extension does not compile against torch 2.11 with the "
        "system nvcc",
        "Lonestar6 A100: CUDA_HOME=/opt/apps/cuda/12.0, which DeepSpeed 0.19.4 requires at import on GPU nodes",
        "DeepSpeed 0.19.4 bf16: the causal-mask buffer stays float32 and the GPU attention kernel rejects it; mask cast "
        "to the activations' dtype"],
        dict(outcome_counts=outcomes({"PP"}), failures=failures({"PP"}), schedule_drift=dict(drift),
             lonestar6_oct2026=("6 of 6 runs completed after the two changes above; the two earlier attempts "
                                "(jobs 3525642, 3525803) failed at import (CUDA_HOME) and at the first step (mask dtype)")),
        f"run_pp {anchor_spans.get('run_pp')} lines; ds_pp_bench.py {lines['ds_pp_bench.py']} non-blank lines",
        "DeepSpeed for the working PP paths",
        dict(note="rented PP: planned pp_schedule microbatch_count differs from resolved gradient_accumulation_steps in "
                  f"{drift['planned_microbatches_ne_resolved_grad_accum']}/{drift['runs_checked']} accepted runs "
                  "(archived ladder never pipelined; AGENTS.md defect 1)"))
    for fw, key, lock, spans_prefix in (("FSDP2", "pytorch_fsdp2", [], ("run_fsdp2", "_fsdp")),
                                        ("Megatron Core", "megatron_core", meg_lock, ("run_megatron", "_megatron")),
                                        ("JAX", "jax_xla", jax_lock, ("run_jax", "_jax"))):
        span = {k: v for k, v in p8_spans.items() if k.startswith(spans_prefix)}
        sbk = {"FSDP2": "fsdp2", "Megatron Core": "megatron", "JAX": "jax"}[fw]
        add(fw, [common_p9, "LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib (P8 linker correction)"]
            + (["JAX_PLATFORMS=cuda, XLA_PYTHON_CLIENT_PREALLOCATE=false"] if fw == "JAX" else [])
            + ["P8 launcher correction: remove invalid step gres, bind accelerator by SLURM_LOCALID"],
            dict(outcome_counts=outcomes({fw}),
                 failed_attempt_3401011=("JAX lane: IBV_WC_LOC_PROT_ERR(4) on mlx5_0 after post_init" if fw == "JAX" and jax_err
                                         else "lane remained in first live collective until supervisor expiry" if hang else None),
                 p8=p8_note),
            f"sbatch {sb[sbk]} non-blank lines; harness functions {sum(span.values())} lines over {len(span)} functions "
            f"(BenchGuard-instrumented harness, not a minimal launcher)",
            (f"{len(lock)} pinned overlay packages: {', '.join(lock)}" if lock else "no overlay (base torch)"),
            dict(recorded_env=sorted(fw_env.get(key, []))))
    meta = dict(lines=lines, anchor_spans=anchor_spans, p8_spans=p8_spans, sbatch_lines=sb, jax_lock=jax_lock,
                megatron_lock=meg_lock, pp_drift=dict(drift))
    return rows, meta


# ------------------------------------------------------------------ CPU
def backend_branch_lines():
    path = cpu("src/benchmark_harness.py")
    text = src.text(path)
    tree = ast.parse(text)
    lines = text.splitlines()
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Backend"][0]
    count = Counter()

    def owner(test_src):
        t = test_src
        if "joblib_threading" in t and "joblib\"" not in t and "{" not in t:
            return ["threading"]
        if "joblib" in t or "parallel" in t:
            return ["loky", "threading"]
        if "dask" in t or "client" in t or "cluster" in t:
            return ["dask"]
        if "ray" in t:
            return ["ray"]
        if "serial" in t:
            return ["serial"]
        return []

    def visit_if(node):
        test_src = ast.get_source_segment(text, node.test) or ""
        own = owner(test_src)
        body_lines = node.body[-1].end_lineno - node.body[0].lineno + 1
        for o in own:
            count[o] += body_lines
        for orelse in node.orelse:
            if isinstance(orelse, ast.If):
                visit_if(orelse)

    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        ifs = [s for s in fn.body if isinstance(s, ast.If)]
        for s in ifs:
            visit_if(s)
        if fn.name == "map" and ifs:
            last = ifs[-1].end_lineno
            tail = [s for s in fn.body if s.lineno > last]
            if tail:
                count["ray"] += tail[-1].end_lineno - tail[0].lineno + 1  # fall-through branch is the Ray path
    ray_const = sum(1 for line in lines if line.startswith("RAY_"))
    return dict(count), ray_const


def cpu_rows():
    branch, ray_const = backend_branch_lines()
    pins = {m.group(1).lower(): m.group(2) for line in src.text(cpu("requirements-tacc-cpu.txt")).splitlines()
            if (m := re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip()))}
    ledger = src.json(cpu("configs/budget_ledger.json"))
    fails = []
    for j in ledger["jobs"]:
        if "job_id" not in j:
            continue
        for f in glob.glob(os.path.join(CPU_ROOT, "results", j["campaign"], "**", "*.json"), recursive=True):
            if "_batches" in f:
                continue
            try:
                r = src.json(f)
            except Exception:
                continue
            if isinstance(r, dict) and "supervisor" in r and r.get("status") != "ok":
                m = re.match(r"n(\d+)_k(\d+)_(.+)_(\d+)\.json$", os.path.basename(f))
                be = m.group(3) if m else "?"
                err = str(r.get("error") or "").strip().splitlines()
                fails.append(dict(campaign=j["campaign"], backend={"joblib": "loky", "joblib_threading": "threading"}.get(be, be),
                                  workers=int(m.group(4)) if m else None, error_last_line=err[-1][:200] if err else ""))
    claims = {}
    cite = lambda cid: (f"{cid} [{claims[cid]['status']}]: {claims[cid]['claim']}" if cid in claims  # noqa: E731
                        else f"{cid}: (claim not found)")
    # parallel amendment: non-ok records and the backend named in each run's own result.json spec
    audit = src.json(cpu("revision_r1/revision/parallel_recovery_20260928/analysis_20260929/SCIENTIFIC_AUDIT.json"))
    for ra in audit["record_audits"]:
        if ra.get("observed_status") == "ok":
            continue
        rp = ra["result_path"]
        rel = rp.split("Journal_Benchmarking_CPU_2026-09-25/", 1)[1] if "Journal_Benchmarking_CPU_2026-09-25/" in rp else None
        spec = src.json(cpu(rel))["spec"] if rel and src.exists(cpu(rel)) else {}
        be = spec.get("backend", "?")
        fails.append(dict(campaign="revision parallel amendment " + spec.get("stage", ""), backend=be,
                          workers=spec.get("workers_per_node"),
                          error_last_line=f"{ra['observed_status']} ({spec.get('experiment')} {spec.get('dataset')} "
                                          f"{spec.get('model')} N={spec.get('N')} K={spec.get('K')}, timeout_s={spec.get('timeout_s')})"))
    per_backend_fail = defaultdict(list)
    for f in fails:
        per_backend_fail[f["backend"]].append(f"{f['campaign']} P={f['workers']}: {f['error_last_line']}")
    rows = []
    spec = {
        "loky": dict(pins=["joblib"], interventions=[], revision=["N01", "O08", "C02"],
                     note="worker-state readiness check failed in both dense loky14 sessions (cause unproven, C02)"),
        "threading": dict(pins=["joblib"], interventions=[], revision=["N03", "F01", "F02", "F03"],
                          note="dense threading timeouts in the revision (parallel amendment and F3 pilot)"),
        "dask": dict(pins=["dask", "distributed"], interventions=[], revision=["N04"],
                     note="no recorded failure; dense dask accepted in the parallel amendment and F5"),
        "ray": dict(pins=["ray"], interventions=["shorter temporary directory for the Ray head (Unix socket path > 107 bytes), "
                                                 "fixed in revalid agents.py before F5"],
                    revision=["R5_03", "G07"],
                    note="G07 is a post-run worker-census failure after all placement sessions completed"),
    }
    for be, s in spec.items():
        rows.append(dict(row_type="solution", family="CPU", solution=be,
                         configuration_interventions=s["interventions"], distinct_interventions=len(s["interventions"]),
                         failure_modes=dict(failed_session_records=per_backend_fail.get(be, []),
                                            failed_session_record_count=len(per_backend_fail.get(be, [])),
                                            revision_claims=[cite(c) for c in s["revision"]]),
                         launcher_code=f"Backend class branch lines attributed to {be}: {branch.get(be, 0)}"
                                       + (f"; plus {ray_const} module-level RAY_ constant line(s)" if be == "ray" else ""),
                         dependencies=", ".join(f"{p}=={pins.get(p)}" for p in s["pins"]), note=s["note"]))
    shared = [cite(c) for c in ("N05",)]
    return rows, dict(branch_lines=branch, pins=pins, failed_sessions=fails, shared_claims=shared)


def main():
    g, gmeta = gpu_rows()
    c, cmeta = cpu_rows()
    rows = c + g
    rows.append(dict(row_type="note", family="CPU", solution="all backends",
                     failure_modes=dict(shared_import_stall=cmeta["shared_claims"]),
                     note="the 112-worker import stall (N05) was not attributed to one backend in the claim text"))
    write_csv(os.path.join(ANALYSIS, "complexity_evidence.csv"), rows,
              first=["row_type", "family", "solution", "distinct_interventions", "configuration_interventions",
                     "failure_modes", "launcher_code", "dependencies", "note"])
    write_fragment("complexity_evidence", dict(rows=rows, gpu_meta=gmeta, cpu_meta=cmeta), src)
    for r in rows:
        print(r["family"], r["solution"], r.get("distinct_interventions"), str(r.get("launcher_code"))[:150])


if __name__ == "__main__":
    main()
