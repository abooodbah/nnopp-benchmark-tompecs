#!/usr/bin/env python3
"""Harness of the 2026-11-19 runs: nnopp_ext_bench.py with per-step logging.

Same models, methods, precision, optimizer, seeds and synthetic batches as nnopp_ext_bench.py (W-large / W-xl via
NNOPP_SIZE). Added: every step timed and logged (warm-up included) with its loss; ns host-clock stamps of the session,
warm-up, steady-state and end, each steady-state stamp after torch.cuda.synchronize() and a barrier; peak allocated and
reserved memory over every rank; one row per run in run_summary.csv and one steps_<run_id>.csv. GPU power is logged at
10 Hz by the launching script (power_log.py), started before this process and stopped after it exits, so this harness
does not sample power itself.

Status codes as in the paper's support table: N native (default settings), C native after a site change
(NCCL_P2P_LEVEL set), U unsupported (the configuration was rejected; here: CUDA out of memory), X failed (other
error). F (fallback path) does not arise in this harness. Whether the loss fell is left to the analysis (loss_first,
loss_last and the per-step losses).
"""
import time

T_SESSION_START = time.time_ns()  # before torch is imported: the process start as seen by the harness

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h100_anchor_bench import TinyTransformerLM, cuda_inventory, loss_fn, synthetic_batch  # noqa: E402

SUMMARY_COLS = ["run_id", "round", "model", "method", "gpus", "nccl_p2p_level", "status", "t_session_start",
                "t_warmup_start", "t_steady_start", "t_steady_end", "t_session_end", "tokens_steady", "loss_first",
                "loss_last", "peak_mem_alloc_gib", "peak_mem_res_gib",
                # further additions for the analysis
                "warmup_steps", "measured_steps", "tokens_per_step", "steady_s", "steady_tok_s", "failure_class",
                "job_id", "host"]


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fsdp2", "megatron", "tp", "ddp"], required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--round", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--summary-csv", required=True)
    p.add_argument("--steps-csv", required=True)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measured-steps", type=int, default=150)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    # follow-up options (2026-11-19 evening); the defaults reproduce the main runs exactly
    p.add_argument("--loss-readback", choices=["step", "end"], default="step",
                   help="step: read the loss back (.item()) after every step, as in the main runs; end: only after the "
                        "last step, as in the October harness. Every step is still followed by torch.cuda.synchronize.")
    p.add_argument("--profile-last", type=int, default=0,
                   help="record GPU kernels of the last N measured steps with torch.profiler (0: off)")
    return p.parse_args()


def kernel_split(trace_path, n_steps):
    """Busy time of NCCL kernels and of all other GPU work (kernels, memcpy, memset) in a chrome trace, as unions of
    intervals, and their overlap. Returns seconds per profiled step."""
    import gzip
    ev = json.load(open(trace_path)).get("traceEvents", [])
    comm, other = [], []
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        iv = (float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)))
        (comm if "nccl" in e.get("name", "").lower() else other).append(iv)

    def union(ivs):
        ivs = sorted(ivs)
        out = []
        for a, b in ivs:
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    def length(u):
        return sum(b - a for a, b in u)

    uc, uo = union(comm), union(other)
    i = j = 0
    ov = 0.0
    while i < len(uc) and j < len(uo):
        a, b = max(uc[i][0], uo[j][0]), min(uc[i][1], uo[j][1])
        if b > a:
            ov += b - a
        if uc[i][1] < uo[j][1]:
            i += 1
        else:
            j += 1
    allu = union(comm + other)
    span = (allu[-1][1] - allu[0][0]) if allu else 0.0
    with open(trace_path, "rb") as fi, gzip.open(trace_path + ".gz", "wb") as fo:
        fo.write(fi.read())
    os.remove(trace_path)
    us = 1e6 * n_steps
    return {"profiled_steps": n_steps, "n_comm_kernels": len(comm), "n_other_gpu_ops": len(other),
            "gpu_span_s": span / us, "comm_busy_s": length(uc) / us, "other_busy_s": length(uo) / us,
            "overlap_s": ov / us, "comm_exposed_s": (length(uc) - ov) / us, "gpu_idle_s": (span - length(allu)) / us}


V, H, L, NH, MLP, SEQ = 8192, 512, 6, 8, 4, 1024
SIZE = os.environ.get("NNOPP_SIZE", "small")
if SIZE == "large":
    H, L, NH = 1536, 24, 24
elif SIZE == "xl":
    H, L, NH = 2560, 32, 40


def build_fsdp2(device):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    model = TinyTransformerLM(V, H, L, NH, MLP).to(device)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model, "torch.distributed.fsdp.fully_shard (FSDP2), bf16 params, fp32 reduce"


def build_tp(device, world):
    model = TinyTransformerLM(V, H, L, NH, MLP).to(device)
    if world == 1:
        return model, "single_device"
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
    mesh = init_device_mesh("cuda", (world,))
    plan = {}
    for i in range(L):
        plan[f"blocks.{i}.fc1"] = ColwiseParallel()
        plan[f"blocks.{i}.fc2"] = RowwiseParallel()
    return parallelize_module(model, device_mesh=mesh, parallelize_plan=plan), "torch.distributed.tensor.parallel"


def build_ddp(device, world):
    model = TinyTransformerLM(V, H, L, NH, MLP).to(device)
    if world == 1:
        return model, "single_device"
    from torch.nn.parallel import DistributedDataParallel as DDP
    return DDP(model, device_ids=[device.index]), "torch_ddp"


def build_megatron(seed):
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.distributed import DistributedDataParallel as MDDP
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.transformer_config import TransformerConfig
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    tensor_parallel.model_parallel_cuda_manual_seed(seed)
    cfg = TransformerConfig(num_layers=L, hidden_size=H, num_attention_heads=NH, ffn_hidden_size=H * MLP,
                            use_cpu_initialization=False, bf16=True, params_dtype=torch.float32,
                            hidden_dropout=0.0, attention_dropout=0.0)
    model = GPTModel(config=cfg, transformer_layer_spec=get_gpt_layer_local_spec(), vocab_size=V,
                     max_sequence_length=SEQ, position_embedding_type="learned_absolute").cuda()
    model = MDDP(config=cfg, ddp_config=DistributedDataParallelConfig(), module=model)
    import megatron.core
    return model, f"megatron.core {megatron.core.__version__} GPTModel (local spec) + megatron DistributedDataParallel"


def sync_barrier(device):
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.synchronize(device)


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    started = utc_now()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + rank)
    nccl = os.environ.get("NCCL_P2P_LEVEL", "default") or "default"
    status, failure, detail, fclass = "completed", None, None, ""
    steps = []  # (idx, is_warmup, t_start_ns, t_end_ns, loss)
    stamps = {}
    global_batch = args.micro_batch_size * world
    per_rank_batch = global_batch if args.mode == "tp" else args.micro_batch_size
    n_params = None
    try:
        if args.mode == "fsdp2":
            model, detail = build_fsdp2(device)
        elif args.mode == "tp":
            model, detail = build_tp(device, world)
        elif args.mode == "ddp":
            model, detail = build_ddp(device, world)
        else:
            model, detail = build_megatron(args.seed)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        pos = torch.arange(SEQ, device=device).unsqueeze(0).expand(per_rank_batch, SEQ)

        def step():
            x, y = synthetic_batch(per_rank_batch, SEQ, V, device, gen)
            if args.mode == "megatron":
                model.zero_grad_buffer()
                opt.zero_grad(set_to_none=False)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, position_ids=pos, attention_mask=None, labels=y).float().mean()
                loss.backward()
                model.finish_grad_sync()
                for p in model.parameters():
                    if p.requires_grad and getattr(p, "main_grad", None) is not None:
                        p.grad = p.main_grad
            else:
                opt.zero_grad(set_to_none=True)
                if args.mode == "fsdp2":
                    loss = loss_fn(model(x), y, V)
                else:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = loss_fn(model(x), y, V)
                loss.backward()
            opt.step()
            return loss

        last = args.warmup_steps + args.measured_steps - 1

        def timed(i, warm):
            t0 = time.time_ns()
            loss = step()
            torch.cuda.synchronize(device)
            t1 = time.time_ns()
            if args.loss_readback == "step" or i == last:
                steps.append((i, int(warm), t0, t1, float(loss.detach().item())))
            else:
                steps.append((i, int(warm), t0, t1, None))

        sync_barrier(device)
        stamps["t_warmup_start"] = time.time_ns()
        for i in range(args.warmup_steps):
            timed(i, True)
        sync_barrier(device)
        stamps["t_steady_start"] = time.time_ns()
        prof, p_first = None, last - args.profile_last + 1
        for i in range(args.warmup_steps, args.warmup_steps + args.measured_steps):
            if args.profile_last > 0 and i == p_first:
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
                prof.__enter__()
            timed(i, False)
        sync_barrier(device)
        stamps["t_steady_end"] = time.time_ns()
        if prof is not None:
            try:  # the profile is corroboration only: a failure here must not fail the run
                prof.__exit__(None, None, None)
                tp_ = str(out / f"trace_rank{rank}.json")
                prof.export_chrome_trace(tp_)
                split = kernel_split(tp_, args.profile_last)
                split["rank"] = rank
                split["profiled_steps_wall_s"] = (sum((s[3] - s[2]) for s in steps[-args.profile_last:]) / 1e9
                                                  / args.profile_last)
                (out / f"kernel_split_rank{rank}.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
            except Exception:  # noqa: BLE001
                (out / f"profile_error_rank{rank}.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        status = "failed"
        fclass = "cuda_out_of_memory" if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e) \
            else type(e).__name__
        failure = {"failure_class": fclass, "traceback": traceback.format_exc()}
    mine = {"rank": rank, "status": status, "failure_class": fclass,
            "alloc": torch.cuda.max_memory_allocated(device), "res": torch.cuda.max_memory_reserved(device)}
    gathered = [None] * world
    try:
        dist.all_gather_object(gathered, mine)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        gathered = [mine]
    t_end = time.time_ns()
    if rank != 0:
        return 0 if status == "completed" else 3
    gathered = [g for g in gathered if g]
    classes = sorted({g["failure_class"] for g in gathered if g["status"] != "completed"})
    if classes:
        status = "failed"
        fclass = ";".join(classes)
    if status == "completed":
        code = "N" if nccl == "default" else "C"
    else:
        code = "U" if "cuda_out_of_memory" in fclass else "X"
    meas = [s for s in steps if not s[1]]
    tok_step = global_batch * SEQ
    steady_s = (stamps["t_steady_end"] - stamps["t_steady_start"]) / 1e9 if "t_steady_end" in stamps else None
    row = {
        "run_id": args.run_id, "round": args.round, "model": f"W-{SIZE}", "method": args.mode, "gpus": world,
        "nccl_p2p_level": nccl, "status": code, "t_session_start": T_SESSION_START,
        "t_warmup_start": stamps.get("t_warmup_start", ""), "t_steady_start": stamps.get("t_steady_start", ""),
        "t_steady_end": stamps.get("t_steady_end", ""), "t_session_end": t_end,
        "tokens_steady": tok_step * len(meas) if steady_s else "",
        "loss_first": steps[0][4] if steps else "", "loss_last": steps[-1][4] if steps else "",
        "peak_mem_alloc_gib": max(g["alloc"] for g in gathered) / 2**30,
        "peak_mem_res_gib": max(g["res"] for g in gathered) / 2**30,
        "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps, "tokens_per_step": tok_step,
        "steady_s": steady_s if steady_s else "", "steady_tok_s": tok_step * len(meas) / steady_s if steady_s else "",
        "failure_class": fclass, "job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(),
    }
    sp = Path(args.steps_csv)
    sp.parent.mkdir(parents=True, exist_ok=True)
    with open(sp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step_idx", "is_warmup", "t_start_ns", "t_end_ns", "step_ms", "loss"])
        for i, warm, t0, t1, lo in steps:
            w.writerow([i, warm, t0, t1, f"{(t1 - t0) / 1e6:.4f}", "" if lo is None else f"{lo:.6f}"])
        f.flush()
        os.fsync(f.fileno())
    rp = Path(args.summary_csv)
    new = not rp.exists() or rp.stat().st_size == 0
    with open(rp, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    manifest = {
        "schema": "nnopp_tompecs_run_v1", "run_id": args.run_id, "round": args.round, "paradigm": args.mode,
        "world_size": world, "status": code, "failure_class": fclass,
        "workload": {"size": SIZE, "parameters": n_params, "vocab_size": V, "hidden_size": H, "num_layers": L,
                     "num_heads": NH, "mlp_ratio": MLP, "seq_len": SEQ, "micro_batch_size": args.micro_batch_size,
                     "global_batch_size": global_batch, "per_rank_batch": per_rank_batch,
                     "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps, "precision": "bf16",
                     "seed": args.seed, "loss_readback": args.loss_readback, "profile_last": args.profile_last},
        "stack": {"torch_version": torch.__version__, "dist_backend": "nccl", "runtime_backend_detail": detail,
                  "python": platform.python_version(), "hostname": platform.node()},
        "cuda_inventory": cuda_inventory(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("SLURM_JOB", "NCCL_", "TORCH_", "NNOPP_"))},
        "ranks": gathered, "summary_row": row, "started_at": started, "finished_at": utc_now(),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    if failure:
        (out / "failure_report.json").write_text(json.dumps(failure, indent=1, default=str), encoding="utf-8")
    if meas:
        ms = [(t1 - t0) / 1e6 for _, _, t0, t1, _ in meas]
        summary = {"schema": "pvc_anchor_summary_v1", "config_id": args.run_id, "repeat_id": args.round,
                   "paradigm": args.mode, "world_size": world, "node_count": 1, "step_time_ms": ms,
                   "step_time_ms_mean": sum(ms) / len(ms), "tokens_per_step": tok_step,
                   "throughput_tokens_per_s_mean": tok_step / (sum(ms) / len(ms) / 1000.0),
                   "loss_final": steps[-1][4], "max_memory_bytes": max(g["alloc"] for g in gathered)}
        (out / "summary_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "status": code, "steady_tok_s": row["steady_tok_s"],
                      "peak_alloc_gib": round(row["peak_mem_alloc_gib"], 2), "failure": fclass}))
    return 0 if status == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())
