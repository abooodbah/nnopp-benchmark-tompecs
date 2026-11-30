#!/usr/bin/env python3
"""Weak-scaling step benchmark for FSDP2, Megatron Core, tensor parallelism and data parallelism (DDP) on the W-small workload.

Workload contract (identical to h100_anchor_bench.py): TinyTransformerLM, vocab 8192, hidden 512, 8 heads, 6 layers,
MLP x4, sequence 1024, bf16, seed 17, 8 sequences per GPU per step (tensor parallelism: replicated batch of
8 x world, as in the archived TP ladders). Megatron Core builds the same shapes with its GPTModel and local layer
specification, wrapped in Megatron's own DistributedDataParallel.

Power: local rank 0 of every node samples all GPUs of its node (nnopp_power.NodePower); the measured steps are
bracketed by barriers, so each record holds steps-window and whole-run power for every node.

Launched per rank by torchrun. Rank 0 writes run_manifest.json and summary_metrics.json under --output-dir.
"""
import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h100_anchor_bench import TinyTransformerLM, cuda_inventory, loss_fn, synthetic_batch  # noqa: E402
from nnopp_power import NodePower  # noqa: E402


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fsdp2", "megatron", "tp", "ddp"], required=True)
    p.add_argument("--config-id", required=True)
    p.add_argument("--repeat-id", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--node-count", type=int, required=True)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measured-steps", type=int, default=200)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


V, H, L, NH, MLP, SEQ = 8192, 512, 6, 8, 4, 1024
# W-large (environment NNOPP_SIZE=large): a 0.69B-parameter model that keeps the GPUs compute-bound; W-xl: a
# 2.5B-parameter model that does not fit one 40 GB A100 with replicated optimizer state. Head dimension 64 in both.
# The default W-small shapes are unchanged, so earlier runs reproduce exactly.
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


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank, local_world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    power = NodePower() if local_rank == 0 else None
    started = utc_now()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + rank)
    status, failure, detail = "completed", None, None
    step_ms, losses = [], []
    global_batch = args.micro_batch_size * world
    per_rank_batch = global_batch if args.mode == "tp" else args.micro_batch_size
    window = {}
    try:
        if args.mode == "fsdp2":
            model, detail = build_fsdp2(device)
        elif args.mode == "tp":
            model, detail = build_tp(device, world)
        elif args.mode == "ddp":
            model, detail = build_ddp(device, world)
        else:
            model, detail = build_megatron(args.seed)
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
                # Megatron's DistributedDataParallel accumulates into param.main_grad and leaves .grad empty, so a
                # plain torch optimizer would skip every parameter; hand it the synchronized gradients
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

        for _ in range(args.warmup_steps):
            step()
        torch.cuda.synchronize(device)
        dist.barrier()
        if power:
            power.mark_start()
        window["start"] = time.time()
        for _ in range(args.measured_steps):
            t0 = time.perf_counter()
            loss = step()
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
        losses.append(float(loss.detach().item()))
        dist.barrier()
        window["end"] = time.time()
        if power:
            power.mark_end()
    except Exception:
        status = "failed"
        failure = {"failure_class": "runtime_exception", "traceback": traceback.format_exc()}
    node_power = None
    if power:
        power.stop()
        node_power = power.summary(local_world)
        node_power["hostname"] = platform.node()
    gathered = [None] * world
    try:
        dist.all_gather_object(gathered, {"rank": rank, "status": status, "node_power": node_power,
                                          "max_memory_bytes": torch.cuda.max_memory_allocated(device)})
    except Exception:
        gathered = [{"rank": rank, "status": status, "node_power": node_power}]
    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return 0 if status == "completed" else 3
    statuses = {g["status"] for g in gathered if g}
    if statuses != {"completed"}:
        status = "failed"
    nodes = [g["node_power"] for g in gathered if g and g.get("node_power")]
    manifest = {
        "schema": "nnopp_ext_run_v1", "config_id": args.config_id, "repeat_id": args.repeat_id,
        "paradigm": args.mode, "world_size": world, "node_count": args.node_count,
        "workload": {"model": "TinyTransformerLM" if args.mode != "megatron" else "Megatron GPTModel, same shapes",
                     "size": SIZE, "parameters": sum(p.numel() for p in model.parameters()) if status == "completed" else None,
                     "vocab_size": V, "hidden_size": H, "num_layers": L, "num_heads": NH, "mlp_ratio": MLP,
                     "seq_len": SEQ, "micro_batch_size": args.micro_batch_size, "global_batch_size": global_batch,
                     "per_rank_batch": per_rank_batch, "warmup_steps": args.warmup_steps,
                     "measured_steps": args.measured_steps, "precision": "bf16", "seed": args.seed},
        "stack": {"torch_version": torch.__version__, "dist_backend": "nccl", "runtime_backend_detail": detail,
                  "python": platform.python_version(), "hostname": platform.node()},
        "cuda_inventory": cuda_inventory(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("SLURM_JOB", "NCCL_", "TORCH_"))},
        "started_at": started, "finished_at": utc_now(), "status": status,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if status != "completed":
        (out / "failure_report.json").write_text(json.dumps(failure or {"ranks": gathered}, indent=1, default=str),
                                                 encoding="utf-8")
        print(f"FAILED {args.config_id} {args.repeat_id}", file=sys.stderr)
        return 3
    tok = global_batch * SEQ
    mean_ms = sum(step_ms) / len(step_ms)
    ok = len(nodes) == args.node_count and all(n.get("status") == "captured" for n in nodes)
    summary = {
        "schema": "pvc_anchor_summary_v1", "config_id": args.config_id, "repeat_id": args.repeat_id,
        "paradigm": args.mode, "world_size": world, "node_count": args.node_count,
        "step_time_ms": step_ms, "step_time_ms_mean": mean_ms,
        "throughput_tokens_per_s": [tok / (m / 1000.0) for m in step_ms],
        "throughput_tokens_per_s_mean": tok / (mean_ms / 1000.0), "tokens_per_step": tok,
        "loss_final": losses[-1] if losses else None,
        "max_memory_bytes": max(g.get("max_memory_bytes", 0) for g in gathered if g),
        "measured_window": window,
        "power_nodes": nodes,
        "power_all_nodes_metered": ok,
        "cluster_steps_w": sum(n["steps_node_w"] for n in nodes) if ok else None,
        "cluster_run_w": sum(n["run_node_w"] for n in nodes) if ok else None,
    }
    (out / "summary_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"config": args.config_id, "repeat": args.repeat_id, "mean_ms": round(mean_ms, 2),
                      "mtok_s": round(summary["throughput_tokens_per_s_mean"] / 1e6, 3),
                      "steps_w": summary["cluster_steps_w"], "nodes_metered": len(nodes)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
