#!/usr/bin/env python3
"""Microbatched DeepSpeed pipeline benchmark (ds_pp_bench.py) with per-node power and two-node support.

Unchanged from ds_pp_bench.py in workload and schedule: 27.3M-parameter decoder, sequence 1024, bf16, seed 17,
8 sequences per step split into 8 one-sequence microbatches, so the stages overlap. Added: nnopp_power.NodePower on
local rank 0 of every node, barriers around the measured steps, a record of the resolved DeepSpeed configuration,
and a node count, so 8 stages can span two nodes. The optimizer is DeepSpeed AdamW with torch_adam=True (PyTorch's
AdamW kernel), because DeepSpeed's fused Adam extension does not compile against torch 2.11 with the system nvcc.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import torch
import torch.distributed as dist

import deepspeed
from deepspeed.pipe import LayerSpec, PipelineModule

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_pp_bench import Block, Embed, Head, SEQ, SynthLoader, loss_fn  # noqa: E402
from nnopp_power import NodePower  # noqa: E402

LAYERS = 6


def _block_forward(self, x):
    # DeepSpeed 0.19.4's bf16 engine casts parameters but leaves Block's causal-mask buffer in float32, and the GPU
    # attention kernel rejects a float32 mask with a bf16 query ("invalid dtype for bias"). Cast the mask to the
    # query's dtype; its values (0 and -inf) are exact in bf16, so the computation is unchanged.
    h = self.ln1(x)
    a, _ = self.attn(h, h, h, attn_mask=self.mask.to(h.dtype), need_weights=False)
    x = x + a
    return x + self.mlp(self.ln2(x))


Block.forward = _block_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--micro-batches", type=int, default=8)
    ap.add_argument("--global-batch-per-replica", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--measured-steps", type=int, default=100)
    ap.add_argument("--node-count", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    started_at = time.time()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    power = NodePower() if local_rank == 0 else None
    torch.manual_seed(17)
    deepspeed.init_distributed(dist_backend="nccl")
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ.get("RANK", 0))
    replicas = world // args.stages
    micro_bsz = args.global_batch_per_replica // args.micro_batches
    assert micro_bsz * args.micro_batches == args.global_batch_per_replica

    layers = [LayerSpec(Embed)] + [LayerSpec(Block) for _ in range(LAYERS)] + [LayerSpec(Head)]
    model = PipelineModule(layers=layers, num_stages=args.stages, loss_fn=loss_fn, partition_method="parameters")
    ds_config = {
        "train_batch_size": args.global_batch_per_replica * replicas,
        "train_micro_batch_size_per_gpu": micro_bsz,
        "gradient_accumulation_steps": args.micro_batches,
        "bf16": {"enabled": True},
        "optimizer": {"type": "AdamW", "params": {"lr": 1e-3, "betas": [0.9, 0.999], "torch_adam": True}},
        "steps_per_print": 10 ** 9,
        "wall_clock_breakdown": False,
    }
    engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config)
    engine.set_dataiterator(iter(SynthLoader(micro_bsz, engine.device)))
    resolved = {"gradient_accumulation_steps": engine.gradient_accumulation_steps(),
                "train_micro_batch_size_per_gpu": engine.train_micro_batch_size_per_gpu(),
                "train_batch_size": engine.train_batch_size()}

    for _ in range(args.warmup_steps):
        engine.train_batch()
    torch.cuda.synchronize()
    dist.barrier()
    if power:
        power.mark_start()
    t_start = time.time()
    times = []
    for _ in range(args.measured_steps):
        t0 = time.perf_counter()
        engine.train_batch()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    dist.barrier()
    t_end = time.time()
    node = None
    if power:
        power.mark_end()
        power.stop()
        node = power.summary(local_world)
        node["hostname"] = platform.node()
    gathered = [None] * world
    dist.all_gather_object(gathered, node)
    if rank == 0:
        nodes = [g for g in gathered if g]
        ok = len(nodes) == args.node_count and all(n.get("status") == "captured" for n in nodes)
        tokens_per_step = args.global_batch_per_replica * replicas * SEQ
        mean_ms = statistics.mean(times)
        os.makedirs(args.out_dir, exist_ok=True)
        summary = {
            "schema": "pvc_anchor_summary_v1",
            "config_id": os.path.basename(os.path.dirname(args.out_dir.rstrip("/"))),
            "repeat_id": os.path.basename(args.out_dir.rstrip("/")),
            "paradigm": "pp_microbatched", "world_size": world, "node_count": args.node_count,
            "pipeline_stages": args.stages, "micro_batches_per_step": args.micro_batches,
            "resolved_deepspeed": resolved, "optimizer_kernel": "torch AdamW via DeepSpeed torch_adam (fused_adam JIT build fails against torch 2.11 headers with the system nvcc)", "replicas": replicas,
            "step_time_ms": times, "step_time_ms_mean": mean_ms, "tokens_per_step": tokens_per_step,
            "throughput_tokens_per_s_mean": tokens_per_step / (mean_ms / 1e3),
            "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps,
            "measured_window": {"start": t_start, "end": t_end},
            "run_window": {"started_at": started_at, "finished_at": time.time()},
            "power_nodes": nodes, "power_all_nodes_metered": ok,
            "cluster_steps_w": sum(n["steps_node_w"] for n in nodes) if ok else None,
            "cluster_run_w": sum(n["run_node_w"] for n in nodes) if ok else None,
            "deepspeed_version": deepspeed.__version__, "torch_version": torch.__version__,
        }
        with open(os.path.join(args.out_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps({"config": summary["config_id"], "repeat": summary["repeat_id"],
                          "mean_ms": round(mean_ms, 2),
                          "mtok_s": round(summary["throughput_tokens_per_s_mean"] / 1e6, 3),
                          "steps_w": summary["cluster_steps_w"], "ga": resolved["gradient_accumulation_steps"]}))


if __name__ == "__main__":
    main()
