#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Genuinely microbatched DeepSpeed pipeline-parallel anchor (W-small).

Answers the panel's degenerate-schedule finding: the archived PP ladders
resolved to one microbatch per step. This bench holds the same workload
contract (27.3M-param decoder, seq 1024, bf16, seed 17, global batch 8
sequences per replica) but executes it as 8 one-sequence microbatches per
step, so fill/drain overlap actually happens.

Launch with torchrun; world = stages * replicas.
Writes summary_metrics.json in the pvc_anchor_summary_v1 shape.
"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.nn as nn

import deepspeed
from deepspeed.pipe import LayerSpec, PipelineModule

VOCAB, HIDDEN, LAYERS, HEADS, SEQ = 8192, 512, 6, 8, 1024


class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, HIDDEN)
        self.pos = nn.Embedding(SEQ, HIDDEN)

    def forward(self, tokens):
        pos = torch.arange(SEQ, device=tokens.device).unsqueeze(0)
        return self.tok(tokens) + self.pos(pos)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(HIDDEN)
        self.attn = nn.MultiheadAttention(HIDDEN, HEADS, batch_first=True)
        self.ln2 = nn.LayerNorm(HIDDEN)
        self.mlp = nn.Sequential(nn.Linear(HIDDEN, 4 * HIDDEN), nn.GELU(),
                                 nn.Linear(4 * HIDDEN, HIDDEN))
        mask = torch.triu(torch.full((SEQ, SEQ), float("-inf")), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=self.mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(HIDDEN)
        self.out = nn.Linear(HIDDEN, VOCAB)

    def forward(self, x):
        return self.out(self.ln(x))


def loss_fn(logits, labels):
    return nn.functional.cross_entropy(logits.float().view(-1, VOCAB),
                                       labels.view(-1))


class SynthLoader:
    """Endless (tokens, labels) micro-batches, deterministic per rank."""

    def __init__(self, micro_bsz, device):
        g = torch.Generator().manual_seed(17)
        self.tokens = torch.randint(0, VOCAB, (64, micro_bsz, SEQ), generator=g)
        self.device = device
        self.i = 0

    def __iter__(self):
        return self

    def __next__(self):
        t = self.tokens[self.i % 64].to(self.device)
        self.i += 1
        return (t, t.clone())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--micro-batches", type=int, default=8)
    ap.add_argument("--global-batch-per-replica", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--measured-steps", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(17)
    deepspeed.init_distributed(dist_backend="nccl")
    world = int(os.environ["WORLD_SIZE"])
    replicas = world // args.stages
    micro_bsz = args.global_batch_per_replica // args.micro_batches
    assert micro_bsz * args.micro_batches == args.global_batch_per_replica

    layers = ([LayerSpec(Embed)] + [LayerSpec(Block) for _ in range(LAYERS)]
              + [LayerSpec(Head)])
    model = PipelineModule(layers=layers, num_stages=args.stages,
                           loss_fn=loss_fn, partition_method="parameters")
    ds_config = {
        "train_batch_size": args.global_batch_per_replica * replicas,
        "train_micro_batch_size_per_gpu": micro_bsz,
        "gradient_accumulation_steps": args.micro_batches,
        "bf16": {"enabled": True},
        "optimizer": {"type": "AdamW",
                      "params": {"lr": 1e-3, "betas": [0.9, 0.999]}},
        "steps_per_print": 10 ** 9,
        "wall_clock_breakdown": False,
    }
    engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config)
    loader = iter(SynthLoader(micro_bsz, engine.device))
    engine.set_dataiterator(loader)

    for _ in range(args.warmup_steps):
        engine.train_batch()
    torch.cuda.synchronize()
    times = []
    for _ in range(args.measured_steps):
        t0 = time.perf_counter()
        engine.train_batch()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)

    if int(os.environ.get("RANK", "0")) == 0:
        tokens_per_step = args.global_batch_per_replica * replicas * SEQ
        mean_ms = statistics.mean(times)
        os.makedirs(args.out_dir, exist_ok=True)
        summary = {
            "schema": "pvc_anchor_summary_v1",
            "config_id": os.path.basename(os.path.dirname(args.out_dir.rstrip("/"))),
            "repeat_id": os.path.basename(args.out_dir.rstrip("/")),
            "paradigm": "pp_microbatched",
            "world_size": world,
            "pipeline_stages": args.stages,
            "micro_batches_per_step": args.micro_batches,
            "replicas": replicas,
            "step_time_ms": times,
            "step_time_ms_mean": mean_ms,
            "tokens_per_step": tokens_per_step,
            "throughput_tokens_per_s_mean": tokens_per_step / (mean_ms / 1e3),
            "deepspeed_version": deepspeed.__version__,
            "torch_version": torch.__version__,
        }
        with open(os.path.join(args.out_dir, "summary_metrics.json"), "w",
                  encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps({"config": summary["config_id"],
                          "repeat": summary["repeat_id"],
                          "mean_ms": round(mean_ms, 2),
                          "mean_mtoks": round(summary["throughput_tokens_per_s_mean"] / 1e6, 3)}))


if __name__ == "__main__":
    main()
