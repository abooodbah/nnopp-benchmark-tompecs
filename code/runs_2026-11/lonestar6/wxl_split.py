#!/usr/bin/env python3
"""Follow-up (2026-11-19 evening): split the W-xl FSDP2 step into compute and exchange, measured separately.

compute  (torchrun --nproc-per-node=1): one GPU runs the forward and backward of the full model on one sequence of
         1,024 tokens with parameters in bf16, the dtype FSDP2's mixed-precision policy computes in (fp32 parameters,
         gradients and AdamW state would need about 41 GB). This is the per-GPU compute of a 3-GPU FSDP2 step, which
         also processes one sequence per GPU with the gathered full layers. Then AdamW (foreach=False, as in the
         harness) is timed on fp32 shards of one third of every parameter, as each FSDP2 rank holds.
coll     (torchrun --nproc-per-node=3): collective times with the method of allreduce_probe.py (job 3533459):
         3 warm-up calls, then 10 calls timed with time.perf_counter between torch.cuda.synchronize. The probe's own
         1.41 GB bf16 all-reduce is repeated so the numbers can be compared; then all-gather (bf16, as FSDP2 gathers
         parameters) and reduce-scatter (fp32, FSDP2's reduce dtype) at the exact sizes of one W-xl block and of the
         root module (embedding, final norm, output layer), and a sweep from 1 MB to 1 GB.

Each command prints one line starting with SPLIT followed by JSON, and writes the same JSON to --out.
"""
import argparse
import json
import os
import platform
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h100_anchor_bench import TinyTransformerLM, loss_fn, synthetic_batch  # noqa: E402

V, MLP, SEQ = 8192, 4, 1024
SIZES = {"large": (1536, 24, 24), "xl": (2560, 32, 40), "small": (512, 6, 8)}


def cmd_compute(a):
    H, L, NH = SIZES[os.environ.get("NNOPP_SIZE", "xl")]
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.manual_seed(17)
    gen = torch.Generator(device=dev)
    gen.manual_seed(17)
    model = TinyTransformerLM(V, H, L, NH, MLP).to(dev).to(torch.bfloat16)
    shapes = [p.numel() for p in model.parameters()]
    fb = []
    for i in range(a.warmup + a.steps):
        for p in model.parameters():
            p.grad = None
        x, y = synthetic_batch(1, SEQ, V, dev, gen)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        loss = loss_fn(model(x), y, V)
        loss.backward()
        torch.cuda.synchronize(dev)
        if i >= a.warmup:
            fb.append(time.perf_counter() - t0)
    mem_fb = torch.cuda.max_memory_allocated(dev) / 2**30
    del model, loss, x, y
    torch.cuda.empty_cache()
    shard = [torch.nn.Parameter(torch.randn((n + 2) // 3, device=dev)) for n in shapes]
    for p in shard:
        p.grad = torch.randn_like(p)
    opt = torch.optim.AdamW(shard, lr=1e-3, foreach=False)
    ot = []
    for i in range(2 + a.steps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize(dev)
        if i >= 2:
            ot.append(time.perf_counter() - t0)
    res = dict(what="compute", size=os.environ.get("NNOPP_SIZE", "xl"), params=sum(shapes), tokens_per_step=SEQ,
               fwd_bwd_s=fb, fwd_bwd_s_mean=sum(fb) / len(fb), fwd_bwd_s_min=min(fb),
               adamw_third_shard_s=ot, adamw_third_shard_s_mean=sum(ot) / len(ot),
               compute_per_step_s=sum(fb) / len(fb) + sum(ot) / len(ot), peak_alloc_gib_fwd_bwd=mem_fb,
               host=platform.node(), torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID", ""))
    return res


def timed(fn, warm=3, iters=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def cmd_coll(a):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    H, L, NH = SIZES[os.environ.get("NNOPP_SIZE", "xl")]
    with torch.device("meta"):
        m = TinyTransformerLM(V, H, L, NH, MLP)
    block = sum(p.numel() for p in m.blocks[0].parameters())
    root = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("blocks."))
    out = []

    def ag(numel, dt):
        numel -= numel % world
        full = torch.empty(numel, dtype=dt, device="cuda")
        part = torch.ones(numel // world, dtype=dt, device="cuda")
        t = timed(lambda: dist.all_gather_into_tensor(full, part), iters=a.iters)
        nb = numel * full.element_size()
        return dict(op="all_gather", dtype=str(dt), bytes=nb, seconds=t, busbw_GBps=nb * (world - 1) / world / t / 1e9)

    def rs(numel, dt):
        numel -= numel % world
        full = torch.ones(numel, dtype=dt, device="cuda")
        part = torch.empty(numel // world, dtype=dt, device="cuda")
        t = timed(lambda: dist.reduce_scatter_tensor(part, full), iters=a.iters)
        nb = numel * full.element_size()
        return dict(op="reduce_scatter", dtype=str(dt), bytes=nb, seconds=t, busbw_GBps=nb * (world - 1) / world / t / 1e9)

    def ar(nb, dt):
        x = torch.ones(nb // torch.tensor([], dtype=dt).element_size(), dtype=dt, device="cuda")
        t = timed(lambda: dist.all_reduce(x), iters=a.iters)
        return dict(op="all_reduce", dtype=str(dt), bytes=nb, seconds=t, busbw_GBps=nb * 2 * (world - 1) / world / t / 1e9)

    bf, f32 = torch.bfloat16, torch.float32
    out.append(dict(label="probe_repeat_1.4GB_bf16", **ar(1_410_000_000, bf)))
    out.append(dict(label="block_all_gather_bf16", **ag(block, bf)))
    out.append(dict(label="block_reduce_scatter_fp32", **rs(block, f32)))
    out.append(dict(label="root_all_gather_bf16", **ag(root, bf)))
    out.append(dict(label="root_reduce_scatter_fp32", **rs(root, f32)))
    for mb in a.sweep_mb:
        out.append(dict(label=f"sweep_all_gather_{mb}MB", **ag(mb * 2**20 // 2, bf)))
        out.append(dict(label=f"sweep_reduce_scatter_{mb}MB", **rs(mb * 2**20 // 4, f32)))
    t = {o["label"]: o["seconds"] for o in out}
    # FSDP2 per step: every block gathered for forward and again for backward (reshard after forward), its gradients
    # reduce-scattered once; the root module gathered once and reduce-scattered once
    est = L * (2 * t["block_all_gather_bf16"] + t["block_reduce_scatter_fp32"]) + t["root_all_gather_bf16"] \
        + t["root_reduce_scatter_fp32"]
    res = dict(what="coll", size=os.environ.get("NNOPP_SIZE", "xl"), world=world, block_params=block,
               root_params=root, layers=L, results=out, exchange_per_step_s_if_serial=est,
               nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")}, host=platform.node(),
               torch=torch.__version__, nccl=str(torch.cuda.nccl.version()),
               job=os.environ.get("SLURM_JOB_ID", ""))
    dist.barrier()
    dist.destroy_process_group()
    return res if rank == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "coll"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--sweep-mb", type=int, nargs="*", default=[1, 4, 16, 64, 256, 1024])
    a = ap.parse_args()
    res = cmd_compute(a) if a.cmd == "compute" else cmd_coll(a)
    if res is not None:
        res["label"] = a.label
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("SPLIT " + json.dumps({k: v for k, v in res.items() if k not in ("fwd_bwd_s", "adamw_third_shard_s")}),
              flush=True)


if __name__ == "__main__":
    main()
