"""All-reduce bandwidth probe for one Lonestar6 A100 node (diagnosis of the slow intra-node exchange).

torchrun --standalone --nproc-per-node=3 allreduce_probe.py --label NAME
Prints one JSON line from rank 0: the CPU affinity of every rank, and the bus bandwidth of a bf16 all-reduce of 109 MB
(W-small gradients, fp32) and 1.4 GB (W-large gradients in bf16) averaged over 10 timed calls after 3 warm-up calls.
"""
import argparse
import json
import os
import time

import torch
import torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
a = ap.parse_args()
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
aff = sorted(os.sched_getaffinity(0))
info = [None] * world
dist.all_gather_object(info, dict(rank=rank, ncpu=len(aff), first=aff[:4], gpu=torch.cuda.current_device()))
res = {}
for name, nbytes, dt in (("109MB_fp32", 109_000_000, torch.float32), ("1.4GB_bf16", 1_410_000_000, torch.bfloat16)):
    x = torch.ones(nbytes // torch.tensor([], dtype=dt).element_size(), dtype=dt, device="cuda")
    for _ in range(3):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(10):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) / 10
    res[name] = dict(seconds=t, busbw_GBps=nbytes * 2 * (world - 1) / world / t / 1e9)
if rank == 0:
    print("PROBE " + json.dumps(dict(label=a.label, world=world, ranks=info, result=res,
                                     env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")})), flush=True)
dist.destroy_process_group()
