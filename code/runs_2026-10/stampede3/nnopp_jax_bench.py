#!/usr/bin/env python3
"""Weak-scaling data-parallel step benchmark in JAX on the W-small workload.

Same shapes as TinyTransformerLM (vocab 8192, hidden 512, 8 heads, 6 layers, MLP x4, pre-norm blocks, sequence
1024), parameters in fp32 with bf16 compute, AdamW (lr 1e-3), 8 sequences per GPU per step, seed 17. Data
parallelism uses a one-axis jax.sharding Mesh over all GPUs: the batch is sharded, parameters are replicated, and
XLA inserts the gradient all-reduce.

One process per GPU (CUDA_VISIBLE_DEVICES set by the launcher), initialized with jax.distributed.initialize as in
the archived P8 JAX runs. SLURM_LOCALID 0 on each node samples that node's GPUs (nnopp_power.NodePower).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnopp_power import NodePower  # noqa: E402

V, H, L, NH, MLP, SEQ = 8192, 512, 6, 8, 4, 1024


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-id", required=True)
    p.add_argument("--repeat-id", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--node-count", type=int, required=True)
    p.add_argument("--coordinator", default=None)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measured-steps", type=int, default=200)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    local_id = int(os.environ.get("SLURM_LOCALID", 0))
    local_world = int(os.environ.get("SLURM_NTASKS_PER_NODE", world).split("(")[0])
    power = NodePower() if local_id == 0 else None
    started = utc_now()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    if world > 1:
        jax.distributed.initialize(coordinator_address=args.coordinator, num_processes=world, process_id=rank,
                                   local_device_ids=[0])
    status, failure = "completed", None
    step_ms, window, loss_v = [], {}, None
    gb = args.micro_batch_size * world
    try:
        devices = np.array(jax.devices())
        assert devices.size == world, (devices.size, world)
        mesh = Mesh(devices, ("data",))
        repl = NamedSharding(mesh, P())
        dsh = NamedSharding(mesh, P("data"))

        def init_params(key):
            ks = iter(jax.random.split(key, 8 + 8 * L))
            n = lambda *s: 0.02 * jax.random.normal(next(ks), s, jnp.float32)
            p = {"embed": n(V, H), "lnf_g": jnp.ones(H), "lnf_b": jnp.zeros(H), "head_w": n(H, V),
                 "head_b": jnp.zeros(V), "blocks": []}
            for _ in range(L):
                p["blocks"].append({"ln1_g": jnp.ones(H), "ln1_b": jnp.zeros(H), "wqkv": n(H, 3 * H),
                                    "bqkv": jnp.zeros(3 * H), "wo": n(H, H), "bo": jnp.zeros(H),
                                    "ln2_g": jnp.ones(H), "ln2_b": jnp.zeros(H), "w1": n(H, MLP * H),
                                    "b1": jnp.zeros(MLP * H), "w2": n(MLP * H, H), "b2": jnp.zeros(H)})
            return p

        def ln(x, g, b):
            m = x.mean(-1, keepdims=True)
            v = ((x - m) ** 2).mean(-1, keepdims=True)
            return (x - m) * jax.lax.rsqrt(v + 1e-5) * g + b

        def forward(p, tok):
            bf = lambda a: a.astype(jnp.bfloat16)
            x = bf(p["embed"])[tok]
            B = tok.shape[0]
            for blk in p["blocks"]:
                h = ln(x.astype(jnp.float32), blk["ln1_g"], blk["ln1_b"]).astype(jnp.bfloat16)
                qkv = h @ bf(blk["wqkv"]) + bf(blk["bqkv"])
                q, k, v = jnp.split(qkv.reshape(B, SEQ, 3, NH, H // NH), 3, axis=2)
                q, k, v = (t[:, :, 0].transpose(0, 2, 1, 3) for t in (q, k, v))
                a = jax.nn.softmax((q @ k.transpose(0, 1, 3, 2)).astype(jnp.float32) / (H // NH) ** 0.5, -1)
                o = (a.astype(jnp.bfloat16) @ v).transpose(0, 2, 1, 3).reshape(B, SEQ, H)
                x = x + o @ bf(blk["wo"]) + bf(blk["bo"])
                h = ln(x.astype(jnp.float32), blk["ln2_g"], blk["ln2_b"]).astype(jnp.bfloat16)
                x = x + jax.nn.gelu(h @ bf(blk["w1"]) + bf(blk["b1"])) @ bf(blk["w2"]) + bf(blk["b2"])
            h = ln(x.astype(jnp.float32), p["lnf_g"], p["lnf_b"]).astype(jnp.bfloat16)
            return (h @ bf(p["head_w"]) + bf(p["head_b"])).astype(jnp.float32)

        def loss_fn(p, tok, tgt):
            logp = jax.nn.log_softmax(forward(p, tok), -1)
            return -jnp.take_along_axis(logp, tgt[..., None], -1).mean()

        def adamw(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
            m = jax.tree.map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
            v = jax.tree.map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
            mh = jax.tree.map(lambda a: a / (1 - b1 ** t), m)
            vh = jax.tree.map(lambda a: a / (1 - b2 ** t), v)
            p = jax.tree.map(lambda w, a, b: w - lr * (a / (jnp.sqrt(b) + eps) + wd * w), p, mh, vh)
            return p, m, v

        @jax.jit
        def train_step(p, m, v, t, tok, tgt):
            loss, g = jax.value_and_grad(loss_fn)(p, tok, tgt)
            p, m, v = adamw(p, g, m, v, t)
            return p, m, v, loss

        params = jax.jit(init_params, out_shardings=repl)(jax.random.PRNGKey(args.seed))
        m = jax.tree.map(jnp.zeros_like, params)
        v = jax.tree.map(jnp.zeros_like, params)
        rng = np.random.default_rng(args.seed + rank)

        def batch():
            loc = rng.integers(0, V, (2, args.micro_batch_size, SEQ), dtype=np.int32)
            mk = lambda a: jax.make_array_from_process_local_data(dsh, a, (gb, SEQ))
            return mk(loc[0]), mk(loc[1])

        t = 0
        for _ in range(args.warmup_steps):
            t += 1
            tok, tgt = batch()
            params, m, v, loss = train_step(params, m, v, jnp.float32(t), tok, tgt)
        loss.block_until_ready()
        if world > 1:
            multihost_utils.sync_global_devices("measure_start")
        if power:
            power.mark_start()
        window["start"] = time.time()
        for _ in range(args.measured_steps):
            t += 1
            tok, tgt = batch()
            t0 = time.perf_counter()
            params, m, v, loss = train_step(params, m, v, jnp.float32(t), tok, tgt)
            loss.block_until_ready()
            step_ms.append((time.perf_counter() - t0) * 1000.0)
        if world > 1:
            multihost_utils.sync_global_devices("measure_end")
        window["end"] = time.time()
        if power:
            power.mark_end()
        loss_v = float(loss)
    except Exception:
        status = "failed"
        failure = {"failure_class": "runtime_exception", "traceback": traceback.format_exc()}
    node = None
    if power:
        power.stop()
        node = power.summary(local_world)
        node["hostname"] = platform.node()
        node["process"] = rank
    (out / f"node_record_p{rank:03d}.json").write_text(json.dumps({"status": status, "node_power": node,
                                                                   "failure": failure}, indent=1), encoding="utf-8")
    if world > 1:
        try:
            multihost_utils.sync_global_devices("records_written")
        except Exception:
            pass
    if rank != 0:
        return 0 if status == "completed" else 3
    recs = [json.loads((out / f"node_record_p{r:03d}.json").read_text()) for r in range(world)
            if (out / f"node_record_p{r:03d}.json").exists()]
    if len(recs) != world or any(r["status"] != "completed" for r in recs):
        status = "failed"
    nodes = [r["node_power"] for r in recs if r.get("node_power")]
    manifest = {
        "schema": "nnopp_ext_run_v1", "config_id": args.config_id, "repeat_id": args.repeat_id, "paradigm": "jax",
        "world_size": world, "node_count": args.node_count,
        "workload": {"model": "TinyTransformerLM shapes in pure JAX", "vocab_size": V, "hidden_size": H,
                     "num_layers": L, "num_heads": NH, "mlp_ratio": MLP, "seq_len": SEQ,
                     "micro_batch_size": args.micro_batch_size, "global_batch_size": gb,
                     "warmup_steps": args.warmup_steps, "measured_steps": args.measured_steps,
                     "precision": "fp32 params, bf16 compute", "seed": args.seed},
        "stack": {"jax_version": jax.__version__, "runtime_backend_detail": "jax.sharding Mesh data parallel",
                  "python": platform.python_version(), "hostname": platform.node()},
        "env": {k: v for k, v in os.environ.items() if k.startswith(("SLURM_JOB", "NCCL_", "XLA_", "JAX_"))},
        "started_at": started, "finished_at": utc_now(), "status": status,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if status != "completed":
        (out / "failure_report.json").write_text(json.dumps(failure or recs, indent=1, default=str), encoding="utf-8")
        print(f"FAILED {args.config_id} {args.repeat_id}", file=sys.stderr)
        return 3
    tok_n = gb * SEQ
    mean_ms = sum(step_ms) / len(step_ms)
    ok = len(nodes) == args.node_count and all(n.get("status") == "captured" for n in nodes)
    summary = {
        "schema": "pvc_anchor_summary_v1", "config_id": args.config_id, "repeat_id": args.repeat_id,
        "paradigm": "jax", "world_size": world, "node_count": args.node_count, "step_time_ms": step_ms,
        "step_time_ms_mean": mean_ms, "throughput_tokens_per_s": [tok_n / (x / 1000.0) for x in step_ms],
        "throughput_tokens_per_s_mean": tok_n / (mean_ms / 1000.0), "tokens_per_step": tok_n,
        "loss_final": loss_v, "measured_window": window, "power_nodes": nodes, "power_all_nodes_metered": ok,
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
