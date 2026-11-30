#!/usr/bin/env python3
"""Allocation-local P8 probes for FSDP2, Megatron-Core, JAX, and faults.

All framework imports are lazy.  Every distributed path seals one rank record
before process-group or JAX distributed initialization, and only structured
framework APIs supply the normalized parallelism receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable, Mapping, Sequence

try:  # Direct execution from the staged slurm directory.
    from .p8_common import (
        P8_MEASURED_STEPS,
        P8_WARMUP_STEPS,
        append_heartbeat,
        load_object,
        p8_seed_record,
        rank_context,
        validate_requested_identity,
        wait_for_paths,
        write_framework_rank_record,
        write_hardware_inventory,
        write_nonframework_success,
        write_parallelism_success,
        write_preinit_rank_record,
        write_once,
    )
except ImportError:  # pragma: no cover - remote direct script execution
    from p8_common import (
        P8_MEASURED_STEPS,
        P8_WARMUP_STEPS,
        append_heartbeat,
        load_object,
        p8_seed_record,
        rank_context,
        validate_requested_identity,
        wait_for_paths,
        write_framework_rank_record,
        write_hardware_inventory,
        write_nonframework_success,
        write_parallelism_success,
        write_preinit_rank_record,
        write_once,
    )


PARALLELISM_MODES = {"fsdp2", "megatron_dense", "megatron_moe", "jax_mesh"}


def _requested_seed(requested: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(requested.get("mode"))
    framework = {
        "fsdp2": "pytorch_fsdp2",
        "megatron_dense": "megatron_core",
        "megatron_moe": "megatron_core",
        "jax_mesh": "jax_xla",
        "fault": "pytorch_distributed",
    }.get(mode, str(requested.get("capability_adapter")))
    fault = requested.get("fault")
    condition = requested.get("condition")
    if condition is None and mode == "fault" and isinstance(fault, Mapping):
        condition = fault.get("kind")
    if condition is None and mode == "capability":
        condition = "capability"
    expected = p8_seed_record(
        framework,
        None if condition is None else str(condition),
        str(requested.get("repeat_id")),
    )
    workload = requested.get("workload")
    if requested.get("seed_record") != expected or not isinstance(workload, Mapping):
        raise RuntimeError("requested synthetic-input seed record is missing or invalid")
    if workload.get("seed_record") != expected:
        raise RuntimeError("requested workload seed record disagrees with frozen derivation")
    return expected


def _heartbeat(
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    sequence: int,
    phase: str,
    measured_step: int | None = None,
) -> None:
    append_heartbeat(
        Path(args.output_dir) / "heartbeats",
        rank=rank,
        world_size=world_size,
        sequence=sequence,
        phase=phase,
        measured_step=measured_step,
    )


def _write_runtime_sidecar(
    args: argparse.Namespace,
    *,
    observed_backend: str,
    preinit: bool = False,
) -> None:
    requested = load_object(args.requested_config, "runtime sidecar request")
    p9_binding = requested.get("p9_binding")
    if (
        requested.get("schema") == "benchguard.p9_requested_configuration.v1"
        and isinstance(p9_binding, Mapping)
        and p9_binding.get("phase") == "P9"
        and p9_binding.get("experiment") in {"E9.0", "E9.L"}
    ):
        # P9 has an explicitly requested transport and verified NCCL
        # environment.  Its transport authority is the bound NCCL log; the P8
        # sidecar deliberately reports transport as unknown and would mask it.
        return
    transport = (
        "unknown"
        if preinit or int(args.node_count) > 1
        else "not_applicable"
    )
    write_once(
        Path(args.output_dir)
        / ("runtime_sidecar_preinit.json" if preinit else "runtime_sidecar.json"),
        {
            "schema_version": "1.0.0",
            "authority": "runtime_api",
            "config_id": str(args.config_id),
            "repeat_id": str(args.repeat_id),
            "mode": str(args.mode),
            "observed_backend": observed_backend,
            "observed_transport": transport,
            "support_state": "unknown" if preinit else "native_success",
            "basis": (
                "backend observed through a public framework runtime API; "
                "no public runtime API exposes transport selection"
            ),
        },
    )


def _write_execution_receipt(
    args: argparse.Namespace,
    requested: Mapping[str, Any],
    *,
    framework_path: Mapping[str, Any],
    runtime_facts: Mapping[str, Any],
    assertions: Mapping[str, Any],
) -> None:
    write_once(
        Path(args.output_dir) / "runtime_execution_receipt.json",
        {
            "schema_version": "1.0.0",
            "authority": "runtime_api",
            "config_id": str(requested["config_id"]),
            "repeat_id": str(requested["repeat_id"]),
            "mode": str(requested["mode"]),
            "seed_record": _requested_seed(requested),
            "framework_path": dict(framework_path),
            "runtime_facts": dict(runtime_facts),
            "assertions": dict(assertions),
        },
    )


def _tensor_sha256(tensor: Any) -> str:
    payload = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _receipt_meshes(requested: Mapping[str, Any]) -> list[dict[str, Any]]:
    contract_state = requested.get("contract_state")
    if not isinstance(contract_state, Mapping):
        raise RuntimeError("requested parallelism contract state is missing")
    meshes = contract_state.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise RuntimeError("requested named meshes are missing")
    return [
        {
            "name": mesh["name"],
            "axes": mesh["axes"],
            "rank_coordinates": mesh["rank_coordinates"],
        }
        for mesh in meshes
    ]


def _rank_record_paths(directory: Path, world_size: int) -> list[Path]:
    return [directory / f"rank-{rank:05d}.json" for rank in range(world_size)]


def _torch_inventory(torch: Any) -> list[dict[str, Any]]:
    devices = []
    for index in range(int(torch.cuda.device_count())):
        properties = torch.cuda.get_device_properties(index)
        record: dict[str, Any] = {
            "index": index,
            "name": str(properties.name),
            "total_memory_bytes": int(properties.total_memory),
        }
        uuid = getattr(properties, "uuid", None)
        if uuid is not None:
            record["uuid"] = str(uuid)
        devices.append(record)
    return devices


def _torch_distributed_setup(
    args: argparse.Namespace, *, remap: bool = False
) -> tuple[Any, Any, int, int, int, int]:
    """Seal rank placement, then initialize the real NCCL process group."""

    import torch
    import torch.distributed as dist

    rank, local_rank, world_size, local_world_size = rank_context()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() < local_world_size:
        raise RuntimeError("allocation exposes fewer CUDA devices than local workers")
    device_index = local_world_size - 1 - local_rank if remap else local_rank
    properties = torch.cuda.get_device_properties(device_index)
    accelerator: dict[str, str | int | float | bool | None] = {
        "kind": "cuda",
        "backend": "nccl",
        "visible_device_count": int(torch.cuda.device_count()),
        "device_name": str(properties.name),
    }
    uuid = getattr(properties, "uuid", None)
    if uuid is not None:
        accelerator["uuid"] = str(uuid)
    write_preinit_rank_record(
        Path(args.rank_record_dir),
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=f"cuda:{device_index}",
        accelerator=accelerator,
    )
    if rank == 0:
        write_hardware_inventory(
            Path(args.output_dir) / "hardware_inventory.json",
            _torch_inventory(torch),
        )
    torch.cuda.set_device(device_index)
    dist.init_process_group(backend="nccl")
    backend = str(dist.get_backend())
    if backend != "nccl":
        raise RuntimeError(f"resolved backend {backend!r} is not NCCL")
    _heartbeat(args, rank, world_size, 1, "post_init")
    print(
        "BENCHGUARD_RUNTIME_FACT "
        "observed_backend=nccl basis=torch.distributed.get_backend",
        flush=True,
    )
    return torch, dist, rank, local_rank, world_size, device_index


def _placement_records(values: Sequence[Any]) -> list[dict[str, Any]]:
    placements: set[tuple[str, int | None, str | None]] = set()
    for value in values:
        raw = getattr(value, "placements", None)
        if raw is None:
            raise RuntimeError("FSDP2 tensor lacks public DTensor placements")
        for placement in raw:
            name = type(placement).__name__.casefold()
            if name == "shard":
                placements.add(("shard", int(placement.dim), None))
            elif name == "replicate":
                placements.add(("replicate", None, None))
            elif name == "partial":
                reduce_op = str(getattr(placement, "reduce_op", "sum")).casefold()
                if reduce_op not in {"sum", "reducesum"}:
                    raise RuntimeError(f"unsupported FSDP2 partial reduce op {reduce_op}")
                placements.add(("partial", None, "sum"))
            else:
                raise RuntimeError(f"unknown public DTensor placement {name!r}")
    return [
        {"kind": kind, "dimension": dimension, "reduce_op": reduce_op}
        for kind, dimension, reduce_op in sorted(
            placements,
            key=lambda item: (
                item[0],
                -1 if item[1] is None else item[1],
                "" if item[2] is None else item[2],
            ),
        )
    ]


def run_fsdp2(args: argparse.Namespace, requested: Mapping[str, Any]) -> int:
    torch, dist, rank, _, world_size, device_index = _torch_distributed_setup(args)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, fully_shard
    import torch.nn as nn

    if world_size != int(requested["world_size"]):
        raise RuntimeError("live FSDP2 world size differs from request")
    seed_record = _requested_seed(requested)
    seed = int(seed_record["seed"])
    device = torch.device("cuda", device_index)
    torch.manual_seed(seed)
    mesh = init_device_mesh(
        "cuda", (world_size,), mesh_dim_names=("shard",)
    )
    model = nn.Sequential(
        nn.Sequential(nn.Linear(128, 128), nn.GELU()),
        nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128)),
    ).to(device)
    fully_shard(model[0], mesh=mesh, reshard_after_forward=True)
    fully_shard(model[1], mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    if not isinstance(model, FSDPModule):
        raise RuntimeError("fully_shard did not install the public FSDPModule interface")
    model[0].set_modules_to_forward_prefetch([model[1]])

    parameter_placements = _placement_records(list(model.parameters()))
    model[0].unshard(async_op=False)
    torch.cuda.synchronize(device)
    model[0].reshard()
    torch.cuda.synchronize(device)
    transition_events = [
        {
            "operation": "unshard",
            "from": "sharded",
            "to": "unsharded",
            "completed": True,
        },
        {
            "operation": "reshard",
            "from": "unsharded",
            "to": "sharded",
            "completed": True,
        },
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    generator = torch.Generator(device=device)
    rank_input_seed = (seed + rank) & 0xFFFFFFFF
    generator.manual_seed(rank_input_seed)
    times: list[float] = []
    gradient_placements: list[dict[str, Any]] | None = None
    input_sha256: str | None = None
    for step in range(P8_WARMUP_STEPS + P8_MEASURED_STEPS):
        inputs = torch.randn((32, 128), device=device, generator=generator)
        if input_sha256 is None:
            input_sha256 = _tensor_sha256(inputs)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(inputs).float().square().mean()
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("FSDP2 produced a non-finite loss")
        loss.backward()
        if gradient_placements is None:
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            gradient_placements = _placement_records(gradients)
        optimizer.step()
        torch.cuda.synchronize(device)
        if step == P8_WARMUP_STEPS - 1:
            _heartbeat(args, rank, world_size, 2, "warmup_complete")
        if step >= P8_WARMUP_STEPS:
            elapsed = (time.perf_counter() - started) * 1000.0
            maximum = torch.tensor(elapsed, device=device)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            times.append(float(maximum.item()))
            measured_step = step - P8_WARMUP_STEPS
            _heartbeat(
                args,
                rank,
                world_size,
                3 + measured_step,
                "measured_step",
                measured_step,
            )
    if gradient_placements is None:
        raise RuntimeError("FSDP2 produced no gradient placement evidence")
    if input_sha256 is None:
        raise RuntimeError("FSDP2 produced no seeded input checksum")

    rank_fact = {
        "schema": "benchguard.p8_fsdp2_rank_fact.v1",
        "rank": rank,
        "parameter_placements": parameter_placements,
        "gradient_placements": gradient_placements,
        "transition_events": transition_events,
        "prefetch": {"forward": "explicit", "backward": "none"},
        "seed_record": seed_record,
        "rank_input_seed": rank_input_seed,
        "input_sha256": input_sha256,
    }
    write_framework_rank_record(Path(args.framework_rank_record_dir), rank, rank_fact)
    dist.barrier()
    if rank == 0:
        rank_paths = _rank_record_paths(
            Path(args.framework_rank_record_dir), world_size
        )
        wait_for_paths(rank_paths)
        records = [load_object(path, "FSDP2 rank fact") for path in rank_paths]
        for record in records:
            if (
                record["parameter_placements"] != parameter_placements
                or record["gradient_placements"] != gradient_placements
                or record["transition_events"] != transition_events
                or record["seed_record"] != seed_record
            ):
                raise RuntimeError("FSDP2 ranks disagree on lifecycle state")
        receipt = {
            "receipt_version": "1.0.0",
            "projection_version": "1.0.0",
            "adapter": {"name": "pytorch_fsdp2", "version": "1.0.0"},
            "framework": {
                "name": "pytorch",
                "version": str(torch.__version__),
                "runtime": {
                    "name": "torch_distributed",
                    "version": str(torch.__version__),
                },
            },
            "world_size": world_size,
            "meshes": _receipt_meshes(requested),
            "runtime_facts": {
                "parameter_placements": parameter_placements,
                "gradient_placements": gradient_placements,
                "lifecycle": {
                    "unshard": {"from": "sharded", "to": "unsharded"},
                    "reshard": {"from": "unsharded", "to": "sharded"},
                    "post_forward": "sharded",
                },
                "reshard_after_forward": {"kind": "boolean", "value": True},
                "prefetch_policy": {
                    "forward": "explicit",
                    "backward": "none",
                    "evidence": "configured_policy",
                },
            },
            "observations": {"transition_events": transition_events},
        }
        _write_execution_receipt(
            args,
            requested,
            framework_path={
                "framework": "pytorch",
                "version": torch.__version__,
                "apis": [
                    "torch.distributed.fsdp.fully_shard",
                    "torch.distributed.fsdp.FSDPModule.unshard",
                    "torch.distributed.fsdp.FSDPModule.reshard",
                    "torch.distributed.fsdp.FSDPModule.set_modules_to_forward_prefetch",
                ],
                "operation": "fsdp2_forward_backward_optimizer_step",
            },
            runtime_facts={
                "seed_record": seed_record,
                "rank_input_seeds": [int(record["rank_input_seed"]) for record in records],
                "input_sha256": [str(record["input_sha256"]) for record in records],
                "operation_units": {
                    "local_input_vectors": 32,
                    "global_input_vectors": 32 * world_size,
                    "features_per_vector": 128,
                    "local_input_elements": 32 * 128,
                    "global_input_elements": 32 * 128 * world_size,
                },
            },
            assertions={
                "losses_finite": True,
                "gradient_placements_resolved": True,
                "lifecycle_round_trip_completed": True,
                "measured_step_count": len(times),
            },
        )
        _write_runtime_sidecar(
            args, observed_backend=str(dist.get_backend())
        )
        write_parallelism_success(
            output_dir=Path(args.output_dir),
            requested=requested,
            receipt=receipt,
            step_times_ms=times,
            tokens_per_step=None,
            node_count=args.node_count,
        )
    dist.barrier()
    _heartbeat(args, rank, world_size, 13, "terminal")
    dist.barrier()
    dist.destroy_process_group()
    return 0


def _call_with_supported_kwargs(function: Callable[..., Any], **kwargs: Any) -> Any:
    parameters = inspect.signature(function).parameters
    accepted = {name: value for name, value in kwargs.items() if name in parameters}
    return function(**accepted)


def _required_group(
    parallel_state: Any, getter_name: str, **kwargs: Any
) -> Any:
    getter = getattr(parallel_state, getter_name, None)
    if not callable(getter):
        raise RuntimeError(f"Megatron-Core lacks required API {getter_name}")
    group = _call_with_supported_kwargs(getter, check_initialized=True, **kwargs)
    if group is None:
        raise RuntimeError(f"Megatron-Core returned no group from {getter_name}")
    return group


def _megatron_group_bindings(parallel_state: Any, mode: str) -> dict[str, Any]:
    pipeline = _required_group(
        parallel_state, "get_pipeline_model_parallel_group"
    )
    context = _required_group(parallel_state, "get_context_parallel_group")
    if mode == "megatron_dense":
        return {
            "attention.tensor": _required_group(
                parallel_state, "get_tensor_model_parallel_group"
            ),
            "attention.pipeline": pipeline,
            "attention.context": context,
        }
    return {
        "attention.data": _required_group(
            parallel_state,
            "get_data_parallel_group",
            with_context_parallel=False,
            partial_data_parallel=False,
        ),
        "attention.pipeline": pipeline,
        "attention.context": context,
        "expert.expert": _required_group(
            parallel_state, "get_expert_model_parallel_group"
        ),
        "expert.pipeline": pipeline,
        "expert.data": _required_group(
            parallel_state,
            "get_expert_data_parallel_group",
            partial_expert_data_parallel=False,
        ),
    }


def _expected_group_families(requested: Mapping[str, Any]) -> dict[str, set[tuple[int, ...]]]:
    facts = requested["contract_state"]["runtime_facts"]
    return {
        f"{record['mesh']}.{record['axis']}": {
            tuple(int(rank) for rank in group) for group in record["groups"]
        }
        for record in facts["process_groups"]
    }


def _run_group_collective(
    torch: Any,
    dist: Any,
    group: Any,
    operation: str,
    device: Any,
    seed: int,
) -> float:
    ranks = list(dist.get_process_group_ranks(group))
    group_rank = int(dist.get_rank(group))
    scale = float((seed % 1021) + 1) / 1024.0
    value = torch.ones(128, device=device) * (dist.get_rank() + 1) * scale
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    if operation == "all_reduce":
        dist.all_reduce(value, group=group)
        outputs = [value]
    elif operation == "all_gather":
        gathered = [torch.empty_like(value) for _ in ranks]
        dist.all_gather(gathered, value, group=group)
        outputs = gathered
    elif operation == "all_to_all":
        output = torch.empty_like(value)
        dist.all_to_all_single(output, value, group=group)
        outputs = [output]
    elif operation == "send_recv":
        if len(ranks) != 2:
            raise RuntimeError("P8 pipeline send/receive probe requires groups of size two")
        peer = ranks[1 - group_rank]
        received = torch.empty_like(value)
        operations = [
            dist.P2POp(dist.isend, value, peer, group=group),
            dist.P2POp(dist.irecv, received, peer, group=group),
        ]
        for request in dist.batch_isend_irecv(operations):
            request.wait()
        outputs = [received]
    else:
        raise RuntimeError(f"unknown collective operation {operation}")
    if not all(bool(torch.isfinite(output).all().item()) for output in outputs):
        raise RuntimeError(f"Megatron-Core {operation} produced non-finite output")
    torch.cuda.synchronize(device)
    return (time.perf_counter() - started) * 1000.0


def _collective_operation(axis: str) -> str:
    return {
        "tensor": "all_reduce",
        "data": "all_reduce",
        "pipeline": "send_recv",
        "context": "all_gather",
        "expert": "all_to_all",
    }[axis]


def _megatron_collective_cycle(
    torch: Any,
    dist: Any,
    bindings: Mapping[str, Any],
    device: Any,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    elapsed = 0.0
    records = []
    for key in sorted(bindings):
        mesh, axis = key.split(".", 1)
        operation = _collective_operation(axis)
        elapsed += _run_group_collective(
            torch, dist, bindings[key], operation, device, seed
        )
        records.append(
            {
                "mesh": mesh,
                "axis": axis,
                "operation": operation,
                "completed": True,
            }
        )
    maximum = torch.tensor(elapsed, device=device)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return float(maximum.item()), records


def _megatron_process_group_records(
    families: Mapping[str, set[tuple[int, ...]]],
) -> list[dict[str, Any]]:
    records = []
    for name in sorted(families):
        mesh, axis = name.split(".", 1)
        records.append(
            {
                "mesh": mesh,
                "axis": axis,
                "groups": [list(group) for group in sorted(families[name])],
            }
        )
    return records


def _build_mcore_moe_path(
    torch: Any,
    parallel_state: Any,
    device: Any,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_router_score_function="softmax",
        moe_token_dispatcher_type="alltoall",
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_permute_fusion=False,
        add_bias_linear=False,
        perform_initialization=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        context_parallel_size=2,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
    )
    router = TopKRouter(config=config, pg_collection=pg_collection).to(device)
    router.eval()
    with torch.no_grad():
        router.weight.zero_()
        router.weight[:, :4].copy_(torch.eye(4, device=device))

    expert_count = int(router.num_experts)
    expert_parallel_size = int(
        parallel_state.get_expert_model_parallel_world_size()
    )
    expert_parallel_rank = int(
        parallel_state.get_expert_model_parallel_rank()
    )
    if expert_count % expert_parallel_size:
        raise RuntimeError("MCore expert count is not divisible by EP size")
    local_expert_count = expert_count // expert_parallel_size
    first_expert = expert_parallel_rank * local_expert_count
    local_experts = list(range(first_expert, first_expert + local_expert_count))
    dispatcher = MoEAlltoAllTokenDispatcher(
        num_local_experts=local_expert_count,
        local_expert_indices=local_experts,
        config=config,
        pg_collection=pg_collection,
    )
    raw_capacity = config.moe_expert_capacity_factor
    router_facts = {
        "expert_count": expert_count,
        "top_k": int(router.topk),
        "capacity_factor": (
            None if raw_capacity is None else float(raw_capacity)
        ),
        "dispatcher": (
            "all_to_all"
            if isinstance(dispatcher, MoEAlltoAllTokenDispatcher)
            else "unknown"
        ),
        "drop_policy": "no_drop" if raw_capacity is None else "drop",
    }
    if router_facts["dispatcher"] != "all_to_all":
        raise RuntimeError("MCore did not instantiate the all-to-all dispatcher")
    raw_facts = {
        "router_class": f"{type(router).__module__}.{type(router).__name__}",
        "dispatcher_class": (
            f"{type(dispatcher).__module__}.{type(dispatcher).__name__}"
        ),
        "capacity_factor": raw_capacity,
        "local_expert_indices": local_experts,
        "expert_parallel_size": expert_parallel_size,
    }
    return router, dispatcher, router_facts, raw_facts


def _mcore_router_dispatch_cycle(
    torch: Any,
    dist: Any,
    router: Any,
    dispatcher: Any,
    condition: str,
    device: Any,
    rank: int,
    seed: int,
) -> tuple[float, list[int], dict[str, Any]]:
    local_tokens = 512
    expert_count = int(router.num_experts)
    generator = torch.Generator(device=device)
    rank_input_seed = (seed + rank) & 0xFFFFFFFF
    generator.manual_seed(rank_input_seed)
    hidden = torch.randn(
        (local_tokens, 1, 128), device=device, generator=generator
    )
    token_index = torch.arange(local_tokens, device=device)
    if condition == "balanced":
        first = (token_index + rank * local_tokens) % expert_count
        second = (first + 1) % expert_count
    elif condition == "skew":
        hot = ((token_index + rank * local_tokens) % 10) < 9
        first = torch.where(
            hot, torch.zeros_like(token_index), torch.ones_like(token_index)
        )
        second = torch.where(
            hot,
            torch.full_like(token_index, 2),
            torch.full_like(token_index, 3),
        )
    else:
        raise RuntimeError(f"unknown routing condition {condition!r}")
    logits = torch.full(
        (local_tokens, expert_count), -100.0, device=device
    )
    logits.scatter_(1, first[:, None], 0.0)
    logits.scatter_(1, second[:, None], 0.0)
    hidden[:, 0, :expert_count] = logits
    input_sha256 = _tensor_sha256(hidden)

    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        probs, routing_map = router(hidden)
        if routing_map.dtype != torch.bool or routing_map.shape != (
            local_tokens,
            expert_count,
        ):
            raise RuntimeError("MCore router returned an invalid routing map")
        if not bool((routing_map.sum(dim=1) == int(router.topk)).all().item()):
            raise RuntimeError("MCore router did not select exactly top-k experts")
        if not bool(torch.isfinite(probs).all().item()):
            raise RuntimeError("MCore router returned non-finite probabilities")
        if not torch.equal(
            probs.sum(dim=1), torch.ones(local_tokens, device=device, dtype=probs.dtype)
        ):
            raise RuntimeError(
                "MCore deterministic top-k probabilities do not sum exactly to one"
            )
        permuted, permuted_probs = dispatcher.dispatch_preprocess(
            hidden, routing_map, probs
        )
        dispatched, dispatched_probs = dispatcher.token_dispatch(
            permuted, permuted_probs
        )
        expert_payload, _, expert_probs = dispatcher.dispatch_postprocess(
            dispatched, dispatched_probs
        )
        if expert_probs is None or not bool(torch.isfinite(expert_probs).all().item()):
            raise RuntimeError("MCore dispatcher returned invalid expert probabilities")
        # In Megatron-Core core_v0.18.2 the dispatcher transports and unpermutes
        # probabilities but combine_postprocess does not apply them.  This
        # identity-expert probe therefore applies each routed weight exactly once
        # to the expert output before the unweighted combine path.
        weighted_payload = expert_payload * expert_probs.reshape(-1, 1).to(
            expert_payload.dtype
        )
        global_routed_weight = expert_probs.sum(dtype=torch.float64)
        dist.all_reduce(global_routed_weight, op=dist.ReduceOp.SUM)
        expected_global_routed_weight = float(local_tokens * dist.get_world_size())
        if float(global_routed_weight.item()) != expected_global_routed_weight:
            raise RuntimeError("MCore routed weights do not sum to one per input token")
        combine_input = dispatcher.combine_preprocess(weighted_payload)
        combined = dispatcher.token_combine(combine_input)
        restored = dispatcher.combine_postprocess(combined)
    torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - started) * 1000.0
    if not bool(torch.isfinite(restored).all().item()):
        raise RuntimeError("MCore dispatcher returned non-finite payload")
    output_sha256 = _tensor_sha256(restored)
    if output_sha256 != input_sha256 or not torch.equal(restored, hidden):
        raise RuntimeError("MCore expert payload did not round-trip exactly")

    local_counts = routing_map.sum(dim=0, dtype=torch.int64)
    global_counts = local_counts.clone()
    dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
    maximum = torch.tensor(elapsed, device=device)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    counts = [int(value) for value in global_counts.cpu().tolist()]
    if sum(counts) != local_tokens * int(router.topk) * dist.get_world_size():
        raise RuntimeError("MCore routed-assignment count is incomplete")
    return float(maximum.item()), counts, {
        "rank_input_seed": rank_input_seed,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "payload_finite": True,
        "payload_round_trip_exact": True,
        "router_probability_sum_exact": True,
        "expert_output_probability_weighting_count": 1,
        "probability_weighting_stage": "identity_expert_output_before_combine",
        "global_routed_probability_sum": expected_global_routed_weight,
        "local_token_count": local_tokens,
        "top_k_assignment_count": local_tokens * int(router.topk),
    }


def run_megatron(args: argparse.Namespace, requested: Mapping[str, Any]) -> int:
    torch, dist, rank, _, world_size, device_index = _torch_distributed_setup(args)
    from megatron.core import parallel_state

    if world_size != 8:
        raise RuntimeError("Megatron P8 modes require eight live ranks")
    framework_version = importlib.metadata.version("megatron-core")
    if framework_version != "0.18.2":
        raise RuntimeError(
            f"Megatron-Core runtime must be pinned to 0.18.2, got {framework_version}"
        )
    seed_record = _requested_seed(requested)
    seed = int(seed_record["seed"])
    mode = str(args.mode)
    initialize = getattr(parallel_state, "initialize_model_parallel", None)
    if not callable(initialize):
        raise RuntimeError("Megatron-Core lacks initialize_model_parallel")
    parameters = inspect.signature(initialize).parameters
    required_sizes = {
        "tensor_model_parallel_size": 2 if mode == "megatron_dense" else 1,
        "pipeline_model_parallel_size": 2,
        "context_parallel_size": 2,
        "expert_model_parallel_size": 1 if mode == "megatron_dense" else 2,
        "expert_tensor_parallel_size": 1,
    }
    for name, size in required_sizes.items():
        if size > 1 and name not in parameters:
            raise RuntimeError(f"Megatron-Core lacks required initializer field {name}")
    _call_with_supported_kwargs(
        initialize,
        **required_sizes,
        order="tp-cp-ep-dp-pp",
        create_gloo_process_groups=False,
        distributed_timeout_minutes=2,
    )
    bindings = _megatron_group_bindings(parallel_state, mode)
    local_groups = {
        name: list(dist.get_process_group_ranks(group))
        for name, group in bindings.items()
    }
    gathered: list[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_groups)
    actual_families: dict[str, set[tuple[int, ...]]] = {
        name: set() for name in bindings
    }
    for rank_groups in gathered:
        for name, group in rank_groups.items():
            actual_families[name].add(tuple(sorted(int(value) for value in group)))
    expected_families = _expected_group_families(requested)
    if actual_families != expected_families:
        raise RuntimeError(
            "Megatron-Core process groups disagree with requested named-mesh coordinates"
        )
    actual_process_groups = _megatron_process_group_records(actual_families)

    device = torch.device("cuda", device_index)
    _, collective_records = _megatron_collective_cycle(
        torch, dist, bindings, device, seed
    )
    communication_times: list[float] = []
    router_counts: list[int] = []
    runtime_semantics: dict[str, Any]
    raw_router_facts: dict[str, Any] | None = None
    if mode == "megatron_dense":
        for step in range(P8_WARMUP_STEPS + P8_MEASURED_STEPS):
            elapsed, _ = _megatron_collective_cycle(
                torch, dist, bindings, device, seed
            )
            if step == P8_WARMUP_STEPS - 1:
                _heartbeat(args, rank, world_size, 2, "warmup_complete")
            if step >= P8_WARMUP_STEPS:
                communication_times.append(elapsed)
                measured_step = step - P8_WARMUP_STEPS
                _heartbeat(
                    args,
                    rank,
                    world_size,
                    3 + measured_step,
                    "measured_step",
                    measured_step,
                )
        router = None
        parallelism_mode = "dense"
        runtime_semantics = {
            "rank_input_seed": seed,
            "collective_outputs_finite": True,
        }
    else:
        condition = str(requested.get("condition"))
        mcore_router, dispatcher, router, raw_router_facts = _build_mcore_moe_path(
            torch, parallel_state, device
        )
        runtime_semantics = {}
        previous_counts: list[int] | None = None
        for step in range(P8_WARMUP_STEPS + P8_MEASURED_STEPS):
            elapsed, counts, semantics = _mcore_router_dispatch_cycle(
                torch,
                dist,
                mcore_router,
                dispatcher,
                condition,
                device,
                rank,
                seed,
            )
            if previous_counts is not None and counts != previous_counts:
                raise RuntimeError("MCore deterministic router counts changed between steps")
            previous_counts = counts
            if step == P8_WARMUP_STEPS - 1:
                _heartbeat(args, rank, world_size, 2, "warmup_complete")
            if step >= P8_WARMUP_STEPS:
                communication_times.append(elapsed)
                router_counts = counts
                runtime_semantics = semantics
                measured_step = step - P8_WARMUP_STEPS
                _heartbeat(
                    args,
                    rank,
                    world_size,
                    3 + measured_step,
                    "measured_step",
                    measured_step,
                )
        parallelism_mode = "moe"

    rank_fact = {
        "schema": "benchguard.p8_megatron_rank_fact.v1",
        "rank": rank,
        "groups": local_groups,
        "process_groups": actual_process_groups,
        "initializer": required_sizes,
        "seed_record": seed_record,
        "router": router,
        "raw_router_facts": raw_router_facts,
        "runtime_semantics": runtime_semantics,
    }
    write_framework_rank_record(
        Path(args.framework_rank_record_dir), rank, rank_fact
    )
    dist.barrier()
    if rank == 0:
        rank_paths = _rank_record_paths(
            Path(args.framework_rank_record_dir), world_size
        )
        wait_for_paths(rank_paths)
        rank_facts = [
            load_object(path, "Megatron-Core rank fact") for path in rank_paths
        ]
        if any(record["seed_record"] != seed_record for record in rank_facts):
            raise RuntimeError("Megatron-Core ranks disagree on the frozen seed")
        receipt = {
            "receipt_version": "1.0.0",
            "projection_version": "1.0.0",
            "adapter": {"name": "megatron_core", "version": "1.0.0"},
            "framework": {
                "name": "megatron_core",
                "version": framework_version,
                "runtime": {"name": "pytorch", "version": str(torch.__version__)},
            },
            "world_size": world_size,
            "meshes": _receipt_meshes(requested),
            "runtime_facts": {
                "parallelism_mode": parallelism_mode,
                "process_groups": actual_process_groups,
                "router": router,
            },
            "observations": {
                "collectives": collective_records,
                "router_token_counts": router_counts,
                "communication_time_ms": communication_times,
            },
        }
        execution_runtime_facts: dict[str, Any] = {
            "seed_record": seed_record,
            "process_groups": actual_process_groups,
            "rank_runtime_semantics": [
                record["runtime_semantics"] for record in rank_facts
            ],
            "operation_units": (
                {
                    "local_input_tokens": 512,
                    "global_input_tokens": 512 * world_size,
                    "global_top_k_assignments": 512
                    * world_size
                    * int(router["top_k"]),
                    "hidden_width": 128,
                }
                if mode == "megatron_moe"
                else {
                    "collective_operations_per_rank": len(bindings),
                    "elements_per_collective_input": 128,
                    "bytes_per_collective_input": 128 * 4,
                    "global_rank_collective_inputs": len(bindings) * world_size,
                }
            ),
        }
        execution_assertions = {
            "process_groups_match_requested_mesh": True,
            "collective_outputs_finite": True,
            "measured_step_count": len(communication_times),
        }
        if mode == "megatron_moe":
            execution_runtime_facts.update(
                {
                    "router": router,
                    "raw_router_facts": raw_router_facts,
                    "count_label": "routed_top_k_assignments_per_expert",
                    "router_assignment_counts": router_counts,
                    "global_input_token_count": 512 * world_size,
                    "global_top_k_assignment_count": 512
                    * world_size
                    * int(router["top_k"]),
                }
            )
            execution_assertions.update(
                {
                    "deterministic_router_counts": True,
                    "router_probability_sum_exact": all(
                        bool(
                            record["runtime_semantics"][
                                "router_probability_sum_exact"
                            ]
                        )
                        for record in rank_facts
                    ),
                    "expert_payload_round_trip_exact": all(
                        bool(record["runtime_semantics"]["payload_round_trip_exact"])
                        for record in rank_facts
                    ),
                    "expert_payload_finite": all(
                        bool(record["runtime_semantics"]["payload_finite"])
                        for record in rank_facts
                    ),
                    "expert_output_weighted_exactly_once": all(
                        int(
                            record["runtime_semantics"][
                                "expert_output_probability_weighting_count"
                            ]
                        )
                        == 1
                        for record in rank_facts
                    ),
                    "routed_probability_mass_exact": all(
                        float(
                            record["runtime_semantics"][
                                "global_routed_probability_sum"
                            ]
                        )
                        == float(512 * world_size)
                        for record in rank_facts
                    ),
                }
            )
        _write_execution_receipt(
            args,
            requested,
            framework_path={
                "framework": "megatron_core",
                "version": framework_version,
                "apis": (
                    [
                        "megatron.core.parallel_state.initialize_model_parallel",
                        "megatron.core.process_groups_config.ProcessGroupCollection.use_mpu_process_groups",
                        "megatron.core.transformer.moe.router.TopKRouter",
                        "megatron.core.transformer.moe.token_dispatcher.MoEAlltoAllTokenDispatcher",
                    ]
                    if mode == "megatron_moe"
                    else [
                        "megatron.core.parallel_state.initialize_model_parallel",
                        "torch.distributed.get_process_group_ranks",
                    ]
                ),
                "operation": (
                    "top_k_route_dispatch_expert_identity_weight_combine"
                    if mode == "megatron_moe"
                    else "multi_axis_collective_cycle"
                ),
            },
            runtime_facts=execution_runtime_facts,
            assertions=execution_assertions,
        )
        _write_runtime_sidecar(args, observed_backend=str(dist.get_backend()))
        write_parallelism_success(
            output_dir=Path(args.output_dir),
            requested=requested,
            receipt=receipt,
            step_times_ms=communication_times,
            tokens_per_step=(512 * world_size if mode == "megatron_moe" else None),
            node_count=args.node_count,
        )
    dist.barrier()
    _heartbeat(args, rank, world_size, 13, "terminal")
    dist.barrier()
    destroy = getattr(parallel_state, "destroy_model_parallel", None)
    if callable(destroy):
        destroy()
    dist.destroy_process_group()
    return 0


def _jax_partition_record(spec: Any) -> list[list[str]]:
    record = []
    for dimension in tuple(spec):
        if dimension is None:
            record.append([])
        elif isinstance(dimension, tuple):
            record.append([str(axis) for axis in dimension])
        else:
            record.append([str(dimension)])
    return record


def _jax_runtime_mesh_record(mesh: Any, np: Any) -> dict[str, Any]:
    axes = [str(axis) for axis in tuple(mesh.axis_names)]
    shape = tuple(int(mesh.shape[axis]) for axis in mesh.axis_names)
    records = []
    for flat_index, device in enumerate(np.asarray(mesh.devices, dtype=object).flat):
        coordinate = np.unravel_index(flat_index, shape)
        records.append(
            {
                "rank": int(device.process_index),
                "coordinates": [
                    {"axis": axis, "index": int(index)}
                    for axis, index in zip(axes, coordinate, strict=True)
                ],
            }
        )
    records.sort(key=lambda item: int(item["rank"]))
    if [int(record["rank"]) for record in records] != list(range(len(records))):
        raise RuntimeError("JAX runtime mesh does not map one device to every rank")
    return {
        "name": "global",
        "axes": [
            {"name": axis, "size": int(size)}
            for axis, size in zip(axes, shape, strict=True)
        ],
        "rank_coordinates": records,
    }


def _jax_index_record(index: Sequence[slice], shape: Sequence[int]) -> list[dict[str, int]]:
    if len(index) != len(shape):
        raise RuntimeError("JAX device index rank differs from the global array rank")
    record: list[dict[str, int]] = []
    for dimension, (part, extent) in enumerate(zip(index, shape, strict=True)):
        if not isinstance(part, slice) or part.step not in {None, 1}:
            raise RuntimeError("JAX device index contains an unsupported component")
        start = 0 if part.start is None else int(part.start)
        stop = int(extent) if part.stop is None else int(part.stop)
        if not 0 <= start < stop <= int(extent):
            raise RuntimeError("JAX device index is outside the global array")
        record.append({"dimension": dimension, "start": start, "stop": stop})
    return record


def _jax_device_identity(device: Any) -> dict[str, int]:
    return {
        "process_index": int(device.process_index),
        "device_id": int(device.id),
    }


def _jax_device_set_record(devices: Sequence[Any]) -> list[dict[str, int]]:
    records = [_jax_device_identity(device) for device in devices]
    records.sort(key=lambda item: (item["process_index"], item["device_id"]))
    return records


def _jax_mesh_device_order(mesh: Any, np: Any) -> list[dict[str, int]]:
    return [
        _jax_device_identity(device)
        for device in np.asarray(mesh.devices, dtype=object).flat
    ]


def _jax_device_index_records(
    mapping: Mapping[Any, Sequence[slice]],
    array_shape: Sequence[int],
) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    total_elements = 0
    seen_indices: set[tuple[tuple[int, int], ...]] = set()
    for device, index in mapping.items():
        index_record = _jax_index_record(index, array_shape)
        key = tuple((part["start"], part["stop"]) for part in index_record)
        if key in seen_indices:
            raise RuntimeError("JAX output device-to-index map contains duplicate shards")
        seen_indices.add(key)
        volume = 1
        for part in index_record:
            volume *= part["stop"] - part["start"]
        total_elements += volume
        records.append({**_jax_device_identity(device), "index": index_record})
    records.sort(key=lambda item: (item["process_index"], item["device_id"]))
    return records, total_elements


def _jax_validate_placement_identity(
    *,
    actual_device_set: Sequence[Mapping[str, int]],
    expected_device_set: Sequence[Mapping[str, int]],
    actual_device_to_index: Sequence[Mapping[str, Any]],
    expected_device_to_index: Sequence[Mapping[str, Any]],
    actual_mesh_order: Sequence[Mapping[str, int]],
    expected_mesh_order: Sequence[Mapping[str, int]],
) -> None:
    """Fail closed unless resolved sharding placement is exactly the requested one."""
    if list(actual_device_set) != list(expected_device_set):
        raise RuntimeError("JAX output device set differs from expected sharding")
    if list(actual_device_to_index) != list(expected_device_to_index):
        raise RuntimeError("JAX output device-to-index map differs from expected sharding")
    if list(actual_mesh_order) != list(expected_mesh_order):
        raise RuntimeError("JAX output mesh device order differs from expected sharding")


def _jax_output_sharding_fact(
    output: Any,
    *,
    expected_sharding: Any,
    array_shape: Sequence[int],
    requested_axes: Sequence[str],
    np: Any,
) -> dict[str, Any]:
    from jax.sharding import NamedSharding

    resolved = output.sharding
    if not isinstance(resolved, NamedSharding):
        raise RuntimeError("JAX output did not preserve NamedSharding")
    resolved_axes = [str(axis) for axis in tuple(resolved.mesh.axis_names)]
    resolved_partition = _jax_partition_record(resolved.spec)
    expected_partition = _jax_partition_record(expected_sharding.spec)
    if (
        resolved_axes != [str(axis) for axis in requested_axes]
        or resolved_partition != expected_partition
        or {axis for dimension in resolved_partition for axis in dimension}
        != set(requested_axes)
    ):
        raise RuntimeError("JAX output sharding does not bind every requested mesh axis")
    normalized_shape = tuple(int(value) for value in array_shape)
    mapping = resolved.devices_indices_map(normalized_shape)
    if set(mapping) != set(resolved.device_set):
        raise RuntimeError("JAX output device-to-index map is incomplete")
    expected_mapping = expected_sharding.devices_indices_map(normalized_shape)
    if set(expected_mapping) != set(expected_sharding.device_set):
        raise RuntimeError("JAX expected device-to-index map is incomplete")
    if set(resolved.device_set) != set(expected_sharding.device_set):
        raise RuntimeError("JAX output device set differs from expected sharding")
    records, total_elements = _jax_device_index_records(mapping, array_shape)
    expected_records, _ = _jax_device_index_records(expected_mapping, array_shape)
    if total_elements != int(np.prod(np.asarray(array_shape, dtype=np.int64))):
        raise RuntimeError("JAX output device-to-index map does not cover the array exactly")
    actual_device_set = _jax_device_set_record(tuple(resolved.device_set))
    expected_device_set = _jax_device_set_record(tuple(expected_sharding.device_set))
    actual_mesh_order = _jax_mesh_device_order(resolved.mesh, np)
    expected_mesh_order = _jax_mesh_device_order(expected_sharding.mesh, np)
    _jax_validate_placement_identity(
        actual_device_set=actual_device_set,
        expected_device_set=expected_device_set,
        actual_device_to_index=records,
        expected_device_to_index=expected_records,
        actual_mesh_order=actual_mesh_order,
        expected_mesh_order=expected_mesh_order,
    )
    for shard in output.addressable_shards:
        if mapping.get(shard.device) != shard.index:
            raise RuntimeError("JAX addressable shard disagrees with the global index map")
    return {
        "sharding_class": f"{type(resolved).__module__}.{type(resolved).__name__}",
        "mesh_axes": resolved_axes,
        "partition_spec": resolved_partition,
        "mesh_device_order": actual_mesh_order,
        "device_to_index": records,
        "global_element_count": total_elements,
        "expected_placement_exact": True,
    }


def _jax_validate_exact_output(
    output: Any,
    *,
    expected_output: Any,
    expected_checksum: int,
    multihost_utils: Any,
    np: Any,
) -> dict[str, Any]:
    local_checksum = 0
    local_finite = True
    local_shard_sha256: list[str] = []
    if not output.addressable_shards:
        raise RuntimeError("JAX output has no addressable shard on this process")
    for shard in output.addressable_shards:
        actual = np.asarray(shard.data)
        expected = np.asarray(expected_output[shard.index])
        local_finite = local_finite and bool(np.isfinite(actual).all())
        if not np.array_equal(actual, expected):
            raise RuntimeError("JAX three-axis operation differs from exact expectation")
        local_checksum += int(np.sum(actual, dtype=np.float64))
        local_shard_sha256.append(hashlib.sha256(actual.tobytes()).hexdigest())
    gathered_checksums = np.asarray(
        multihost_utils.process_allgather(np.asarray(local_checksum, dtype=np.int64))
    )
    observed_checksum = sum(int(value) for value in gathered_checksums.reshape(-1))
    gathered_finite = np.asarray(
        multihost_utils.process_allgather(
            np.asarray(1 if local_finite else 0, dtype=np.int32)
        )
    )
    if observed_checksum != expected_checksum:
        raise RuntimeError("JAX global checksum differs from exact expectation")
    if not bool((gathered_finite == 1).all()):
        raise RuntimeError("JAX three-axis operation produced non-finite output")
    return {
        "observed_checksum": observed_checksum,
        "output_finite": True,
        "local_shard_sha256": sorted(local_shard_sha256),
    }


def run_jax(args: argparse.Namespace, requested: Mapping[str, Any]) -> int:
    rank, local_rank, world_size, _ = rank_context()
    write_preinit_rank_record(
        Path(args.rank_record_dir),
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device="cuda:0",
        accelerator={
            "kind": "cuda",
            "backend": "xla",
            "visible_device_count": 1,
        },
    )
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    if args.coordinator_address is None:
        raise RuntimeError("JAX distributed mode requires a coordinator address")
    jax.distributed.initialize(
        coordinator_address=args.coordinator_address,
        num_processes=world_size,
        process_id=rank,
        local_device_ids=[0],
    )
    _heartbeat(args, rank, world_size, 1, "post_init")
    if jax.process_count() != world_size or jax.process_index() != rank:
        raise RuntimeError("JAX distributed identity differs from Slurm identity")
    global_devices = sorted(
        jax.devices(), key=lambda device: (device.process_index, device.id)
    )
    if len(global_devices) != world_size:
        raise RuntimeError("JAX global device count differs from process count")
    process_devices: dict[int, list[int]] = {}
    for device in global_devices:
        process_devices.setdefault(int(device.process_index), []).append(int(device.id))
    if set(process_devices) != set(range(world_size)) or any(
        len(ids) != 1 for ids in process_devices.values()
    ):
        raise RuntimeError("JAX P8 protocol requires one global device per process")
    all_ids = [process_devices[index][0] for index in range(world_size)]
    if len(set(all_ids)) != world_size:
        raise RuntimeError("JAX global device ids are not unique")

    seed_record = _requested_seed(requested)
    seed = int(seed_record["seed"])
    requested_mesh = requested["contract_state"]["meshes"][0]
    requested_axes = [str(axis["name"]) for axis in requested_mesh["axes"]]
    requested_shape = tuple(int(axis["size"]) for axis in requested_mesh["axes"])
    mesh = Mesh(
        np.asarray(global_devices, dtype=object).reshape(requested_shape),
        tuple(requested_axes),
    )
    runtime_mesh = _jax_runtime_mesh_record(mesh, np)
    partition = PartitionSpec(*tuple(mesh.axis_names))
    sharding = NamedSharding(mesh, partition)
    partition_record = _jax_partition_record(sharding.spec)
    array_shape = (8, 8, 8)
    coordinates = np.indices(array_shape, dtype=np.int64)
    seeded_input = (
        coordinates[0] * 3
        + coordinates[1] * 5
        + coordinates[2] * 7
        + seed
    ) % 251
    seeded_input = seeded_input.astype(np.float32)
    expected_output = seeded_input.copy()
    for axis in range(3):
        expected_output += np.roll(seeded_input, 1, axis=axis)
    expected_checksum = int(np.sum(expected_output, dtype=np.float64))

    def local_value(index: tuple[slice, ...]) -> Any:
        return np.asarray(seeded_input[index], dtype=np.float32)

    value = jax.make_array_from_callback(array_shape, sharding, local_value)

    def three_axis_neighbor_sum(item: Any) -> Any:
        result = item
        for axis in range(3):
            result = result + jnp.roll(item, 1, axis=axis)
        return result

    operation = jax.jit(
        three_axis_neighbor_sum,
        in_shardings=sharding,
        out_shardings=sharding,
    )
    output = value
    for _ in range(P8_WARMUP_STEPS):
        output = operation(value)
        output.block_until_ready()
    output_sharding_fact = _jax_output_sharding_fact(
        output,
        expected_sharding=sharding,
        array_shape=array_shape,
        requested_axes=requested_axes,
        np=np,
    )
    premeasurement_validation = _jax_validate_exact_output(
        output,
        expected_output=expected_output,
        expected_checksum=expected_checksum,
        multihost_utils=multihost_utils,
        np=np,
    )
    _heartbeat(args, rank, world_size, 2, "warmup_complete")

    times: list[float] = []
    for step in range(P8_MEASURED_STEPS):
        started = time.perf_counter()
        output = operation(value)
        output.block_until_ready()
        elapsed = (time.perf_counter() - started) * 1000.0
        gathered = np.asarray(multihost_utils.process_allgather(np.asarray(elapsed)))
        times.append(float(gathered.max()))
        _heartbeat(args, rank, world_size, 3 + step, "measured_step", step)
    measured_validation = _jax_validate_exact_output(
        output,
        expected_output=expected_output,
        expected_checksum=expected_checksum,
        multihost_utils=multihost_utils,
        np=np,
    )
    observed_checksum = int(measured_validation["observed_checksum"])
    local_shard_sha256 = list(measured_validation["local_shard_sha256"])

    runtime_mesh_ids = [
        int(device.id) for device in np.asarray(mesh.devices, dtype=object).flat
    ]
    sharding_ids = sorted(int(device.id) for device in sharding.device_set)
    process_record = {
        "schema": "benchguard.p8_jax_process_fact.v1",
        "process_id": rank,
        "global_device_ids": process_devices[rank],
        "mesh_device_ids": runtime_mesh_ids,
        "named_sharding_device_ids": sharding_ids,
        "runtime_mesh": runtime_mesh,
        "partition_spec": partition_record,
        "output_sharding": output_sharding_fact,
        "backend": jax.default_backend(),
        "seed_record": seed_record,
        "local_shard_sha256": local_shard_sha256,
        "checksum_label": "global_exact_integer_sum",
        "expected_checksum": expected_checksum,
        "observed_checksum": observed_checksum,
        "output_finite": True,
        "premeasurement_checksum": int(
            premeasurement_validation["observed_checksum"]
        ),
    }
    write_framework_rank_record(
        Path(args.framework_rank_record_dir), rank, process_record
    )
    multihost_utils.sync_global_devices("p8-jax-records-written")
    if rank == 0:
        rank_paths = _rank_record_paths(
            Path(args.framework_rank_record_dir), world_size
        )
        wait_for_paths(rank_paths)
        records = [load_object(path, "JAX process fact") for path in rank_paths]
        records.sort(key=lambda item: int(item["process_id"]))
        if any(
            record["seed_record"] != seed_record
            or record["runtime_mesh"] != runtime_mesh
            or record["partition_spec"] != partition_record
            or record["output_sharding"] != output_sharding_fact
            or int(record["observed_checksum"]) != expected_checksum
            or int(record["premeasurement_checksum"]) != expected_checksum
            or not bool(record["output_finite"])
            for record in records
        ):
            raise RuntimeError("JAX ranks disagree on runtime mesh or exact operation result")
        receipt = {
            "receipt_version": "1.0.0",
            "projection_version": "1.0.0",
            "adapter": {"name": "jax_xla", "version": "1.0.0"},
            "framework": {
                "name": "jax",
                "version": jax.__version__,
                "runtime": {"name": "xla", "version": jaxlib.__version__},
            },
            "world_size": world_size,
            "meshes": [runtime_mesh],
            "runtime_facts": {
                "process_count": int(jax.process_count()),
                "processes": [
                    {
                        "process_id": int(record["process_id"]),
                        "global_device_ids": record["global_device_ids"],
                    }
                    for record in records
                ],
                "mesh_device_ids": runtime_mesh_ids,
                "named_sharding_device_ids": sharding_ids,
                "partition_spec": partition_record,
                "xla_backend": jax.default_backend(),
            },
            "observations": {},
        }
        _write_execution_receipt(
            args,
            requested,
            framework_path={
                "framework": "jax",
                "version": jax.__version__,
                "runtime": "xla",
                "runtime_version": jaxlib.__version__,
                "apis": [
                    "jax.distributed.initialize",
                    "jax.sharding.Mesh",
                    "jax.sharding.NamedSharding",
                    "jax.sharding.PartitionSpec",
                    "jax.make_array_from_callback",
                    "jax.jit",
                    "jax.numpy.roll",
                ],
                "operation": "three_axis_periodic_neighbor_sum",
            },
            runtime_facts={
                "seed_record": seed_record,
                "process_count": int(jax.process_count()),
                "mesh": runtime_mesh,
                "partition_spec": partition_record,
                "mesh_device_ids": runtime_mesh_ids,
                "named_sharding_device_ids": sharding_ids,
                "checksum_label": "global_exact_integer_sum",
                "expected_checksum": expected_checksum,
                "observed_checksum": observed_checksum,
                "rank_local_shard_sha256": [
                    record["local_shard_sha256"] for record in records
                ],
                "operation_units": {
                    "global_array_shape": list(array_shape),
                    "global_elements": int(np.prod(np.asarray(array_shape))),
                    "periodic_neighbor_axes": 3,
                },
            },
            assertions={
                "all_three_named_mesh_axes_bound": set(requested_axes)
                == {"data", "model", "pipeline"},
                "all_processes_participated": int(jax.process_count()) == world_size,
                "output_sharding_is_named_sharding": output_sharding_fact[
                    "sharding_class"
                ].endswith(".NamedSharding"),
                "output_sharding_uses_all_mesh_axes": set(
                    output_sharding_fact["mesh_axes"]
                )
                == {"data", "model", "pipeline"},
                "device_index_map_complete": output_sharding_fact[
                    "global_element_count"
                ]
                == int(np.prod(np.asarray(array_shape))),
                "premeasurement_checksum_exact": int(
                    premeasurement_validation["observed_checksum"]
                )
                == expected_checksum,
                "premeasurement_output_finite": bool(
                    premeasurement_validation["output_finite"]
                ),
                "checksum_exact": observed_checksum == expected_checksum,
                "output_finite": True,
                "measured_step_count": len(times),
            },
        )
        _write_runtime_sidecar(args, observed_backend=str(jax.default_backend()))
        write_hardware_inventory(
            Path(args.output_dir) / "hardware_inventory.json",
            [
                {
                    "id": int(device.id),
                    "process_index": int(device.process_index),
                    "platform": str(device.platform),
                    "device_kind": str(device.device_kind),
                }
                for device in global_devices
            ],
        )
        write_parallelism_success(
            output_dir=Path(args.output_dir),
            requested=requested,
            receipt=receipt,
            step_times_ms=times,
            tokens_per_step=None,
            node_count=args.node_count,
        )
    multihost_utils.sync_global_devices("p8-jax-output-written")
    _heartbeat(args, rank, world_size, 13, "terminal")
    multihost_utils.sync_global_devices("p8-jax-terminal-heartbeat")
    jax.distributed.shutdown()
    return 0


def run_fault(args: argparse.Namespace, requested: Mapping[str, Any]) -> int:
    fault = requested.get("fault")
    if not isinstance(fault, Mapping):
        raise RuntimeError("fault request is missing")
    kind = str(fault.get("kind"))
    torch, dist, rank, _, world_size, device_index = _torch_distributed_setup(
        args, remap=kind == "remap"
    )
    seed_record = _requested_seed(requested)
    seed = int(seed_record["seed"])
    device = torch.device("cuda", device_index)
    value = torch.full(
        (1024,), float((seed % 1021) + 1) / 1024.0, device=device
    )
    for _ in range(P8_WARMUP_STEPS):
        dist.all_reduce(value)
    _heartbeat(args, rank, world_size, 2, "warmup_complete")
    dist.barrier()
    print("BENCHGUARD_MEASUREMENT step=0 phase=started", flush=True)
    if kind == "abort":
        if not 0 <= args.abort_rank < world_size:
            raise RuntimeError("abort rank is outside the live world")
        if rank == 0:
            _write_runtime_sidecar(
                args, observed_backend=str(dist.get_backend()), preinit=True
            )
        dist.barrier()
        if rank == args.abort_rank:
            print(
                "BENCHGUARD_TERMINAL_FAILURE fault=rank_abort measurement step=1",
                file=sys.stderr,
                flush=True,
            )
            os._exit(86)
        dist.all_reduce(value)
        raise RuntimeError("rank-abort peer unexpectedly completed its collective")

    times: list[float] = []
    delayed = False
    for step in range(P8_MEASURED_STEPS):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        if kind == "delay" and rank == 0 and step == 2:
            time.sleep(args.delay_seconds)
            delayed = True
        dist.all_reduce(value)
        dist.barrier()
        torch.cuda.synchronize(device)
        maximum = torch.tensor((time.perf_counter() - started) * 1000.0, device=device)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        times.append(float(maximum.item()))
        _heartbeat(
            args,
            rank,
            world_size,
            3 + step,
            "measured_step",
            step,
        )
    if kind == "delay" and rank == 0 and not delayed:
        raise RuntimeError("requested delay injection was not executed")
    receipt = {
        "schema": "benchguard.p8_fault_receipt.v1",
        "kind": kind,
        "injection_layer": "application",
        "rank": rank,
        "world_size": world_size,
        "mapped_device": f"cuda:{device_index}",
        "delay_seconds": args.delay_seconds if kind == "delay" and rank == 0 else 0.0,
        "completed": True,
        "seed_record": seed_record,
    }
    write_framework_rank_record(
        Path(args.framework_rank_record_dir), rank, receipt
    )
    dist.barrier()
    if rank == 0:
        rank_paths = _rank_record_paths(
            Path(args.framework_rank_record_dir), world_size
        )
        wait_for_paths(rank_paths)
        aggregate = {
            "schema": "benchguard.p8_fault_receipt.v1",
            "kind": kind,
            "injection_layer": "application",
            "world_size": world_size,
            "rank_receipts": [
                load_object(path, "fault rank receipt") for path in rank_paths
            ],
        }
        _write_execution_receipt(
            args,
            requested,
            framework_path={
                "framework": "pytorch",
                "version": torch.__version__,
                "apis": [
                    "torch.distributed.init_process_group",
                    "torch.distributed.all_reduce",
                    "torch.distributed.barrier",
                ],
                "operation": "application_level_collective_fault_probe",
            },
            runtime_facts={
                "seed_record": seed_record,
                "fault_kind": kind,
                "rank_receipt_count": len(aggregate["rank_receipts"]),
                "operation_units": {
                    "local_vector_elements": 1024,
                    "global_vector_elements": 1024 * world_size,
                    "collective": "all_reduce",
                },
            },
            assertions={
                "all_ranks_completed": True,
                "collective_output_finite": bool(torch.isfinite(value).all().item()),
                "measured_step_count": len(times),
            },
        )
        _write_runtime_sidecar(args, observed_backend=str(dist.get_backend()))
        write_nonframework_success(
            output_dir=Path(args.output_dir),
            requested=requested,
            receipt_name="fault_receipt.json",
            receipt=aggregate,
            step_times_ms=times,
            node_count=args.node_count,
        )
    dist.barrier()
    _heartbeat(args, rank, world_size, 13, "terminal")
    dist.barrier()
    dist.destroy_process_group()
    return 0


def _capability_receipt(
    adapter: str,
    version: str,
    apis: Mapping[str, bool],
    devices: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not apis or not all(apis.values()):
        missing = sorted(name for name, available in apis.items() if not available)
        raise RuntimeError(f"required framework APIs are unavailable: {missing}")
    if not devices:
        raise RuntimeError("capability environment exposes no accelerator")
    return {
        "schema": "benchguard.p8_capability_receipt.v1",
        "adapter": adapter,
        "framework_version": version,
        "python_version": platform.python_version(),
        "apis": dict(apis),
        "accelerator_available": True,
    }


def _capability_fsdp2_smoke(
    args: argparse.Namespace,
    rank: int,
    local_rank: int,
    world_size: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, fully_shard
    import torch.nn as nn

    if world_size != 4 or torch.cuda.device_count() < world_size:
        raise RuntimeError("FSDP2 E0 requires four local accelerator ranks")
    apis = {
        "fully_shard": callable(fully_shard),
        "unshard": callable(getattr(FSDPModule, "unshard", None)),
        "reshard": callable(getattr(FSDPModule, "reshard", None)),
        "forward_prefetch": callable(
            getattr(FSDPModule, "set_modules_to_forward_prefetch", None)
        ),
    }
    devices = _torch_inventory(torch)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl")
    _heartbeat(args, rank, world_size, 1, "post_init")
    try:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("shard",))
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).to(device)
        fully_shard(model[0], mesh=mesh, reshard_after_forward=True)
        fully_shard(model[1], mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, reshard_after_forward=True)
        if not isinstance(model, FSDPModule):
            raise RuntimeError("FSDP2 E0 did not install FSDPModule")
        model[0].set_modules_to_forward_prefetch([model[1]])
        parameter_placements = _placement_records(list(model.parameters()))
        model[0].unshard(async_op=False)
        torch.cuda.synchronize(device)
        model[0].reshard()
        inputs = torch.full(
            (2, 8), float((seed % 251) + 1) / 256.0, device=device
        )
        model(inputs).float().square().mean().backward()
        torch.cuda.synchronize(device)
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if not gradients:
            raise RuntimeError("FSDP2 E0 produced no gradients")
        gradient_placements = _placement_records(gradients)
        dist.barrier()
        smoke = {
            "kind": "fsdp2_lifecycle_forward_backward",
            "backend": str(dist.get_backend()),
            "parameter_placements": parameter_placements,
            "gradient_placements": gradient_placements,
            "unshard_completed": True,
            "reshard_completed": True,
            "forward_prefetch_configured": True,
            "accelerator_operation_completed": True,
        }
        return (
            _capability_receipt("pytorch_fsdp2", torch.__version__, apis, devices),
            devices,
            smoke,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _capability_megatron_smoke(
    args: argparse.Namespace,
    rank: int,
    local_rank: int,
    world_size: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state

    if world_size != 4 or torch.cuda.device_count() < world_size:
        raise RuntimeError("Megatron-Core E0 requires four local accelerator ranks")
    names = (
        "initialize_model_parallel",
        "get_tensor_model_parallel_group",
        "get_pipeline_model_parallel_group",
        "get_context_parallel_group",
        "get_data_parallel_group",
        "get_expert_model_parallel_group",
        "get_expert_data_parallel_group",
    )
    apis = {name: callable(getattr(parallel_state, name, None)) for name in names}
    devices = _torch_inventory(torch)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl")
    _heartbeat(args, rank, world_size, 1, "post_init")
    model_parallel_initialized = False
    try:
        initialize = getattr(parallel_state, "initialize_model_parallel", None)
        if not callable(initialize):
            raise RuntimeError("Megatron-Core lacks initialize_model_parallel")
        parameters = inspect.signature(initialize).parameters
        for name in ("pipeline_model_parallel_size", "context_parallel_size"):
            if name not in parameters:
                raise RuntimeError(f"Megatron-Core lacks required initializer field {name}")
        _call_with_supported_kwargs(
            initialize,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            order="tp-cp-ep-dp-pp",
            create_gloo_process_groups=False,
            distributed_timeout_minutes=1,
        )
        model_parallel_initialized = True
        bindings = _megatron_group_bindings(parallel_state, "megatron_dense")
        groups = {
            name: [int(rank) for rank in dist.get_process_group_ranks(group)]
            for name, group in bindings.items()
        }
        sizes = {name: len(ranks) for name, ranks in groups.items()}
        expected_sizes = {
            "attention.tensor": 1,
            "attention.pipeline": 2,
            "attention.context": 2,
        }
        if sizes != expected_sizes:
            raise RuntimeError(
                f"Megatron-Core E0 reduced group sizes disagree: {sizes}"
            )
        elapsed_ms, collectives = _megatron_collective_cycle(
            torch, dist, bindings, device, seed
        )
        dist.barrier()
        smoke = {
            "kind": "megatron_core_reduced_1x2x2",
            "backend": str(dist.get_backend()),
            "groups": groups,
            "group_sizes": sizes,
            "collectives": collectives,
            "collective_time_ms": elapsed_ms,
            "accelerator_operation_completed": True,
        }
        version = importlib.metadata.version("megatron-core")
        return (
            _capability_receipt("megatron_core", version, apis, devices),
            devices,
            smoke,
        )
    finally:
        destroy = getattr(parallel_state, "destroy_model_parallel", None)
        if model_parallel_initialized and callable(destroy):
            destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


def _capability_jax_smoke(
    args: argparse.Namespace, rank: int, world_size: int, seed: int
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    import jax
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    if world_size != 4 or args.coordinator_address is None:
        raise RuntimeError("JAX E0 requires four ranks and a coordinator")
    apis = {
        "distributed_initialize": callable(jax.distributed.initialize),
        "mesh": inspect.isclass(Mesh),
        "named_sharding": inspect.isclass(NamedSharding),
    }
    jax.distributed.initialize(
        coordinator_address=args.coordinator_address,
        num_processes=world_size,
        process_id=rank,
        local_device_ids=[0],
    )
    _heartbeat(args, rank, world_size, 1, "post_init")
    try:
        if jax.process_count() != world_size or jax.process_index() != rank:
            raise RuntimeError("JAX E0 distributed identity differs from Slurm")
        devices = sorted(
            jax.devices(), key=lambda device: (device.process_index, device.id)
        )
        if len(devices) != world_size or len(jax.local_devices()) != 1:
            raise RuntimeError("JAX E0 requires one accelerator per process")
        backend = jax.default_backend()
        if backend not in {"gpu", "cuda"}:
            raise RuntimeError(f"JAX E0 resolved non-accelerator backend {backend!r}")
        mesh = Mesh(np.asarray(devices, dtype=object).reshape((2, 2)), ("data", "model"))
        sharding = NamedSharding(mesh, PartitionSpec("data", "model"))
        array_shape = (4, 4)

        def local_value(index: tuple[slice, ...]) -> Any:
            local_shape = tuple(
                int(
                    (array_shape[dimension] if part.stop is None else part.stop)
                    - (0 if part.start is None else part.start)
                )
                for dimension, part in enumerate(index)
            )
            value = float((seed % 251) + 1) / 256.0
            return np.full(local_shape, value, dtype=np.float32)

        value = jax.make_array_from_callback(array_shape, sharding, local_value)
        operation = jax.jit(lambda item: item + 1.0, out_shardings=sharding)
        value = operation(value)
        value.block_until_ready()
        expected = float((seed % 251) + 1) / 256.0 + 1.0
        if not np.all(np.asarray(value.addressable_data(0)) == expected):
            raise RuntimeError("JAX E0 sharded accelerator result is incorrect")
        multihost_utils.sync_global_devices("p8-jax-e0-smoke")
        device_records = [
            {
                "id": int(device.id),
                "process_index": int(device.process_index),
                "platform": str(device.platform),
                "device_kind": str(device.device_kind),
            }
            for device in devices
        ]
        smoke = {
            "kind": "jax_distributed_2x2_sharded_operation",
            "backend": backend,
            "mesh_axes": ["data", "model"],
            "mesh_shape": [2, 2],
            "partition_spec": ["data", "model"],
            "named_sharding_device_ids": sorted(
                int(device.id) for device in sharding.device_set
            ),
            "accelerator_operation_completed": True,
        }
        return (
            _capability_receipt("jax_xla", jax.__version__, apis, device_records),
            device_records,
            smoke,
        )
    finally:
        jax.distributed.shutdown()


def run_capability(args: argparse.Namespace, requested: Mapping[str, Any]) -> int:
    rank, local_rank, world_size, _ = rank_context()
    adapter = str(requested.get("capability_adapter"))
    if adapter not in {"pytorch_fsdp2", "megatron_core", "jax_xla"}:
        raise RuntimeError(f"unknown capability adapter {adapter!r}")
    single_device_task = adapter == "jax_xla"
    write_preinit_rank_record(
        Path(args.rank_record_dir),
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device="cuda:0" if single_device_task else f"cuda:{local_rank}",
        accelerator={
            "kind": "cuda",
            "backend": "xla" if single_device_task else "nccl",
            "probe": "pre_framework_import",
        },
    )
    if world_size != 4:
        raise RuntimeError("E0 capability requires exactly four local ranks")
    seed_record = _requested_seed(requested)
    seed = int(seed_record["seed"])
    started = time.perf_counter()
    if adapter == "pytorch_fsdp2":
        receipt, devices, smoke = _capability_fsdp2_smoke(
            args, rank, local_rank, world_size, seed
        )
    elif adapter == "megatron_core":
        receipt, devices, smoke = _capability_megatron_smoke(
            args, rank, local_rank, world_size, seed
        )
    else:
        receipt, devices, smoke = _capability_jax_smoke(
            args, rank, world_size, seed
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    _heartbeat(args, rank, world_size, 2, "warmup_complete")
    _heartbeat(args, rank, world_size, 3, "measured_step", 0)
    rank_receipt = {
        "schema": "benchguard.p8_capability_rank_receipt.v1",
        "rank": rank,
        "local_rank": local_rank,
        "elapsed_ms": elapsed_ms,
        "capability": receipt,
        "runtime_smoke": smoke,
        "devices": devices,
        "seed_record": seed_record,
    }
    write_framework_rank_record(
        Path(args.framework_rank_record_dir), rank, rank_receipt
    )
    if rank == 0:
        rank_paths = _rank_record_paths(
            Path(args.framework_rank_record_dir), world_size
        )
        wait_for_paths(rank_paths)
        rank_receipts = [
            load_object(path, "capability rank receipt") for path in rank_paths
        ]
        if any(
            record["seed_record"] != seed_record
            or record["runtime_smoke"]["backend"] != smoke["backend"]
            for record in rank_receipts
        ):
            raise RuntimeError("capability ranks disagree on seed or observed backend")
        aggregate = {
            "schema": "benchguard.p8_capability_receipt.v1",
            "adapter": adapter,
            "world_size": world_size,
            "rank_receipts": rank_receipts,
        }
        _write_execution_receipt(
            args,
            requested,
            framework_path={
                "framework": adapter,
                "version": str(receipt["framework_version"]),
                "apis": sorted(str(name) for name in receipt["apis"]),
                "operation": str(smoke["kind"]),
            },
            runtime_facts={
                "seed_record": seed_record,
                "rank_smoke_receipts": [
                    record["runtime_smoke"] for record in rank_receipts
                ],
            },
            assertions={
                "all_required_apis_available": True,
                "all_ranks_completed_runtime_smoke": True,
                "measured_step_count": 1,
            },
        )
        _write_runtime_sidecar(
            args, observed_backend=str(smoke["backend"])
        )
        inventory = [
            {"rank": record["rank"], **device}
            for record in rank_receipts
            for device in record["devices"]
        ]
        write_hardware_inventory(
            Path(args.output_dir) / "hardware_inventory.json", inventory
        )
        write_nonframework_success(
            output_dir=Path(args.output_dir),
            requested=requested,
            receipt_name="capability_receipt.json",
            receipt=aggregate,
            step_times_ms=[
                max(float(record["elapsed_ms"]) for record in rank_receipts)
            ],
            node_count=args.node_count,
        )
    _heartbeat(args, rank, world_size, 4, "terminal")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("capability", "fsdp2", "megatron_dense", "megatron_moe", "jax_mesh", "fault"),
        required=True,
    )
    parser.add_argument("--requested-config", required=True, type=Path)
    parser.add_argument("--config-id", required=True)
    parser.add_argument("--repeat-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rank-record-dir", required=True, type=Path)
    parser.add_argument("--framework-rank-record-dir", required=True, type=Path)
    parser.add_argument("--node-count", required=True, type=int)
    parser.add_argument("--coordinator-address")
    parser.add_argument("--delay-seconds", type=float, default=3.0)
    parser.add_argument("--abort-rank", type=int, default=7)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    requested = load_object(args.requested_config, "P8 requested configuration")
    rank, _, world_size, _ = rank_context()
    validate_requested_identity(
        requested,
        mode=args.mode,
        config_id=args.config_id,
        repeat_id=args.repeat_id,
        world_size=world_size,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _requested_seed(requested)
    _heartbeat(args, rank, world_size, 0, "pre_init")
    try:
        if args.mode == "capability":
            result = run_capability(args, requested)
        elif args.mode == "fsdp2":
            result = run_fsdp2(args, requested)
        elif args.mode in {"megatron_dense", "megatron_moe"}:
            result = run_megatron(args, requested)
        elif args.mode == "jax_mesh":
            result = run_jax(args, requested)
        else:
            result = run_fault(args, requested)
    except Exception as exc:
        print(
            "BENCHGUARD_TERMINAL_FAILURE "
            f"exception={type(exc).__name__} message={exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    if rank == 0:
        print(
            f"BENCHGUARD_RUN_COMPLETE config={args.config_id} repeat={args.repeat_id}",
            flush=True,
        )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
