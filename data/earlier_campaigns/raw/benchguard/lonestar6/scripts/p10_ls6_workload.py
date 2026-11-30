#!/usr/bin/env python3
"""Run the frozen BenchGuard W-small DDP workload on Lonestar6 A100 nodes.

This module contains scientific workload logic only.  Site submission policy,
SU admission, result analysis, and certificate compilation remain separate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from p10_ls6_common import (
    P10Error,
    canonical_ls6_compute_hostname,
    physical_directory,
    read_strict_object,
    require_ls6_scheduler_hosts,
    require_sha256,
    sha256_file,
    write_once_json,
)
from p10_ls6_protocol import find_cell, load_protocol
from p10_ls6_prepare_request import build_request
from p10_ls6_environment import capture_environment


MODEL_PARAMETER_COUNT = 27_312_128
LOCAL_RANKS_PER_NODE = 3
LAYER_NORM_EPS = 1e-5
RANK_RECORD_SCHEMA = "benchguard.p10.ls6.rank-record.v1"
RANK_METRICS_SCHEMA = "benchguard.p10.ls6.rank-metrics.v1"
RAW_METRICS_SCHEMA = "benchguard.p10.ls6.raw-metrics.v1"
WORKLOAD_MANIFEST_SCHEMA = "benchguard.p10.ls6.workload-manifest.v1"
HARNESS_RESULT_SCHEMA = "benchguard.p10.ls6.harness-result.v1"
MEASUREMENT_BOUNDARY = "device-synchronized-full-training-step-v1"
ATTEMPT_RE = re.compile(r"^p10_ls6_[A-Za-z0-9][A-Za-z0-9_.-]{0,126}[A-Za-z0-9]$")


class TransformerBlock(nn.Module):
    """The unchanged transformer block used by the released W-small workload."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(
            hidden_size, eps=LAYER_NORM_EPS, elementwise_affine=True, bias=True
        )
        self.attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=0.0,
            bias=True,
            add_bias_kv=False,
            add_zero_attn=False,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(
            hidden_size, eps=LAYER_NORM_EPS, elementwise_affine=True, bias=True
        )
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio, bias=True)
        self.act = nn.GELU(approximate="none")
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size, bias=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(value)
        attention, _ = self.attn(normalized, normalized, normalized, need_weights=False)
        value = value + attention
        normalized = self.norm2(value)
        return value + self.fc2(self.act(self.fc1(normalized)))


class TinyTransformerLM(nn.Module):
    """Exact 27,312,128-parameter W-small model at the registered dimensions."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: int,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, num_heads, mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(
            hidden_size, eps=LAYER_NORM_EPS, elementwise_affine=True, bias=True
        )
        self.head = nn.Linear(hidden_size, vocab_size, bias=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        value = self.embed(tokens)
        for block in self.blocks:
            value = block(value)
        return self.head(self.norm(value))


def loss_fn(
    logits: torch.Tensor, targets: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    """Compute the released FP32 cross-entropy over BF16-autocast logits."""

    return nn.functional.cross_entropy(
        logits.float().view(-1, vocab_size),
        targets.view(-1),
        weight=None,
        size_average=None,
        ignore_index=-100,
        reduce=None,
        reduction="mean",
        label_smoothing=0.0,
    )


def parameter_count(module: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""

    return sum(parameter.numel() for parameter in module.parameters())


def registered_model_config(workload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the nested model object that the capsule workload hash must bind."""

    return deepcopy(dict(workload["model"]))


def registered_ddp_config(workload: Mapping[str, Any]) -> dict[str, Any]:
    """Return every explicitly selected DDP setting that can affect execution."""

    return deepcopy(dict(workload["ddp_profile"]))


def wrap_distributed_model(
    model: nn.Module, *, ddp_constructor: Any | None = None
) -> nn.Module:
    """Apply the registered DDP call without silently selecting nondefault options."""

    if ddp_constructor is None:
        from torch.nn.parallel import DistributedDataParallel

        ddp_constructor = DistributedDataParallel
    return ddp_constructor(model)


def _json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


def resolved_optimizer_config(
    optimizer: torch.optim.Optimizer, workload: Mapping[str, Any]
) -> dict[str, Any]:
    """Capture the complete resolved AdamW defaults without inferring from a label."""

    defaults = {key: _json_value(value) for key, value in optimizer.defaults.items()}
    observed = {
        "class": f"torch.optim.{type(optimizer).__name__}",
        "lr": defaults.get("lr"),
        "betas": defaults.get("betas"),
        "eps": defaults.get("eps"),
        "weight_decay": defaults.get("weight_decay"),
        "amsgrad": defaults.get("amsgrad"),
        "maximize": defaults.get("maximize"),
        "foreach": defaults.get("foreach"),
        "capturable": defaults.get("capturable"),
        "differentiable": defaults.get("differentiable"),
        "fused": defaults.get("fused"),
    }
    registered = workload["optimizer_profile"]
    for name, value in observed.items():
        if registered.get(name) != value:
            raise P10Error(
                f"resolved optimizer differs at {name}", code="WORKLOAD_DRIFT"
            )
    return {
        "class": observed["class"],
        "defaults": defaults,
        "matches_registered_profile": True,
    }


def registered_dataset_config(
    workload: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    """Describe the deterministic rank-local synthetic token stream."""

    return {"profile": deepcopy(dict(workload["synthetic_data"])), "base_seed": seed}


def generate_synthetic_batch(
    *,
    generator: torch.Generator,
    device: torch.device,
    batch_size: int,
    sequence_length: int,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the exact frozen rank-local input and target tensors."""

    shape = (batch_size, sequence_length)
    inputs = torch.randint(
        0,
        vocab_size,
        shape,
        generator=generator,
        dtype=torch.int64,
        layout=torch.strided,
        device=device,
        requires_grad=False,
        pin_memory=False,
    )
    targets = torch.randint(
        0,
        vocab_size,
        shape,
        generator=generator,
        dtype=torch.int64,
        layout=torch.strided,
        device=device,
        requires_grad=False,
        pin_memory=False,
    )
    return inputs, targets


def parse_nvidia_smi_inventory(text: str) -> list[dict[str, Any]]:
    """Parse the fixed nvidia-smi CSV query used before process-group setup."""

    rows: list[dict[str, Any]] = []
    for raw in csv.reader(text.splitlines()):
        cells = [cell.strip() for cell in raw]
        if len(cells) != 5:
            raise P10Error("nvidia-smi inventory row has five required fields", code="GPU_MAP")
        index_text, uuid, pci_bus_id, name, memory_mib_text = cells
        try:
            index = int(index_text)
            memory_mib = float(memory_mib_text)
        except ValueError as exc:
            raise P10Error("nvidia-smi inventory contains a nonnumeric field", code="GPU_MAP") from exc
        if (
            index < 0
            or not uuid.startswith("GPU-")
            or not pci_bus_id
            or "A100" not in name
            or not math.isfinite(memory_mib)
            or memory_mib <= 0
        ):
            raise P10Error("nvidia-smi inventory does not identify a usable A100", code="GPU_MAP")
        rows.append(
            {
                "physical_index": index,
                "uuid": uuid,
                "pci_bus_id": pci_bus_id.casefold(),
                "name": name,
                "total_memory_bytes": int(memory_mib * 1024 * 1024),
            }
        )
    if not rows or len({row["physical_index"] for row in rows}) != len(rows):
        raise P10Error("nvidia-smi inventory is empty or has duplicate indices", code="GPU_MAP")
    if len({row["uuid"] for row in rows}) != len(rows):
        raise P10Error("nvidia-smi inventory has duplicate UUIDs", code="GPU_MAP")
    return sorted(rows, key=lambda row: row["physical_index"])


def select_visible_gpu(
    inventory: Sequence[Mapping[str, Any]],
    *,
    cuda_visible_devices: str | None,
    cuda_ordinal: int,
    visible_device_count: int,
) -> dict[str, Any]:
    """Bind one process-local CUDA ordinal to one physical GPU without guessing."""

    if visible_device_count != 3 or cuda_ordinal not in {0, 1, 2}:
        raise P10Error("P10 requires CUDA ordinals 0, 1, and 2 on every node", code="GPU_MAP")
    by_index = {int(row["physical_index"]): dict(row) for row in inventory}
    by_uuid = {str(row["uuid"]): dict(row) for row in inventory}
    if cuda_visible_devices is None or not cuda_visible_devices.strip():
        ordered = [by_index[index] for index in sorted(by_index)]
    else:
        tokens = [token.strip() for token in cuda_visible_devices.split(",")]
        if len(tokens) != visible_device_count or any(not token for token in tokens):
            raise P10Error("CUDA_VISIBLE_DEVICES does not match the visible CUDA count", code="GPU_MAP")
        ordered = []
        for token in tokens:
            if token.isdecimal():
                physical_index = int(token)
                if physical_index not in by_index:
                    raise P10Error("CUDA_VISIBLE_DEVICES names an absent index", code="GPU_MAP")
                ordered.append(by_index[physical_index])
            elif token in by_uuid:
                ordered.append(by_uuid[token])
            else:
                raise P10Error("CUDA_VISIBLE_DEVICES cannot be bound to full GPU UUIDs", code="GPU_MAP")
    if len(ordered) != visible_device_count or len({row["uuid"] for row in ordered}) != 3:
        raise P10Error("visible CUDA devices do not identify three unique A100s", code="GPU_MAP")
    return dict(ordered[cuda_ordinal])


def capture_gpu_identity(local_rank: int) -> dict[str, Any]:
    """Resolve a CUDA ordinal to A100 UUID and PCI BDF before NCCL initialization."""

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        raise P10Error("CUDA and NCCL are required for the LS6 workload", code="GPU_MAP")
    count = int(torch.cuda.device_count())
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=30,
        check=False,
        shell=False,
    )
    if query.returncode != 0 or query.stderr.strip():
        raise P10Error("nvidia-smi could not produce an unambiguous inventory", code="GPU_MAP")
    selected = select_visible_gpu(
        parse_nvidia_smi_inventory(query.stdout),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_ordinal=local_rank,
        visible_device_count=count,
    )
    torch_name = str(torch.cuda.get_device_name(local_rank))
    if "A100" not in torch_name or torch_name != selected["name"]:
        raise P10Error("Torch and nvidia-smi disagree on the selected A100", code="GPU_MAP")
    selected["cuda_ordinal"] = local_rank
    selected["visible_device_count"] = count
    return selected


def _read_sysfs(path: Path) -> str | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def capture_interconnect(
    root: Path = Path("/sys/class/infiniband"),
    network_root: Path = Path("/sys/class/net"),
) -> dict[str, Any]:
    """Capture all available InfiniBand port states without naming an HCA."""

    devices: list[dict[str, Any]] = []
    hca_interfaces: dict[str, list[str]] = {}
    if root.is_dir():
        for device_path in sorted(root.iterdir(), key=lambda path: path.name):
            ports: list[dict[str, Any]] = []
            ports_root = device_path / "ports"
            if ports_root.is_dir():
                for port_path in sorted(ports_root.iterdir(), key=lambda path: path.name):
                    if not port_path.name.isdecimal():
                        continue
                    ports.append(
                        {
                            "port": int(port_path.name),
                            "state": _read_sysfs(port_path / "state"),
                            "physical_state": _read_sysfs(port_path / "phys_state"),
                            "rate": _read_sysfs(port_path / "rate"),
                            "link_layer": _read_sysfs(port_path / "link_layer"),
                        }
                    )
            net_root = device_path / "device" / "net"
            mapped = (
                sorted(path.name for path in net_root.iterdir())
                if net_root.is_dir()
                else []
            )
            hca_interfaces[device_path.name] = mapped
            devices.append(
                {"name": device_path.name, "network_interfaces": mapped, "ports": ports}
            )
    try:
        interface_names = sorted(name for _, name in socket.if_nameindex())
    except OSError:
        interface_names = []
    interfaces: list[dict[str, Any]] = []
    for name in interface_names:
        interface_path = network_root / name
        interfaces.append(
            {
                "name": name,
                "operstate": _read_sysfs(interface_path / "operstate"),
                "mapped_infiniband_devices": sorted(
                    hca
                    for hca, names in hca_interfaces.items()
                    if name in names
                ),
            }
        )
    return {"infiniband_devices": devices, "network_interfaces": interfaces}


def capture_cpu_affinity() -> list[int]:
    """Return the CPU identifiers assigned to this rank."""

    if not hasattr(os, "sched_getaffinity"):
        raise P10Error("CPU affinity introspection is unavailable", code="RANK_CLOSURE")
    values = sorted(int(value) for value in os.sched_getaffinity(0))
    if not values:
        raise P10Error("rank has an empty CPU affinity", code="RANK_CLOSURE")
    return values


def _environment_evidence() -> dict[str, str | None]:
    names = (
        "CUDA_VISIBLE_DEVICES",
        "NCCL_DEBUG",
        "NCCL_DEBUG_FILE",
        "NCCL_DEBUG_SUBSYS",
        "NCCL_IB_DISABLE",
        "NCCL_IB_HCA",
        "NCCL_SOCKET_IFNAME",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "PMI_RANK",
        "SLURM_PROCID",
        "SLURM_JOB_ID",
        "SLURM_JOB_NODELIST",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_QOS",
        "BENCHGUARD_P10_NODE_RANK",
        "PYTHONNOUSERSITE",
        "OMP_NUM_THREADS",
        "BENCHGUARD_P10_COMPUTE_ENVIRONMENT_PATH",
        "BENCHGUARD_P10_COMPUTE_ENVIRONMENT_SHA256",
    )
    return {name: os.environ.get(name) for name in names}


def _required_runtime_integer(name: str) -> int:
    raw = os.environ.get(name)
    try:
        value = int(raw) if raw is not None else -1
    except ValueError as exc:
        raise P10Error(f"{name} is not an integer", code="RANK_CLOSURE") from exc
    if value < 0:
        raise P10Error(f"{name} is missing or negative", code="RANK_CLOSURE")
    return value


def validate_rank_ownership(
    *,
    rank: int,
    local_rank: int,
    node_rank: int,
    hostname: str,
    expected_hosts: Sequence[str],
) -> None:
    """Require node k to own exactly global ranks 3k through 3k+2."""

    if (
        local_rank not in {0, 1, 2}
        or node_rank < 0
        or node_rank >= len(expected_hosts)
    ):
        raise P10Error("rank does not satisfy registered node ownership", code="RANK_CLOSURE")
    try:
        canonical_hostname = canonical_ls6_compute_hostname(
            hostname, expected_hosts, code="RANK_CLOSURE"
        )
    except P10Error as exc:
        raise P10Error(
            "rank does not satisfy registered node ownership", code="RANK_CLOSURE"
        ) from exc
    if (
        expected_hosts[node_rank] != canonical_hostname
        or rank != LOCAL_RANKS_PER_NODE * node_rank + local_rank
    ):
        raise P10Error("rank does not satisfy registered node ownership", code="RANK_CLOSURE")


def _validate_attempt_id(value: str) -> str:
    if not ATTEMPT_RE.fullmatch(value):
        raise P10Error("attempt id is not a canonical P10 identifier", code="UNSAFE_PATH")
    return value


def find_registered_run(
    protocol: Mapping[str, Any], cell_id: str, run_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one exact scheduled run and reject ambiguous or replay-only cells."""

    cell = find_cell(protocol, cell_id)
    matches = [run for run in cell["runs"] if run.get("run_id") == run_id]
    if len(matches) != 1:
        raise P10Error(f"registered run lookup returned {len(matches)} rows: {run_id}")
    if cell["kind"] == "replay":
        raise P10Error("the verifier replay cell cannot execute W-small")
    return cell, dict(matches[0])


def validate_bound_request(
    *,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    cell_id: str,
    run_id: str,
    path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Require the exact protocol-derived request selected by the sealed bundle."""

    request_digest = require_sha256(expected_sha256, "request digest")
    request = read_strict_object(path, expected_sha256=request_digest)
    binding = request.get("p10_binding")
    if not isinstance(binding, Mapping):
        raise P10Error("run request lacks its P10 binding", code="REQUEST_INVALID")
    attempt = binding.get("attempt")
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt <= 0:
        raise P10Error("run request has an invalid attempt", code="REQUEST_INVALID")
    expected = build_request(
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        cell_id=cell_id,
        run_id=run_id,
        attempt=attempt,
    )
    if request != expected:
        raise P10Error(
            "sealed run request differs from the protocol-derived request",
            code="REQUEST_INVALID",
        )
    return request


def validate_runtime_profile(
    protocol: Mapping[str, Any], run: Mapping[str, Any], run_dir: Path
) -> dict[str, str]:
    """Reject unregistered NCCL, rendezvous, or software-stack settings."""

    design = protocol["design"]
    runtime = design["runtime"]
    expected = dict(runtime["common_env"])
    assigned = run["assigned_transport"]
    if assigned == "rdma":
        expected.update(runtime["rdma_env"])
    elif assigned == "socket":
        expected.update(runtime["socket_env"])
    elif assigned == "not_applicable":
        expected.update(runtime["rdma_env"])
    else:
        raise P10Error("run has an unsupported transport assignment")
    expected["NCCL_DEBUG_FILE"] = str(
        run_dir / str(runtime["nccl_debug_file_template"])
    )
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise P10Error(
                f"runtime environment differs at {name}", code="RUNTIME_PROFILE_DRIFT"
            )
    controlled = {
        name
        for name in os.environ
        if name.startswith("NCCL_") or name.startswith("TORCH_NCCL_")
    }
    if controlled != set(expected):
        raise P10Error(
            "runtime contains unregistered NCCL environment variables",
            code="RUNTIME_PROFILE_DRIFT",
        )
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        raise P10Error("Python user-site isolation is not active", code="RUNTIME_PROFILE_DRIFT")
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise P10Error("OMP_NUM_THREADS differs from the sealed value", code="RUNTIME_PROFILE_DRIFT")
    forbidden_exact = {
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "LD_PRELOAD",
        "GLIBC_TUNABLES",
        "MALLOC_CONF",
    }
    forbidden_prefixes = (
        "MKL_",
        "OPENBLAS_",
        "NUMEXPR_",
        "VECLIB_",
        "BLIS_",
        "KMP_",
        "TCMALLOC_",
        "PYTORCH_",
        "MALLOC_",
    )
    unexpected = sorted(
        name
        for name in os.environ
        if name in forbidden_exact
        or name.startswith(forbidden_prefixes)
        or (name.startswith("OMP_") and name != "OMP_NUM_THREADS")
        or (
            name.startswith("CUDA_")
            and name not in {"CUDA_VISIBLE_DEVICES"}
        )
    )
    if unexpected:
        raise P10Error(
            "runtime contains unregistered library, allocator, or thread controls: "
            + ",".join(unexpected),
            code="RUNTIME_PROFILE_DRIFT",
        )
    port_text = os.environ.get("MASTER_PORT", "")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise P10Error("MASTER_PORT is not an integer", code="RUNTIME_PROFILE_DRIFT") from exc
    if not runtime["port_min"] <= port <= runtime["port_max"]:
        raise P10Error("MASTER_PORT is outside the registered range", code="RUNTIME_PROFILE_DRIFT")
    if not os.environ.get("MASTER_ADDR", "").strip():
        raise P10Error("MASTER_ADDR is absent", code="RUNTIME_PROFILE_DRIFT")
    site = design["site"]
    if platform.python_version() != site["python_module"].removeprefix("python/"):
        raise P10Error("Python version differs from the registered module")
    if str(torch.__version__).split("+", maxsplit=1)[0] != site["torch_version"]:
        raise P10Error("PyTorch version differs from the registered stack")
    expected_cuda = site["cuda_module"].removeprefix("cuda/")
    if str(torch.version.cuda) != expected_cuda:
        raise P10Error("PyTorch CUDA runtime differs from the registered module")
    environment_path = os.environ.get("BENCHGUARD_P10_COMPUTE_ENVIRONMENT_PATH")
    environment_sha256 = os.environ.get("BENCHGUARD_P10_COMPUTE_ENVIRONMENT_SHA256")
    if not environment_path or not environment_sha256:
        raise P10Error("compute scientific environment binding is absent")
    expected_environment = read_strict_object(
        Path(environment_path),
        expected_sha256=require_sha256(
            environment_sha256, "compute environment digest"
        ),
    )
    observed_environment = capture_environment(
        design,
        design_sha256=str(protocol["seed_basis_sha256"]),
        scope="compute",
    )
    if (
        expected_environment.get("scientific_projection")
        != observed_environment.get("scientific_projection")
    ):
        raise P10Error(
            "rank scientific environment differs from allocation capture",
            code="ENVIRONMENT_MISMATCH",
        )
    return expected


def _ensure_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(path, 0o700)
    return physical_directory(path, "P10 workload directory")


def build_rank_record(
    *,
    attempt_id: str,
    protocol_sha256: str,
    phase: str,
    rank: int,
    local_rank: int,
    node_rank: int,
    world_size: int,
    node_count: int,
    gpu: Mapping[str, Any],
    cpu_affinity: Sequence[int],
    interconnect: Mapping[str, Any],
    backend: str,
    collective: Mapping[str, Any],
    lifecycle: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the common physical-rank record consumed by closure and transport."""

    hostname = socket.gethostname()
    return {
        "schema_version": RANK_RECORD_SCHEMA,
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "phase": phase,
        "rank": rank,
        "global_rank": rank,
        "local_rank": local_rank,
        "node_rank": node_rank,
        "world_size": world_size,
        "node_count": node_count,
        "hostname": hostname,
        "fqdn": socket.getfqdn(),
        "backend": backend,
        "cuda_ordinal": local_rank,
        "gpu_uuid": gpu["uuid"],
        "pci_bus_id": gpu["pci_bus_id"],
        "cpu_affinity": list(cpu_affinity),
        "visible_device_count": gpu["visible_device_count"],
        "device_name": gpu["name"],
        "accelerator": {
            "kind": "cuda",
            "backend": "nccl",
            "pid": os.getpid(),
            "ordinal": local_rank,
            "uuid": gpu["uuid"],
            "pci_bus_id": gpu["pci_bus_id"],
            "visible_device_count": gpu["visible_device_count"],
            "device_name": gpu["name"],
            "total_memory_bytes": gpu["total_memory_bytes"],
        },
        "interconnect": deepcopy(dict(interconnect)),
        "collective": deepcopy(dict(collective)),
        "lifecycle": deepcopy(dict(lifecycle)),
        "environment": _environment_evidence(),
    }


def build_supervisor_rank_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project rich P10 evidence into the frozen P6 supervisor rank schema."""

    if record.get("phase") != "pre_process_group_init":
        raise P10Error(
            "only a pre-initialization record can feed the supervisor projection",
            code="RANK_CLOSURE",
        )
    return {
        "phase": "pre_process_group_init",
        "rank": record["rank"],
        "local_rank": record["local_rank"],
        "hostname": record["hostname"],
        "device": record["gpu_uuid"],
        "world_size": record["world_size"],
        "accelerator": {
            "backend": "nccl",
            "cuda_ordinal": record["cuda_ordinal"],
            "device_name": record["device_name"],
            "gpu_uuid": record["gpu_uuid"],
            "pci_bus_id": record["pci_bus_id"],
            "pid": record["accelerator"]["pid"],
        },
    }


def minimal_rank_record(
    *,
    attempt_id: str,
    protocol_sha256: str,
    rank: int,
    local_rank: int,
    node_rank: int,
    world_size: int,
    node_count: int,
) -> dict[str, Any]:
    """Bind failure evidence to the request before fallible GPU discovery."""

    hostname = socket.gethostname()
    return {
        "schema_version": RANK_RECORD_SCHEMA,
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "phase": "rank_process_started",
        "rank": rank,
        "global_rank": rank,
        "local_rank": local_rank,
        "node_rank": node_rank,
        "world_size": world_size,
        "node_count": node_count,
        "hostname": hostname,
        "fqdn": socket.getfqdn(),
        "backend": "uninitialized",
        "cuda_ordinal": local_rank,
        "gpu_uuid": None,
        "pci_bus_id": None,
        "cpu_affinity": [],
        "visible_device_count": None,
        "device_name": None,
        "accelerator": {
            "kind": "cuda",
            "backend": "nccl",
            "pid": os.getpid(),
            "ordinal": local_rank,
            "uuid": None,
            "pci_bus_id": None,
            "visible_device_count": None,
            "device_name": None,
            "total_memory_bytes": None,
        },
        "interconnect": {"infiniband_devices": [], "network_interfaces": []},
        "collective": {},
        "lifecycle": {
            "last_phase": "rank_process_started",
            "measurement_started": False,
            "terminal": False,
        },
        "environment": _environment_evidence(),
    }


@dataclass(slots=True)
class ExecutionState:
    """Mutable rank-local state used only to make failure finalization complete."""

    rank: int
    local_rank: int
    node_rank: int
    world_size: int
    node_count: int
    warmup_steps: list[dict[str, Any]] = field(default_factory=list)
    measured_steps: list[dict[str, Any]] = field(default_factory=list)
    base_record: dict[str, Any] | None = None
    backend: str = "uninitialized"
    collective: dict[str, Any] = field(default_factory=dict)
    measurement_started: bool = False
    sampler_receipt: dict[str, Any] | None = None
    rank_metrics_written: bool = False
    terminal_written: bool = False


class NvidiaPowerSampler:
    """The registered 250 ms sampler, active only on global rank zero's node."""

    def __init__(self, path: Path, *, collector: str, rank: int):
        self.path = path
        self.responsible = collector == "on" and rank == 0
        self.condition = collector
        self.status = (
            "armed"
            if self.responsible
            else "not_responsible" if collector == "on" else "disabled"
        )
        self.process: subprocess.Popen[bytes] | None = None
        self.handle: Any = None
        self.start_ns: int | None = None
        self.stop_ns: int | None = None
        self._receipt: dict[str, Any] | None = None

    def start(self) -> None:
        if not self.responsible:
            return
        probe = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            timeout=30,
            check=False,
            shell=False,
        )
        if probe.returncode != 0 or probe.stderr:
            raise P10Error("rank-zero nvidia-smi probe failed", code="COLLECTOR_FAILURE")
        self.handle = self.path.open("xb")
        self.start_ns = time.monotonic_ns()
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ],
            stdout=self.handle,
            stderr=subprocess.DEVNULL,
            start_new_session=False,
        )
        self.status = "sampling"

    def stop(self) -> dict[str, Any]:
        if self._receipt is not None:
            return deepcopy(self._receipt)
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
            self.stop_ns = time.monotonic_ns()
        if self.handle is not None:
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.handle.close()
        samples: list[float] = []
        if self.responsible:
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise P10Error("collector output is unavailable", code="COLLECTOR_FAILURE") from exc
            for line in lines:
                for cell in line.split(","):
                    try:
                        value = float(cell.strip())
                    except ValueError:
                        continue
                    if math.isfinite(value) and value >= 0:
                        samples.append(value)
            if not samples:
                raise P10Error("collector-on run produced no power samples", code="COLLECTOR_FAILURE")
            self.status = "captured"
        self._receipt = {
            "condition": self.condition,
            "scope": "global-rank-zero-node",
            "responsible": self.responsible,
            "status": self.status,
            "period_ms": 250,
            "hostname": socket.gethostname() if self.responsible else None,
            "sample_count": len(samples),
            "power_watts": samples,
            "collector_start_monotonic_ns": self.start_ns,
            "collector_stop_monotonic_ns": self.stop_ns,
            "artifact": self.path.name if self.responsible else None,
            "artifact_sha256": sha256_file(self.path) if self.responsible else None,
        }
        return deepcopy(self._receipt)


def _step_record(index: int, duration_ms: float, loss: float) -> dict[str, Any]:
    if not math.isfinite(duration_ms) or duration_ms <= 0 or not math.isfinite(loss):
        raise P10Error("training step produced a non-finite observation", code="RUNTIME_FAILURE")
    return {
        "index": index,
        "device_synchronized_milliseconds": duration_ms,
        "loss": loss,
    }


def reduce_maximum_memory_bytes(
    device: torch.device, *, local_bytes: int | None = None
) -> int:
    """Reduce the exact maximum allocated-byte count without float rounding."""

    value = (
        int(torch.cuda.max_memory_allocated(device))
        if local_bytes is None
        else int(local_bytes)
    )
    if value < 0:
        raise P10Error("maximum allocated memory cannot be negative")
    maximum_memory = torch.tensor([value], dtype=torch.int64, device=device)
    dist.all_reduce(maximum_memory, op=dist.ReduceOp.MAX)
    return int(maximum_memory.item())


def _rank_metrics_object(
    *, state: ExecutionState, attempt_id: str, protocol_sha256: str, outcome: str
) -> dict[str, Any]:
    return {
        "schema_version": RANK_METRICS_SCHEMA,
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "rank": state.rank,
        "global_rank": state.rank,
        "local_rank": state.local_rank,
        "node_rank": state.node_rank,
        "world_size": state.world_size,
        "node_count": state.node_count,
        "hostname": socket.gethostname(),
        "outcome": outcome,
        "warmup_steps": deepcopy(state.warmup_steps),
        "measured_steps": deepcopy(state.measured_steps),
        "measurement_boundary": MEASUREMENT_BOUNDARY,
        "claim_input": state.rank == 0 and outcome == "rank_completed",
    }


def _write_partial_rank_metrics(
    path: Path,
    *,
    state: ExecutionState,
    attempt_id: str,
    protocol_sha256: str,
    outcome: str,
) -> None:
    if state.rank_metrics_written:
        return
    write_once_json(
        path,
        _rank_metrics_object(
            state=state,
            attempt_id=attempt_id,
            protocol_sha256=protocol_sha256,
            outcome=outcome,
        ),
    )
    state.rank_metrics_written = True


def _terminal_record(
    *,
    state: ExecutionState,
    outcome: str,
    error: BaseException | None,
) -> dict[str, Any]:
    if state.base_record is None:
        raise P10Error("rank terminalization lacks its request-bound base record")
    value = deepcopy(state.base_record)
    value["phase"] = "terminal"
    value["backend"] = state.backend
    value["collective"] = deepcopy(state.collective)
    value["lifecycle"] = {
        "last_phase": outcome,
        "measurement_started": state.measurement_started,
        "warmup_steps_completed": len(state.warmup_steps),
        "measured_steps_completed": len(state.measured_steps),
        "terminal": True,
        "outcome": outcome,
        "error_type": type(error).__name__ if error is not None else None,
        "error_message_sha256": (
            hashlib.sha256(str(error).encode("utf-8", errors="replace")).hexdigest()
            if error is not None
            else None
        ),
    }
    return value


def _write_terminal(
    path: Path,
    *,
    state: ExecutionState,
    outcome: str,
    error: BaseException | None,
) -> None:
    if state.terminal_written:
        return
    write_once_json(path, _terminal_record(state=state, outcome=outcome, error=error))
    state.terminal_written = True


def _rank_paths(directory: Path, world_size: int) -> list[Path]:
    return [directory / f"rank-{rank:05d}.json" for rank in range(world_size)]


def load_expected_hosts(path: Path, expected_sha256: str) -> list[str]:
    """Load the allocation host set sealed before any scientific run."""

    record = read_strict_object(
        path,
        expected_sha256=require_sha256(expected_sha256, "expected-host digest"),
    )
    hosts = record.get("hosts")
    if (
        record.get("schema_version") != "benchguard.p10.ls6.expected-hosts.v1"
        or not isinstance(hosts, list)
    ):
        raise P10Error("expected-host receipt is invalid", code="RANK_CLOSURE")
    try:
        return require_ls6_scheduler_hosts(hosts, code="RANK_CLOSURE")
    except P10Error as exc:
        raise P10Error("expected-host receipt is invalid", code="RANK_CLOSURE") from exc


def _validate_rank_metrics(
    paths: Sequence[Path], *, world_size: int, warmup_steps: int, measured_steps: int
) -> list[dict[str, Any]]:
    if len(paths) != world_size:
        raise P10Error("rank metric path count differs from world size", code="RANK_CLOSURE")
    records: list[dict[str, Any]] = []
    for expected_rank, path in enumerate(paths):
        record = read_strict_object(path)
        if (
            record.get("rank") != expected_rank
            or record.get("global_rank") != expected_rank
            or record.get("node_rank") != expected_rank // LOCAL_RANKS_PER_NODE
            or record.get("local_rank") != expected_rank % LOCAL_RANKS_PER_NODE
            or record.get("world_size") != world_size
            or record.get("outcome") != "rank_completed"
            or len(record.get("warmup_steps", [])) != warmup_steps
            or len(record.get("measured_steps", [])) != measured_steps
        ):
            raise P10Error("rank metric closure failed", code="RANK_CLOSURE")
        records.append(record)
    return records


def build_raw_metrics(
    *,
    rank_records: Sequence[Mapping[str, Any]],
    attempt_id: str,
    protocol_sha256: str,
    run_id: str,
    repeat_id: str,
    global_tokens_per_step: int,
    power: Mapping[str, Any],
    measurement: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the raw metric object without admitting diagnostic rank timings."""

    rank_zero = rank_records[0]
    measured = rank_zero["measured_steps"]
    measured_ms = [float(item["device_synchronized_milliseconds"]) for item in measured]
    losses = [float(item["loss"]) for item in measured]
    throughputs = [global_tokens_per_step / (value / 1000.0) for value in measured_ms]
    warmup = [
        float(item["device_synchronized_milliseconds"])
        for item in rank_zero["warmup_steps"]
    ]
    return {
        "schema": "benchguard.raw_metrics.v1",
        "schema_version": RAW_METRICS_SCHEMA,
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "config_id": run_id,
        "repeat_id": repeat_id,
        "run_id": run_id,
        "authoritative_rank": 0,
        "step_time_ms": measured_ms,
        "throughput_tokens_per_s": throughputs,
        "tokens": [global_tokens_per_step for _ in measured_ms],
        "memory_bytes": [int(power["maximum_memory_bytes"])],
        "loss": losses,
        "warmup_diagnostic_milliseconds": warmup,
        "run_summary": {
            "estimator": "median",
            "median_measured_step_milliseconds": statistics.median(measured_ms),
            "sample_count": len(measured_ms),
        },
        "power_watts": list(power.get("power_watts", [])),
        "power": {key: value for key, value in power.items() if key != "power_watts"},
        "instrumentation": {
            "condition": power.get("condition"),
            "intervention": "concurrent_rank_zero_node_power_sampler",
            "comparison_semantics": (
                "collector-on versus collector-off concurrent sampler overhead"
            ),
            "scope": measurement["collector_scope"],
            "period_ms": measurement["collector_period_ms"],
            "registered_profile": deepcopy(
                dict(measurement["collector_intervention"])
            ),
        },
        "measurement_boundary": {
            "id": measurement["boundary"],
            "profile_schema": measurement["profile_schema"],
            "timer": deepcopy(dict(measurement["timer"])),
            "estimator": deepcopy(dict(measurement["estimator"])),
            "warmup_steps_excluded": len(rank_zero["warmup_steps"]),
            "measured_steps_included": len(measured_ms),
        },
        "measurement_profile": deepcopy(dict(measurement)),
        "rank_local_diagnostics": [
            {
                "rank": int(record["rank"]),
                "hostname": str(record["hostname"]),
                "artifact": f"rank_metrics/rank-{int(record['rank']):05d}.json",
            }
            for record in rank_records
        ],
    }


def _runtime_topology(terminal_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "world_size": len(terminal_records),
        "rank_to_device": [
            {
                "rank": int(record["rank"]),
                "node_rank": int(record["node_rank"]),
                "local_rank": int(record["local_rank"]),
                "hostname": str(record["hostname"]),
                "device": str(record["gpu_uuid"]),
            }
            for record in terminal_records
        ],
    }


def _build_manifest(
    *,
    attempt_id: str,
    protocol_sha256: str,
    cell: Mapping[str, Any],
    run: Mapping[str, Any],
    repeat_id: str,
    workload: Mapping[str, Any],
    measurement: Mapping[str, Any],
    optimizer: Mapping[str, Any],
    terminal_records: Sequence[Mapping[str, Any]],
    started_at_ns: int,
    finished_at_ns: int,
) -> dict[str, Any]:
    world_size = int(cell["world_size"])
    global_batch = int(workload["per_rank_batch_size"]) * world_size
    return {
        "schema": "benchguard.instrumented_anchor.v1",
        "schema_version": WORKLOAD_MANIFEST_SCHEMA,
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "workload_source_sha256": sha256_file(Path(__file__).resolve()),
        "config_id": run["run_id"],
        "repeat_id": repeat_id,
        "cell_id": cell["cell_id"],
        "run_id": run["run_id"],
        "platform": "lonestar6-a100",
        "paradigm": "ddp",
        "node_count": cell["nodes"],
        "world_size": world_size,
        "runtime_topology": _runtime_topology(terminal_records),
        "rank_semantics": {
            "value": "device",
            "basis": "one verified A100 UUID per local CUDA rank",
        },
        "requested": {
            "collector_mode": run["collector"],
            "assigned_transport": run["assigned_transport"],
            "measurement_boundary": MEASUREMENT_BOUNDARY,
        },
        "workload": {
            "profile_schema": workload["profile_schema"],
            "workload_kind": workload["workload_kind"],
            "model_config": registered_model_config(workload),
            "loss_config": deepcopy(dict(workload["loss"])),
            "sequence_length": workload["sequence_length"],
            "precision": workload["precision"],
            "precision_config": deepcopy(dict(workload["precision_profile"])),
            "optimizer_config": deepcopy(dict(workload["optimizer_profile"])),
            "optimizer_runtime": deepcopy(dict(optimizer)),
            "ddp_config": registered_ddp_config(workload),
            "dataset_config": registered_dataset_config(
                workload, int(run["seed"])
            ),
            "synthetic_data_config": deepcopy(dict(workload["synthetic_data"])),
            "seed": run["seed"],
            "global_batch_size": global_batch,
            "per_rank_batch_size": workload["per_rank_batch_size"],
            "tokens_per_step": global_batch * int(workload["sequence_length"]),
            "warmup_steps": measurement["warmup_steps"],
            "measured_steps": measurement["measured_steps"],
            "timing_config": deepcopy(dict(measurement)),
        },
        "stack": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "distributed_backend": "nccl",
            "training_implementation": "torch.nn.parallel.DistributedDataParallel",
        },
        "measurement_boundary": MEASUREMENT_BOUNDARY,
        "measurement_profile": deepcopy(dict(measurement)),
        "instrumentation": {
            "collector_mode": run["collector"],
            "collector_scope": measurement["collector_scope"],
            "collector_period_ms": measurement["collector_period_ms"],
            "intervention": "concurrent_rank_zero_node_power_sampler",
            "comparison_semantics": (
                "collector-on versus collector-off concurrent sampler overhead"
            ),
            "registered_profile": deepcopy(
                dict(measurement["collector_intervention"])
            ),
        },
        "monotonic_started_ns": started_at_ns,
        "monotonic_finished_ns": finished_at_ns,
        "status": "completed",
    }


def _aggregate_rank_zero(
    *,
    run_dir: Path,
    state: ExecutionState,
    attempt_id: str,
    protocol_sha256: str,
    cell: Mapping[str, Any],
    run: Mapping[str, Any],
    repeat_id: str,
    expected_hosts: Sequence[str],
    workload: Mapping[str, Any],
    measurement: Mapping[str, Any],
    optimizer_record: Mapping[str, Any],
    power: Mapping[str, Any],
    started_at_ns: int,
    finished_at_ns: int,
) -> None:
    metric_paths = _rank_paths(run_dir / "rank_metrics", state.world_size)
    rank_metrics = _validate_rank_metrics(
        metric_paths,
        world_size=state.world_size,
        warmup_steps=int(measurement["warmup_steps"]),
        measured_steps=int(measurement["measured_steps"]),
    )
    terminal_paths = _rank_paths(run_dir / "rank_terminal", state.world_size)
    terminal_records = [read_strict_object(path) for path in terminal_paths]
    hosts: dict[str, set[int]] = {}
    node_ranks: dict[str, int] = {}
    gpu_uuids: set[str] = set()
    for expected_rank, record in enumerate(terminal_records):
        collective = record.get("collective", {})
        lifecycle = record.get("lifecycle", {})
        if (
            record.get("rank") != expected_rank
            or record.get("global_rank") != expected_rank
            or record.get("attempt_id") != attempt_id
            or record.get("protocol_sha256") != protocol_sha256
            or record.get("world_size") != state.world_size
            or record.get("node_count") != state.node_count
            or record.get("backend") != "nccl"
            or lifecycle.get("outcome") != "rank_completed"
            or lifecycle.get("warmup_steps_completed") != measurement["warmup_steps"]
            or lifecycle.get("measured_steps_completed") != measurement["measured_steps"]
            or collective.get("passed") is not True
            or collective.get("observed_rank_sum")
            != collective.get("expected_rank_sum")
        ):
            raise P10Error("terminal rank closure failed", code="RANK_CLOSURE")
        hostname = record.get("hostname")
        fqdn = record.get("fqdn")
        local_rank = record.get("local_rank")
        node_rank = record.get("node_rank")
        gpu_uuid = record.get("gpu_uuid")
        try:
            canonical_hostname = canonical_ls6_compute_hostname(
                hostname,
                expected_hosts,
                fqdn=fqdn,
                require_fqdn=True,
                code="RANK_CLOSURE",
            )
        except P10Error as exc:
            raise P10Error(
                "terminal physical identity is incomplete", code="RANK_CLOSURE"
            ) from exc
        if (
            not isinstance(hostname, str)
            or not hostname
            or local_rank not in {0, 1, 2}
            or not isinstance(node_rank, int)
            or isinstance(node_rank, bool)
            or node_rank < 0
            or node_rank >= state.node_count
            or expected_rank != LOCAL_RANKS_PER_NODE * node_rank + local_rank
            or expected_hosts[node_rank] != canonical_hostname
            or not isinstance(gpu_uuid, str)
            or not gpu_uuid.startswith("GPU-")
        ):
            raise P10Error("terminal physical identity is incomplete", code="RANK_CLOSURE")
        hosts.setdefault(canonical_hostname, set()).add(int(local_rank))
        prior_node_rank = node_ranks.setdefault(canonical_hostname, node_rank)
        if prior_node_rank != node_rank:
            raise P10Error("one host reports multiple node ranks", code="RANK_CLOSURE")
        if gpu_uuid in gpu_uuids:
            raise P10Error("terminal records reuse a GPU UUID", code="RANK_CLOSURE")
        gpu_uuids.add(gpu_uuid)
    if set(hosts) != set(expected_hosts) or len(expected_hosts) != state.node_count:
        raise P10Error(
            "terminal rank host set differs from the sealed allocation host set",
            code="RANK_CLOSURE",
        )
    if any(
        local_ranks != {0, 1, 2} for local_ranks in hosts.values()
    ):
        raise P10Error("terminal records do not contain three ranks per node", code="RANK_CLOSURE")
    if set(node_ranks.values()) != set(range(state.node_count)):
        raise P10Error("terminal records do not close node-rank ownership", code="RANK_CLOSURE")
    global_tokens = (
        int(workload["per_rank_batch_size"])
        * state.world_size
        * int(workload["sequence_length"])
    )
    metrics = build_raw_metrics(
        rank_records=rank_metrics,
        attempt_id=attempt_id,
        protocol_sha256=protocol_sha256,
        run_id=run["run_id"],
        repeat_id=repeat_id,
        global_tokens_per_step=global_tokens,
        power=power,
        measurement=measurement,
    )
    manifest = _build_manifest(
        attempt_id=attempt_id,
        protocol_sha256=protocol_sha256,
        cell=cell,
        run=run,
        repeat_id=repeat_id,
        workload=workload,
        measurement=measurement,
        optimizer=optimizer_record,
        terminal_records=terminal_records,
        started_at_ns=started_at_ns,
        finished_at_ns=finished_at_ns,
    )
    hardware = {
        "schema_version": "benchguard.p10.ls6.hardware-inventory.v1",
        "attempt_id": attempt_id,
        "protocol_sha256": protocol_sha256,
        "node_count": state.node_count,
        "world_size": state.world_size,
        "rank_devices": [
            {
                "rank": record["rank"],
                "hostname": record["hostname"],
                "cuda_ordinal": record["cuda_ordinal"],
                "gpu_uuid": record["gpu_uuid"],
                "pci_bus_id": record["pci_bus_id"],
                "cpu_affinity": record["cpu_affinity"],
            }
            for record in terminal_records
        ],
    }
    write_once_json(run_dir / "hardware_inventory.json", hardware)
    write_once_json(run_dir / "post_run_manifest.json", manifest)
    write_once_json(run_dir / "raw_metrics.json", metrics)
    write_once_json(
        run_dir / "harness_result.json",
        {
            "schema": "benchguard.harness_result.v1",
            "schema_version": HARNESS_RESULT_SCHEMA,
            "attempt_id": attempt_id,
            "protocol_sha256": protocol_sha256,
            "run_id": run["run_id"],
            "config_id": run["run_id"],
            "repeat_id": repeat_id,
            "terminal": True,
            "exit_code": 0,
            "status": "success",
        },
    )


def execute(args: argparse.Namespace) -> int:
    """Execute one registered rank process and preserve partial failure evidence."""

    protocol_sha256 = require_sha256(args.protocol_sha256, "protocol digest")
    protocol = load_protocol(args.protocol, protocol_sha256)
    cell, run = find_registered_run(protocol, args.cell_id, args.run_id)
    request = validate_bound_request(
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        cell_id=args.cell_id,
        run_id=args.run_id,
        path=args.request,
        expected_sha256=args.request_sha256,
    )
    expected_hosts = load_expected_hosts(
        args.expected_hosts,
        args.expected_hosts_sha256,
    )
    attempt_id = _validate_attempt_id(args.attempt_id)
    run_dir = physical_directory(args.run_dir.resolve(strict=True), "run directory")
    rank_records_dir = _ensure_directory(run_dir / "rank_records")
    rank_terminal_dir = _ensure_directory(run_dir / "rank_terminal")
    rank_metrics_dir = _ensure_directory(run_dir / "rank_metrics")
    supervisor_rank_dir = _ensure_directory(run_dir / "supervisor_rank_records")
    collector_dir = _ensure_directory(run_dir / "collector")

    rank = _required_runtime_integer("RANK")
    local_rank = _required_runtime_integer("LOCAL_RANK")
    node_rank = _required_runtime_integer("BENCHGUARD_P10_NODE_RANK")
    world_size = _required_runtime_integer("WORLD_SIZE")
    node_count = int(cell["nodes"])
    state = ExecutionState(rank, local_rank, node_rank, world_size, node_count)
    state.base_record = minimal_rank_record(
        attempt_id=attempt_id,
        protocol_sha256=protocol_sha256,
        rank=rank,
        local_rank=local_rank,
        node_rank=node_rank,
        world_size=world_size,
        node_count=node_count,
    )
    preinit_path = rank_records_dir / f"rank-{rank:05d}.json"
    supervisor_rank_path = supervisor_rank_dir / f"rank-{rank:05d}.json"
    terminal_path = rank_terminal_dir / f"rank-{rank:05d}.json"
    metric_path = rank_metrics_dir / f"rank-{rank:05d}.json"
    sampler = NvidiaPowerSampler(
        collector_dir / "power_samples_rank_zero_node.csv",
        collector=str(run["collector"]),
        rank=rank,
    )
    process_group_initialized = False
    primary_error: BaseException | None = None
    started_at_ns = time.monotonic_ns()

    try:
        validate_runtime_profile(protocol, run, run_dir)
        observed_hostname = socket.gethostname()
        observed_fqdn = socket.getfqdn()
        try:
            canonical_ls6_compute_hostname(
                observed_hostname,
                expected_hosts,
                fqdn=observed_fqdn,
                require_fqdn=True,
                code="RANK_CLOSURE",
            )
        except P10Error as exc:
            raise P10Error(
                "rank host is outside the sealed allocation host set",
                code="RANK_CLOSURE",
            ) from exc
        if world_size != int(cell["world_size"]) or world_size != 3 * node_count:
            raise P10Error("live world size differs from the three-GPU schedule", code="RANK_CLOSURE")
        if rank >= world_size:
            raise P10Error("live rank is outside the registered topology", code="RANK_CLOSURE")
        validate_rank_ownership(
            rank=rank,
            local_rank=local_rank,
            node_rank=node_rank,
            hostname=observed_hostname,
            expected_hosts=expected_hosts,
        )
        gpu = capture_gpu_identity(local_rank)
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if not torch.cuda.is_bf16_supported():
            raise P10Error("selected A100 does not report BF16 support", code="RUNTIME_FAILURE")
        affinity = capture_cpu_affinity()
        interconnect = capture_interconnect()
        expected_sum = world_size * (world_size - 1) // 2
        state.collective = {
            "operation": "all_reduce_rank_sum",
            "expected_rank_sum": expected_sum,
            "observed_rank_sum": None,
            "passed": False,
        }
        state.base_record = build_rank_record(
            attempt_id=attempt_id,
            protocol_sha256=protocol_sha256,
            phase="pre_process_group_init",
            rank=rank,
            local_rank=local_rank,
            node_rank=node_rank,
            world_size=world_size,
            node_count=node_count,
            gpu=gpu,
            cpu_affinity=affinity,
            interconnect=interconnect,
            backend="uninitialized",
            collective=state.collective,
            lifecycle={
                "last_phase": "pre_process_group_init",
                "measurement_started": False,
                "terminal": False,
            },
        )
        write_once_json(preinit_path, state.base_record)
        write_once_json(
            supervisor_rank_path,
            build_supervisor_rank_record(state.base_record),
        )

        dist.init_process_group(backend="nccl")
        process_group_initialized = True
        state.backend = str(dist.get_backend())
        if state.backend != "nccl":
            raise P10Error("resolved backend is not NCCL", code="RUNTIME_FAILURE")
        checksum = torch.tensor([rank], dtype=torch.int64, device=device)
        dist.all_reduce(checksum, op=dist.ReduceOp.SUM)
        observed_sum = int(checksum.item())
        state.collective["observed_rank_sum"] = observed_sum
        state.collective["passed"] = observed_sum == expected_sum
        if not state.collective["passed"]:
            raise P10Error("rank checksum collective failed", code="RANK_CLOSURE")

        workload = protocol["design"]["workload"]
        measurement = protocol["design"]["measurement"]
        if measurement["boundary"] != MEASUREMENT_BOUNDARY:
            raise P10Error("workload received an unregistered measurement boundary")
        torch.manual_seed(int(run["seed"]))
        generator = torch.Generator(device=device)
        generator.manual_seed(int(run["seed"]) + rank)
        model = TinyTransformerLM(
            int(workload["vocab_size"]),
            int(workload["hidden_size"]),
            int(workload["num_layers"]),
            int(workload["num_heads"]),
            int(workload["mlp_ratio"]),
        ).to(device)
        if parameter_count(model) != MODEL_PARAMETER_COUNT:
            raise P10Error("W-small parameter count changed", code="WORKLOAD_DRIFT")
        model.train()
        distributed_model = wrap_distributed_model(model)
        optimizer_profile = workload["optimizer_profile"]
        optimizer = torch.optim.AdamW(
            distributed_model.parameters(),
            lr=float(optimizer_profile["lr"]),
            betas=tuple(optimizer_profile["betas"]),
            eps=float(optimizer_profile["eps"]),
            weight_decay=float(optimizer_profile["weight_decay"]),
            amsgrad=bool(optimizer_profile["amsgrad"]),
            maximize=bool(optimizer_profile["maximize"]),
            foreach=optimizer_profile["foreach"],
            capturable=bool(optimizer_profile["capturable"]),
            differentiable=bool(optimizer_profile["differentiable"]),
            fused=optimizer_profile["fused"],
        )
        optimizer_record = resolved_optimizer_config(optimizer, workload)
        torch.cuda.reset_peak_memory_stats(device)

        warmup_count = int(measurement["warmup_steps"])
        measured_count = int(measurement["measured_steps"])
        total_steps = warmup_count + measured_count
        for absolute_index in range(total_steps):
            inputs, targets = generate_synthetic_batch(
                generator=generator,
                device=device,
                batch_size=int(workload["per_rank_batch_size"]),
                sequence_length=int(workload["sequence_length"]),
                vocab_size=int(workload["vocab_size"]),
            )
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            if absolute_index == warmup_count:
                sampler.start()
                state.measurement_started = True
            start = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = distributed_model(inputs)
                loss = loss_fn(logits, targets, int(workload["vocab_size"]))
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            record = _step_record(
                absolute_index if absolute_index < warmup_count else absolute_index - warmup_count,
                elapsed_ms,
                float(loss.detach().item()),
            )
            if absolute_index < warmup_count:
                state.warmup_steps.append(record)
            else:
                state.measured_steps.append(record)

        finished_at_ns = time.monotonic_ns()
        state.sampler_receipt = sampler.stop()
        state.sampler_receipt["maximum_memory_bytes"] = reduce_maximum_memory_bytes(
            device
        )
        _write_partial_rank_metrics(
            metric_path,
            state=state,
            attempt_id=attempt_id,
            protocol_sha256=protocol_sha256,
            outcome="rank_completed",
        )
        _write_terminal(
            terminal_path,
            state=state,
            outcome="rank_completed",
            error=None,
        )
        dist.barrier()
        if rank == 0:
            _aggregate_rank_zero(
                run_dir=run_dir,
                state=state,
                attempt_id=attempt_id,
                protocol_sha256=protocol_sha256,
                cell=cell,
                run=run,
                repeat_id=str(request["repeat_id"]),
                expected_hosts=expected_hosts,
                workload=workload,
                measurement=measurement,
                optimizer_record=optimizer_record,
                power=state.sampler_receipt,
                started_at_ns=started_at_ns,
                finished_at_ns=finished_at_ns,
            )
            print(
                f"BENCHGUARD_P10_WORKLOAD_SUCCESS attempt={attempt_id} run={run['run_id']}",
                flush=True,
            )
        return 0
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if state.sampler_receipt is None:
            try:
                state.sampler_receipt = sampler.stop()
            except BaseException as cleanup_error:
                if primary_error is None:
                    primary_error = cleanup_error
        outcome = "rank_completed" if primary_error is None else "rank_failed"
        try:
            _write_partial_rank_metrics(
                metric_path,
                state=state,
                attempt_id=attempt_id,
                protocol_sha256=protocol_sha256,
                outcome=outcome,
            )
        except BaseException:
            pass
        try:
            _write_terminal(
                terminal_path,
                state=state,
                outcome=outcome,
                error=primary_error,
            )
        except BaseException:
            pass
        if process_group_initialized:
            try:
                dist.destroy_process_group()
            except BaseException:
                pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--expected-hosts", required=True, type=Path)
    parser.add_argument("--expected-hosts-sha256", required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return execute(args)
    except BaseException as exc:
        print(
            "BENCHGUARD_P10_WORKLOAD_FAILURE "
            f"exception={type(exc).__name__} message_sha256="
            f"{hashlib.sha256(str(exc).encode('utf-8', errors='replace')).hexdigest()}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
