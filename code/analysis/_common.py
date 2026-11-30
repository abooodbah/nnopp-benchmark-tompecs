"""Shared helpers for the NNoPP metrics scripts.

Every source file a script reads goes through `Sources`, which opens it read-only (with the
Windows extended-length prefix, because many archive paths exceed 260 characters), records the
absolute path and the sha256 of the bytes read, and returns the parsed content. Nothing in the
source archives is written.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import statistics

SEP = chr(92)
NNOPP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
BG_ROOT = os.path.join(NNOPP_ROOT, "data", "earlier_campaigns", "raw", "benchguard")
CPU_ROOT = os.path.join(NNOPP_ROOT, "data", "earlier_campaigns", "raw", "cpu_study")
ANALYSIS = os.path.join(NNOPP_ROOT, "data", "derived")
FRAGMENTS = os.path.join(ANALYSIS, "_fragments")

# Frequently used archive roots (relative to BG_ROOT)
SNAP_BU = "review_bundle_2026-09-21/snapshot/Benchmarking updated"
LEGACY_H100 = SNAP_BU + "/rebuild/h100/results"
LEGACY_PVC = SNAP_BU + "/rebuild/pvc/results"
RENTED = SNAP_BU + "/coordination/outputs/agent3_engine/telemetry/task208_tpds_observed_wave_v1"
LS6_PT = "review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p10-ls6-control/post-terminal"
P9_RET = "review_bundle_2026-09-21/snapshot/external/wsl/benchguard-p9-e0c5/retrievals/production-g11"
SNAP_BG = "review_bundle_2026-09-21/snapshot/BenchGuard"


def lp(path: str) -> str:
    """Absolute Windows path with the extended-length prefix."""
    p = os.path.normpath(os.path.abspath(path))
    if os.name == "nt" and not p.startswith(SEP * 2):
        p = SEP * 2 + "?" + SEP + p
    return p


def bg(rel: str) -> str:
    return os.path.join(BG_ROOT, rel.replace("/", SEP))


def cpu(rel: str) -> str:
    return os.path.join(CPU_ROOT, rel.replace("/", SEP))


def display(path: str) -> str:
    p = os.path.normpath(path)
    if p.startswith(SEP * 2 + "?" + SEP):
        p = p[4:]
    return p


class Sources:
    """Read-only file access that records path and sha256 of every file read."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def raw(self, path: str) -> bytes:
        if not os.path.exists(lp(path)) and os.path.exists(lp(path + ".gz")):  # stored gzipped (LARGE_FILES.md)
            import gzip
            with gzip.open(lp(path + ".gz"), "rb") as fh:
                data = fh.read()
        else:
            with open(lp(path), "rb") as fh:
                data = fh.read()
        self.files[display(path)] = hashlib.sha256(data).hexdigest()
        return data

    def text(self, path: str) -> str:
        return self.raw(path).decode("utf-8", errors="replace")

    def json(self, path: str):
        return json.loads(self.raw(path).decode("utf-8"))

    def csv(self, path: str) -> list[dict]:
        csv.field_size_limit(10 ** 9)
        return list(csv.DictReader(io.StringIO(self.text(path))))

    def exists(self, path: str) -> bool:
        return os.path.exists(lp(path))

    def listdir(self, path: str) -> list[str]:
        return sorted(os.listdir(lp(path)))

    def isdir(self, path: str) -> bool:
        return os.path.isdir(lp(path))

    def manifest(self) -> list[dict]:
        return [{"path": k, "sha256": v} for k, v in sorted(self.files.items())]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def boot_ratio_of_means(groups_num: list[float], groups_den: list[float], scale: float,
                        reps: int = 10000, seed: int = 20261015) -> tuple[float, float]:
    """Percentile 95% interval for mean(num) / (scale * mean(den)), resampling each group."""
    rng = random.Random(seed)
    vals = []
    n1, n2 = len(groups_num), len(groups_den)
    for _ in range(reps):
        a = [groups_num[rng.randrange(n1)] for _ in range(n1)]
        b = [groups_den[rng.randrange(n2)] for _ in range(n2)]
        vals.append(statistics.fmean(a) / (scale * statistics.fmean(b)))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def boot_geomean_paired(values: list[float], reps: int = 10000, seed: int = 20261015):
    """Percentile 95% interval for the geometric mean of paired block values."""
    import math
    rng = random.Random(seed)
    n = len(values)
    out = []
    for _ in range(reps):
        s = [values[rng.randrange(n)] for _ in range(n)]
        out.append(math.exp(statistics.fmean(math.log(x) for x in s)))
    out.sort()
    return out[int(0.025 * reps)], out[int(0.975 * reps) - 1]


def write_csv(path: str, rows: list[dict], first: list[str] | None = None) -> None:
    cols = list(first or [])
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def fmt(v):
    if isinstance(v, float):
        return repr(v) if abs(v) >= 1e-3 or v == 0 else f"{v:.6e}"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return v


def write_fragment(name: str, payload: dict, src: Sources) -> None:
    os.makedirs(FRAGMENTS, exist_ok=True)
    payload = dict(payload)
    payload["sources"] = src.manifest()
    with open(os.path.join(FRAGMENTS, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, default=str)
