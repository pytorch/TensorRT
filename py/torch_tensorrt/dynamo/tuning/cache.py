"""trtexec-style JSONL cache for Global Performance Tuning sweeps."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

_LOGGER = logging.getLogger(__name__)


@dataclass
class TuningCacheHeader:
    """Configuration saved on the first line of a tuning cache."""

    tuning_expr: str
    completed_iterations: int
    tuner_version: str = "unknown"
    accuracy_algorithm: str = "l0"
    accuracy_threshold: Optional[float] = None
    accuracy_atol: float = 1e-5
    accuracy_rtol: float = 1e-5
    searching_algorithm: str = "fast"


def subgraph_partition_key(module: torch.fx.GraphModule) -> str:
    """Return a stable graph-only key used to separate TRT partitions."""
    digest = hashlib.sha256()
    for node in module.graph.nodes:
        payload = {
            "op": node.op,
            "target": str(node.target),
            "name": node.name,
            "args": str(node.args),
            "kwargs": str(node.kwargs),
        }
        digest.update(repr(payload).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def resolve_partition_tuning_cache_path(
    base_path: Optional[str],
    module: torch.fx.GraphModule,
) -> Optional[str]:
    """Derive a per-partition cache path so multi-subgraph sweeps do not clobber.

    ``/tmp/tune.jsonl`` for partition ``abcd1234ef56`` becomes
    ``/tmp/tune.abcd1234ef56.jsonl``.
    """
    if not base_path:
        return None
    root, ext = os.path.splitext(base_path)
    if not ext:
        ext = ".jsonl"
    return f"{root}.{subgraph_partition_key(module)}{ext}"


def write_header(path: str, header: Dict[str, Any]) -> None:
    """Create a tuning cache and write its trtexec-like header."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as cache_file:
        cache_file.write(json.dumps(header) + "\n")


def append_iteration(
    path: str,
    *,
    iter_idx: int,
    build_route: str,
    crashed: bool,
    error_message: str = "",
    accuracy_loss: Optional[Dict[str, float]] = None,
    gpu_time_ms: Optional[float] = None,
) -> None:
    """Append one trtexec-style trial record."""
    finite_losses = (
        dict(accuracy_loss)
        if accuracy_loss is not None
        and all(math.isfinite(value) for value in accuracy_loss.values())
        else None
    )
    row: Dict[str, Any] = {
        "iter": iter_idx,
        "build_route": build_route,
        "crash": crashed,
        "error_message": error_message,
        "accuracy_loss": None if crashed else finite_losses,
        "gpu_time": (
            gpu_time_ms
            if not crashed and gpu_time_ms is not None and math.isfinite(gpu_time_ms)
            else None
        ),
    }
    record = json.dumps(row, allow_nan=False).encode("utf-8") + b"\n"
    with open(path, "a+b") as cache_file:
        # A valid last record need not end in a newline (e.g. a copied cache).
        if cache_file.tell():
            cache_file.seek(-1, os.SEEK_END)
            if cache_file.read(1) != b"\n":
                record = b"\n" + record
        cache_file.write(record)


def _read_cache_file(
    path: str, *, recover_tail: bool = False
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    # Read bytes so truncation uses a byte offset, even for non-ASCII records.
    partial_offset = None
    rows: List[Dict[str, Any]] = []
    with open(path, "rb") as cache_file:
        for line in iter(cache_file.readline, b""):
            if line.strip():
                header = json.loads(line)
                break
        else:
            raise ValueError(f"Empty tuning cache file: {path}")

        for line in iter(cache_file.readline, b""):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                # A newline-terminated or interior bad row is not an interrupted append.
                if not recover_tail or line.endswith(b"\n"):
                    raise
                partial_offset = cache_file.tell() - len(line)
                break

    if partial_offset is not None:
        with open(path, "r+b") as cache_file:
            cache_file.truncate(partial_offset)
        _LOGGER.warning("Discarded an incomplete tuning cache record in %s", path)
    return header, rows


def read_iterations(path: str) -> List[Dict[str, Any]]:
    """Read the per-trial records after the header line."""
    return _read_cache_file(path)[1]


def _parse_header(header: Dict[str, Any], completed: int) -> TuningCacheHeader:
    accuracy = header.get("accuracy_parameter") or {}
    return TuningCacheHeader(
        tuning_expr=header.get("tuning_expr", ""),
        completed_iterations=completed,
        tuner_version=header.get("tuner_version", "unknown"),
        searching_algorithm=header.get("searching_algorithm", "fast"),
        accuracy_algorithm=header.get("accuracy_algorithm", "l0"),
        accuracy_threshold=accuracy.get("epsilon"),
        accuracy_atol=accuracy.get("atol", 1e-5),
        accuracy_rtol=accuracy.get("rtol", 1e-5),
    )


def read_cache(path: str) -> TuningCacheHeader:
    """Read a trtexec-style tuning cache header and completed row count."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"tuning_cache_file not found: {path}")
    with open(path, "rb") as cache_file:
        lines = (line for line in cache_file if line.strip())
        first = next(lines, None)
        if first is None:
            raise ValueError(f"Empty tuning cache file: {path}")
        return _parse_header(json.loads(first), sum(1 for _ in lines))


def read_cache_for_resume(
    path: str,
) -> Tuple[TuningCacheHeader, List[Dict[str, Any]]]:
    """Read the header and rows, trimming an interrupted final append before resuming."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"tuning_cache_file not found: {path}")
    header, rows = _read_cache_file(path, recover_tail=True)
    return _parse_header(header, len(rows)), rows


def read_iteration_gpu_times(path: str, max_iters: int) -> List[Optional[float]]:
    """Read recorded GPU times in global iteration order."""
    times: List[Optional[float]] = []
    for row in read_iterations(path)[:max_iters]:
        times.append(None if row.get("crash") else row.get("gpu_time"))
    return times
