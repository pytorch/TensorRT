"""Versioned, content-addressed CUDA candidate artifacts (no GPU dependency)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DTYPES = ("float32", "float16", "bfloat16")
ABI = "qwen_silu_mul_v1"
BACKENDS = ("cuda", "cutile")
CUTILE_ABI = "qwen_silu_mul_cutile_v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Candidate:
    source: str
    dtype: str
    block_size: int
    identity: str
    backend: str = "cuda"
    source_path: str = ""


def seal(source_path, manifest_path, dtype="bfloat16", block_size=256, backend="cuda"):
    """Copy a source snapshot beside its manifest and bind its exact contents."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}")
    if type(block_size) is not int or block_size not in (64, 128, 256, 512):
        raise ValueError("block_size must be 64, 128, 256 or 512")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    source = Path(source_path).read_bytes()
    if not source.strip():
        raise ValueError("empty CUDA source")
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".cu" if backend == "cuda" else ".py"
    source_name = f"kernel-{digest(source)}{suffix}"
    (manifest_path.parent / source_name).write_bytes(source)
    write_json(
        manifest_path,
        dict(
            abi=ABI if backend == "cuda" else CUTILE_ABI,
            backend=backend,
            source=source_name,
            sha256=digest(source),
            dtype=dtype,
            block_size=block_size,
        ),
    )
    return load(manifest_path)


def load(path) -> Candidate:
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    backend = spec.get("backend", "cuda")
    if backend not in BACKENDS:
        raise ValueError("unsupported candidate backend")
    abi = ABI if backend == "cuda" else CUTILE_ABI
    if spec.get("abi") != abi:
        raise ValueError(f"expected candidate ABI {abi}")
    if spec.get("dtype") not in DTYPES:
        raise ValueError("unsupported candidate dtype")
    block = spec.get("block_size")
    if type(block) is not int or block not in (64, 128, 256, 512):
        raise ValueError("invalid candidate block_size")
    source_path = (path.parent / spec["source"]).resolve()
    if source_path.parent != path.parent:
        raise ValueError("candidate source must be beside its manifest")
    source = source_path.read_bytes()
    if digest(source) != spec.get("sha256"):
        raise ValueError("candidate source hash mismatch; reseal after editing")
    identity = digest(
        json.dumps(
            [abi, digest(source), spec["dtype"], block], separators=(",", ":")
        ).encode()
    )
    return Candidate(
        source.decode(), spec["dtype"], block, identity, backend, str(source_path)
    )
