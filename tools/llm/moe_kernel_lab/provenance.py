"""Identify the actual implementation used by both experiment tiers."""

import hashlib
from pathlib import Path


def implementation_fingerprint():
    root = Path(__file__).resolve().parent
    names = (
        "compact_ep.py",
        "compact_batched.py",
        "replica_plan.py",
        "replica_hash.py",
        "scalable_routing.py",
        "packed.py",
        "hf_ep.py",
        "replicated_ep.py",
        "replicated_grouped_ep.py",
        "replicated_ordered_ep.py",
        "replicated_return_ep.py",
        "flashinfer_rows.py",
        "silu_mul_cutile.py",
        "decode_graph.py",
    )
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
    }
