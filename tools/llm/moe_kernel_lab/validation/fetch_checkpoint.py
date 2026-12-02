#!/usr/bin/env python3
"""Download the pinned public checkpoint and record its immutable revision."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = "Qwen/Qwen3-30B-A3B"
    revision = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
    path = snapshot_download(
        model,
        revision=revision,
        cache_dir=args.cache,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    args.output.write_text(
        json.dumps({"model": model, "revision": revision, "path": path}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
