# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Make generic JUnit skips readable by pytest-results-action's pytest-only parser."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def normalize(results_dir: Path) -> int:
    changed = 0
    for path in sorted(results_dir.rglob("*.xml")):
        tree = ET.parse(path)
        skips = [
            node
            for node in tree.iter("skipped")
            if node.get("type") not in {"pytest.skip", "pytest.xfail"}
        ]
        if skips:
            for node in skips:
                node.set("type", "pytest.skip")
            tree.write(path, encoding="utf-8", xml_declaration=True)
            changed += len(skips)
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    print(f"Normalized {normalize(args.results_dir)} generic JUnit skip entries")
