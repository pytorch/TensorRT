# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Validate the retagged companion wheel before it enters the shared artifact."""

import argparse
import ast
import importlib.metadata
import re
import subprocess
import sys
import tempfile
from email.parser import BytesParser
from pathlib import Path
from typing import NoReturn

import yaml
from wheel.wheelfile import WheelFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def reject(message: str) -> NoReturn:
    sys.exit(f"FATAL: {message}")


_LINKED_DISTRIBUTIONS = ("executorch", "tensorrt-cu13", "nvidia-cuda-runtime")
# Required but not linked: ExecuTorch's Python imports it and decides its version.
_UNPINNED_DISTRIBUTIONS = ("torch",)

# The pin each remaining requirement has to agree with. These name a release series rather than an
# exact build, so the comparison is on the leading release components the pin actually spells.
_REPOSITORY_PIN = {
    "tensorrt-cu13": "__tensorrt_version__",
    "tensorrt-rtx-cu13": "__tensorrt_rtx_version__",
    "nvidia-cuda-runtime": "__cuda_version__",
}


def check_windows_dependencies(
    native: Path, engine_dll: str = "nvinfer_11.dll"
) -> None:
    direct = subprocess.check_output(
        ["dumpbin", "/DEPENDENTS", str(native)], text=True
    ).lower()
    required = (
        "executorch.dll",
        "executorch_extension_cuda.dll",
        engine_dll,
    )
    for dependency in required:
        if dependency not in direct:
            reject(f"the delegate does not import {dependency}\n{direct}")

    # CUDA 13's Windows hybrid runtime loads nvcudart_hybrid64.dll at runtime,
    # so cudart need not appear in the PE import table. CMake still links
    # CUDA::cudart and the metadata checks below require the CUDA-labelled
    # ExecuTorch build. If a traditional cudart DLL is imported, require CUDA 13.
    cuda_imports = set(re.findall(r"\bcudart64_\d+\.dll\b", direct))
    if cuda_imports - {"cudart64_13.dll"}:
        reject(
            f"the delegate imports a CUDA runtime other than CUDA 13: {cuda_imports}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--architecture", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--platform", choices=("linux", "windows"), default="linux")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root / "py/torch-tensorrt-executorch-runtime/setup.py"
    (library,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and any(
            getattr(target, "id", None) == "DELEGATE_LIBRARY" for target in node.targets
        )
    ]
    wheel_name = parse_wheel_filename(args.wheel.name)[0]
    rtx = wheel_name == "torch-tensorrt-executorch-rtx-runtime"
    package = (
        "torch_tensorrt_executorch_rtx_runtime"
        if rtx
        else "torch_tensorrt_executorch_runtime"
    )
    cmake_package = (
        "executorch_backend_tensorrt_rtx" if rtx else "executorch_backend_tensorrt"
    )
    engine_distribution = "tensorrt-rtx-cu13" if rtx else "tensorrt-cu13"
    windows = args.platform == "windows"
    if windows:
        if args.architecture != "x86_64":
            reject("Windows ExecuTorch supports x86_64 only")
        library = "executorch_backend_tensorrt.dll"
    if rtx:
        library = library.replace("tensorrt", "tensorrt_rtx")
    linked_distributions: tuple[str, ...] = ("executorch", engine_distribution)
    if not windows:
        linked_distributions += ("nvidia-cuda-runtime",)
    with WheelFile(args.wheel) as archive:
        names = archive.namelist()
        objects = sorted(
            name for name in names if re.search(r"\.(?:so(?:\.\d+)*|dll|pyd)$", name)
        )
        expected = f"{package}/lib/{library}"
        if objects != [expected]:
            reject(f"expected {expected} and no other shared libraries, got {objects}")
        # The platform tag is a claim about the payload, and until now nothing read the payload
        # to check it, so a wheel tagged for one architecture could carry a library built for
        # the other and pass. The ELF header names the machine in two bytes at offset 18.
        payload = archive.read(expected)
        if windows:
            if len(payload) < 64 or payload[:2] != b"MZ":
                reject(f"{expected} is not a PE object")
            pe_offset = int.from_bytes(payload[60:64], "little")
            if (
                payload[pe_offset : pe_offset + 4] != b"PE\0\0"
                or len(payload) < pe_offset + 6
            ):
                reject(f"{expected} has no valid PE header")
            machine = int.from_bytes(payload[pe_offset + 4 : pe_offset + 6], "little")
            if machine != 0x8664:
                reject(f"{expected} has PE machine {hex(machine)}, expected x86_64")
            import_library = f"{package}/lib/{cmake_package}.lib"
            imports = sorted(name for name in names if name.endswith(".lib"))
            if imports != [import_library]:
                reject(f"expected only the delegate import library, got {imports}")
            with tempfile.TemporaryDirectory() as directory:
                native = Path(directory) / library
                native.write_bytes(payload)
                engine_dll = "nvinfer_11.dll"
                if rtx:
                    pin = yaml.safe_load((root / "dev_dep_versions.yml").read_text())[
                        "__tensorrt_rtx_version__"
                    ]
                    major, minor = str(pin).split(".")[:2]
                    engine_dll = f"tensorrt_rtx_{major}_{minor}.dll"
                check_windows_dependencies(native, engine_dll)
                exports = subprocess.check_output(
                    ["dumpbin", "/EXPORTS", str(native)], text=True
                )
                if "torch_tensorrt_owns_executorch_registration" not in exports:
                    reject("the delegate exports no registration ownership query")
        header = payload[:20]
        # Length first: slicing past the end is not an error and int.from_bytes accepts a short
        # slice, so a truncated object read as the tagged machine and passed.
        if len(header) < 20:
            reject(f"{expected} is {len(header)} bytes, too short for an ELF header")
        if not windows and header[:4] != b"\x7fELF":
            reject(f"{expected} is not an ELF object")
        machine = int.from_bytes(header[18:20], "little")
        wanted = {"x86_64": 0x3E, "aarch64": 0xB7}[args.architecture]
        if not windows and machine != wanted:
            names_by_machine = {0x3E: "x86_64", 0xB7: "aarch64"}
            reject(
                f"{expected} is built for "
                f"{names_by_machine.get(machine, hex(machine))}, but this wheel is tagged for "
                f"{args.architecture}"
            )
        for filename in (
            f"{cmake_package}-config.cmake",
            f"{cmake_package}-config-version.cmake",
        ):
            if f"{package}/lib/cmake/{cmake_package}/{filename}" not in names:
                reject(f"the wheel ships no CMake package: {filename} is missing")
        forbidden = [
            name
            for name in names
            if any(
                part in name
                for part in (
                    "_portable_lib",
                    "libexecutorch.so",
                    "libextension_cuda",
                    "libaoti_cuda_shims",
                )
            )
        ]
        if forbidden:
            reject(f"the wheel ships ExecuTorch runtime components: {forbidden}")

        name, version, _, tags = parse_wheel_filename(args.wheel.name)
        if name != (
            "torch-tensorrt-executorch-rtx-runtime"
            if rtx
            else "torch-tensorrt-executorch-runtime"
        ):
            reject(f"unexpected distribution: {name}")
        # The floors differ by architecture. The Arm build container carries no devtoolset, so the
        # C++ runtime symbols the delegate references are not absorbed statically the way they are
        # on x86, and the wheel genuinely needs the newer baseline.
        floor = {"x86_64": "2_28", "aarch64": "2_35"}[args.architecture]
        expected_tag = (
            "py3-none-win_amd64"
            if windows
            else f"py3-none-manylinux_{floor}_{args.architecture}"
        )
        if {str(tag) for tag in tags} != {expected_tag}:
            reject(f"expected retagged tag {expected_tag}, got {tags}")
        wheel_metadata = BytesParser().parsebytes(
            archive.read(f"{archive.dist_info_path}/WHEEL")
        )
        if wheel_metadata.get("Root-Is-Purelib") != "false":
            reject("wheel declares itself pure python")
        if set(wheel_metadata.get_all("Tag", [])) != {expected_tag}:
            reject("WHEEL tags disagree with the filename")
        metadata = BytesParser().parsebytes(
            archive.read(f"{archive.dist_info_path}/METADATA")
        )
        if (
            canonicalize_name(metadata["Name"]) != name
            or Version(metadata["Version"]) != version
        ):
            reject("METADATA name/version disagree with the filename")
        requirements = [
            Requirement(value) for value in metadata.get_all("Requires-Dist", [])
        ]
        pins = yaml.safe_load((root / "dev_dep_versions.yml").read_text())
        pinned = pins["__executorch_version__"]
        # Present and unbounded. A bound here would have this wheel decide which PyTorch is
        # acceptable, and that is ExecuTorch's decision: 1.7.0 requires an exact version.
        for name in _UNPINNED_DISTRIBUTIONS:
            matched = [r for r in requirements if canonicalize_name(r.name) == name]
            if len(matched) != 1:
                reject(f"the wheel must require {name} exactly once, found {matched}")
            elif str(matched[0].specifier):
                reject(
                    f"the wheel pins {matched[0]}, but {name} is required unbounded because "
                    "ExecuTorch decides its version"
                )
        for forbidden_distribution in ("torch-tensorrt", "torch-tensorrt-rtx"):
            present = [
                r
                for r in requirements
                if canonicalize_name(r.name) == forbidden_distribution
            ]
            if present:
                reject(
                    f"the wheel requires {forbidden_distribution}, which the delegate does not link: {present}"
                )

        # Only the three the delegate links. Neither PyTorch nor Torch-TensorRT belongs here: the
        # library links neither, requiring Torch-TensorRT would make this wheel depend on the project
        # that builds it, and ExecuTorch decides the PyTorch version.
        for distribution in linked_distributions:
            if distribution == "executorch":
                # The delegate links one specific ExecuTorch build, so its requirement carries the
                # label naming that build. Without it the requirement is satisfied by a
                # processor-only build, or another CUDA build of the same date. Compare against the
                # installed wheel, whose label is the one the delegate actually linked, and check
                # the public part still matches the repository pin.
                installed = Version(importlib.metadata.version(distribution))
                if installed.public != pinned:
                    reject(
                        f"the repository pins executorch=={pinned}, but this wheel was built "
                        f"against {installed}, whose version differs from that pin"
                    )
                # The delegate links CUDA, so the ExecuTorch it was built against has to be a CUDA
                # build of the pinned CUDA major, and the label says which build it is. PyPI refuses
                # local labels, so its CUDA wheel has none in the metadata. Then the label comes
                # from version.py, which still records the full version.
                label = installed.local or ""
                recorded = ""
                version_file = Path(
                    str(
                        importlib.metadata.distribution(distribution).locate_file(
                            "executorch/version.py"
                        )
                    )
                )
                if not label and version_file.is_file():
                    match = re.search(
                        r"^__version__[^=\n]*=\s*['\"]([^'\"]+)['\"]",
                        version_file.read_text(encoding="utf-8"),
                        re.MULTILINE,
                    )
                    if match:
                        built = match.group(1)
                        public, _, label = built.partition("+")
                        if public != installed.public:
                            reject(
                                f"this wheel was built against executorch {installed}, but its "
                                f"version.py records {built}, another version, so it does "
                                "not say which build that was"
                            )
                        recorded = f" (its version.py records {built})"
                cuda_major = pins["__cuda_version__"].split(".")[0]
                if not label.startswith(f"cu{cuda_major}"):
                    reject(
                        f"this wheel was built against executorch {installed}{recorded}, which is "
                        f"not a CUDA {cuda_major} build"
                    )
                # A labelled wheel is for the PyTorch indexes, where the ExecuTorch it requires
                # carries its label too. Built against PyPI's unlabelled ExecuTorch, its
                # requirement cannot name the build it linked.
                if version.local and not installed.local:
                    reject(
                        f"this wheel is labelled {version}, but it was built against executorch "
                        f"{installed}, which has no label to require"
                    )
                # A wheel for PyPI carries no label, so neither does its requirement.
                expected_version = str(installed) if version.local else installed.public
            else:
                # Against the repository's own pin, not just against the environment that produced
                # the requirement. Taking the expected value from the same environment setup.py read
                # it from makes the comparison agree with itself, so a wheel built against the wrong
                # TensorRT or CUDA runtime validated clean.
                installed = Version(importlib.metadata.version(distribution))
                pin = pins[_REPOSITORY_PIN[distribution]]
                if distribution == "nvidia-cuda-runtime":
                    # The build row picks the minor, and the file pin names only one row, so
                    # compare what the builder itself requires: the CUDA major.
                    pin = pin.split(".")[0]
                if (
                    installed.release[: len(Version(pin).release)]
                    != Version(pin).release
                ):
                    reject(
                        f"the repository pins {_REPOSITORY_PIN[distribution]} {pin}, but this "
                        f"wheel was built against {distribution} {installed}"
                    )
                expected_version = installed.public
            matched = [
                r for r in requirements if canonicalize_name(r.name) == distribution
            ]
            if (
                len(matched) != 1
                or str(matched[0].specifier) != f"=={expected_version}"
                or matched[0].marker
                or matched[0].extras
                or matched[0].url
            ):
                reason = (
                    "the repository pins"
                    if distribution == "executorch"
                    else "the build used"
                )
                reject(
                    f"{reason} {distribution}=={expected_version}, but the wheel requires {matched}"
                )
        # The loop checks each of the three it names; a fourth requirement is invisible to it, and an
        # unlabelled one clears the local-label check below as well.
        unexpected = sorted(
            str(requirement)
            for requirement in requirements
            if canonicalize_name(requirement.name)
            not in linked_distributions + _UNPINNED_DISTRIBUTIONS
        )
        if unexpected:
            reject(f"the wheel requires more than the delegate links: {unexpected}")
        # Only the ExecuTorch requirement carries the label, for the reason given above. The loop
        # builds the other two from the public version, so a label on anything else is the wheel
        # narrowed for no reason.
        label_allowed = {"executorch"}
        labelled = [
            requirement
            for requirement in requirements
            if "+" in str(requirement.specifier)
            and canonicalize_name(requirement.name) not in label_allowed
        ]
        if labelled:
            reject(
                f"a requirement this delegate does not link carries a local label: {labelled}"
            )
        # Reading every member verifies its RECORD hash, including the delegate payload.
        for filename in names:
            if not filename.endswith("/"):
                archive.read(filename)
    print(
        f"Validated {args.wheel.name}: one delegate, matching dependencies and {expected_tag}"
    )


if __name__ == "__main__":
    main()
