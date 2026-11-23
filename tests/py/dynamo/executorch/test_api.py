# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import ast
import errno
import importlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from torch._library.fake_class_registry import FakeScriptObject
from torch._subclasses.fake_tensor import FakeTensor
from torch.export.graph_signature import InputKind

# Guarded, because this one import used to stop the whole file being collected wherever
# Torch-TensorRT itself was not installed, which left every test in it unrun for the sake of the few
# that need the exporter.
try:
    from torch_tensorrt.dynamo._exporter import _resolve_lifted_custom_obj, lift
except ImportError:  # pragma: no cover
    _resolve_lifted_custom_obj = None
    lift = None

_needs_exporter = pytest.mark.skipif(
    importlib.util.find_spec("torch_tensorrt") is None,
    reason="needs Torch-TensorRT installed for its exporter internals",
)
_needs_torch_tensorrt = pytest.mark.skipif(
    importlib.util.find_spec("torch_tensorrt") is None,
    reason="needs Torch-TensorRT installed",
)

# CMake command names are case-insensitive, so IF(FALSE) and If(FALSE) open the same block a
# case-sensitive pattern misses. Every block command counts, not just if(): wrapping the guard in
# while(FALSE) or in an uncalled function() hides it just as completely. Measured with real cmake
# builds: all four spellings produced a delegate needing libcudart.so.12, which is what the guard
# exists to stop, with the wiring test green.
_CMAKE_BLOCK_OPEN = r"(?:if|while|foreach|function|macro|block)\s*\("
_CMAKE_BLOCK_CLOSE = r"end(?:if|while|foreach|function|macro|block)\s*\("


@pytest.mark.unit
def test_the_install_script_puts_the_cuda_runtime_on_the_library_path():
    """The CUDA 13 runtime directory must be available to the reference runner.

    Driven by running the script's own lines, because looking for the two words in the file left
    the entire export block deletable with this still passing: both words live in the case
    statement above it.
    """
    script = (_REPO_ROOT / ".github/scripts/install-torch-tensorrt.sh").read_text(
        encoding="utf-8"
    )
    start = script.index('case "${CU_VERSION}" in')
    block = script[start : script.index("\nfi\n", start) + len("\nfi")]
    for cu_version, expected in (("cu130", "/site/nvidia/cu13/lib"), ("cu126", "")):
        result = subprocess.run(
            [
                "bash",
                "-c",
                f'CU_VERSION={cu_version}\nSITE_PACKAGES=/site\nLD_LIBRARY_PATH=""\n'
                f'{block}\necho "${{LD_LIBRARY_PATH}}"',
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected, result.stdout


@pytest.mark.parametrize("branch", ["windows", "linux"])
@pytest.mark.unit
def test_the_install_script_does_not_install_the_companion_as_the_main_wheel(
    tmp_path, branch
):
    """The two wheel names share a prefix, so a glob written for the main one matches the companion
    too and installs it in the same breath, which is how a delegate meant to be optional became
    mandatory. Driven by running the script's own selection loop over two named files, rather than
    by looking for words in it: the words that used to be checked here are on the base branch as
    well, so they could not tell the two versions apart.

    Both arms, because each carries its own copy of the loop. Taking the first one in the file
    covered Windows alone, so deleting the exclusion from the Linux arm, which is the one every
    Linux row runs, left this passing.
    """
    script = (_REPO_ROOT / ".github/scripts/install-torch-tensorrt.sh").read_text(
        encoding="utf-8"
    )
    loops = []
    at = script.find('wheels=""')
    while at != -1:
        loops.append(script[at : script.index("done", at) + len("done")])
        at = script.find('wheels=""', at + 1)
    assert len(loops) == 2, (
        "expected one wheel selection loop per platform arm, so that each arm is covered; "
        f"found {len(loops)}"
    )
    # The Windows arm reads the runner's artifact directory; the Linux arm globs the build
    # directory the container mounts, so point it at the fixture instead.
    loop = loops[0 if branch == "windows" else 1]
    if branch == "linux":
        assert "/opt/torch-tensorrt-builds" in loop, loop
        loop = loop.replace("/opt/torch-tensorrt-builds", str(tmp_path))
    else:
        assert "RUNNER_ARTIFACT_DIR" in loop, loop
    for name in (
        "torch_tensorrt-2.15.0-cp312-cp312-linux_x86_64.whl",
        "torch_tensorrt_rtx-2.15.0-cp312-cp312-linux_x86_64.whl",
        "torch_tensorrt_executorch_runtime-0.2.0-py3-none-linux_x86_64.whl",
        "torch_tensorrt_executorch_rtx_runtime-0.2.0-py3-none-linux_x86_64.whl",
    ):
        (tmp_path / name).touch()
    result = subprocess.run(
        ["bash", "-c", f'RUNNER_ARTIFACT_DIR={tmp_path} \n{loop}\necho "${{wheels}}"'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    selected = result.stdout.split()
    assert any("torch_tensorrt-2.15.0" in w for w in selected), selected
    assert any("torch_tensorrt_rtx-2.15.0" in w for w in selected), selected
    assert not any("executorch" in w for w in selected), selected


@pytest.mark.unit
def test_the_examples_load_through_the_public_runtime_api() -> None:
    """The examples must not show the underscore-prefixed loader inside the pybindings extension.

    It is private, so it can change without notice, and an example is the one place a reader
    copies from. An earlier version of this check required that loader and forbade the public one,
    on the theory that only it backs a device-tagged arena with device memory. That was measured
    and is false: both load, both run, and the worst error against eager agrees to the digit on
    every arrangement, including a graph split with ExecuTorch's own CUDA backend.
    """
    for name in ("load_model.py", "load_model_device_resident.py"):
        source = (
            _REPO_ROOT / "examples/executorch_reference_runner" / name
        ).read_text()
        tree = ast.parse(source)
        calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
        assert any(
            isinstance(call, ast.Attribute) and call.attr == "load_program"
            for call in calls
        ), f"{name} does not load through executorch.runtime"
        assert any(
            isinstance(call, ast.Attribute) and call.attr == "execute" for call in calls
        ), f"{name} does not run through the public Method api"
        assert (
            "_load_for_executorch" not in source
        ), f"{name} reaches into the private loader"


def _is_importable_module(name: str) -> bool:
    """Whether ``name`` is a module, so reaching through it needs its own import.

    find_spec raises rather than returning None for a dotted name whose parent is a module but
    whose child is an ordinary attribute: ``sys.modules`` gives ModuleNotFoundError, "__path__
    attribute not found on 'sys'". Treating that as "not a module" is the point, since an attribute
    is reachable without a second import.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (AttributeError, ImportError, ValueError):
        return False


@pytest.mark.unit
def test_the_runtime_package_imports_every_submodule_it_reaches_through():
    """Every dotted module the runtime package uses must be imported, not assumed.

    ``import importlib`` does not bind ``importlib.util``: the attribute exists only once something
    else in the process has imported that submodule. The package used ``importlib.util.find_spec``
    on the strength of a bare ``import importlib``, which worked whenever torch was imported first,
    since torch pulls the submodule in, and raised AttributeError when the runtime wheel was
    imported on its own. Compiling the module here is not enough to catch it, because the attribute
    is only read at call time, so match the source against what it imports.
    """
    source = _RUNTIME_INIT_PY.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None:
                    parts = alias.name.split(".")
                    for index in range(len(parts)):
                        imported.add(".".join(parts[: index + 1]))
                else:
                    imported.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}")
                imported.add(alias.asname or alias.name)

    used: set[str] = set()
    for node in ast.walk(tree):
        # Only two-level attribute reads, so importlib.util.find_spec yields importlib.util rather
        # than the function. A deeper chain would report a name that is never importable.
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
        ):
            used.add(f"{node.value.value.id}.{node.value.attr}")

    # os imports its public path alias itself; other dotted modules need their own import.
    missing = sorted(
        name
        for name in used
        if name.split(".")[0] in imported
        and name not in imported
        and name != "os.path"
        and _is_importable_module(name)
    )
    assert not missing, (
        "the runtime package reaches through a submodule it never imports, so the attribute exists "
        f"only when another import happens to have loaded it first: {missing}. Import it explicitly."
    )


@_needs_torch_tensorrt
@pytest.mark.unit
def test_lazy_import_error_when_executorch_missing(monkeypatch):
    import torch_tensorrt

    original_module = sys.modules.pop("torch_tensorrt.executorch", None)
    original_attribute = getattr(torch_tensorrt, "executorch", None)
    if hasattr(torch_tensorrt, "executorch"):
        delattr(torch_tensorrt, "executorch")
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name, package=None):
        if name == "executorch.exir":
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    module = importlib.import_module("torch_tensorrt.executorch")

    with pytest.raises(ImportError, match=r"torch_tensorrt(?:_rtx)?\[executorch\]"):
        _ = module.TensorRTBackend

    sys.modules.pop("torch_tensorrt.executorch", None)
    if original_module is not None:
        sys.modules["torch_tensorrt.executorch"] = original_module
    if original_attribute is not None:
        torch_tensorrt.executorch = original_attribute
    elif hasattr(torch_tensorrt, "executorch"):
        delattr(torch_tensorrt, "executorch")


@_needs_torch_tensorrt
@pytest.mark.unit
def test_save_executorch_error_when_executorch_missing(monkeypatch, tmp_path):
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name, package=None):
        if name == "executorch.exir":
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    from torch_tensorrt._compile import save

    with pytest.raises(ImportError, match=r"torch_tensorrt(?:_rtx)?\[executorch\]"):
        save(
            torch.nn.Linear(1, 1),
            str(tmp_path / "model.pte"),
            output_format="executorch",
        )


_PUBLIC_API_SYMBOLS = (
    "TensorRTRTXBackend",
    "get_edge_compile_config",
    "TensorRTPartitioner",
    "TensorRTBackend",
    "export",
    "zero_copy_backend_config",
    "check_zero_copy_kv",
)


@_needs_torch_tensorrt
@pytest.mark.unit
def test_public_api_symbols_present():
    module = importlib.import_module("torch_tensorrt.executorch")
    assert set(module.__all__) == set(_PUBLIC_API_SYMBOLS)
    assert "Program" not in module.__all__
    assert "load" not in module.__all__
    assert "to_executorch" not in module.__all__


@_needs_torch_tensorrt
@pytest.mark.unit
def test_public_api_symbols_are_bound_not_just_advertised():
    # __all__ is a literal written out in both branches of the
    # _has_executorch_exir() guard, so reading it cannot tell whether the
    # package binds what it advertises. Resolve each name instead.
    module = importlib.import_module("torch_tensorrt.executorch")
    if module._has_executorch_exir():
        for name in _PUBLIC_API_SYMBOLS:
            assert getattr(module, name) is not None
    else:
        for name in _PUBLIC_API_SYMBOLS:
            with pytest.raises(ImportError, match=name):
                getattr(module, name)


@pytest.mark.unit
def test_python_only_wheel_packages_the_executorch_export_ops():
    """The placeholder registration module must not live in the C++-only arm."""
    tree = ast.parse(_SETUP_PY.read_text(encoding="utf-8"))
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"dynamo_packages", "dynamo_package_dir"}
    }
    package = "torch_tensorrt.dynamo.runtime.meta_ops"
    assert package in assignments["dynamo_packages"]
    assert package in assignments["dynamo_package_dir"]


_REPO_ROOT = Path(__file__).resolve().parents[4]
_SETUP_PY = _REPO_ROOT / "setup.py"
_FILTER_MATRIX_PY = _REPO_ROOT / ".github/scripts/filter-matrix.py"


def _filter_matrix_declarations() -> dict[str, object]:
    """Module-level literals declared by the matrix filter script."""
    declared: dict[str, object] = {}
    for node in ast.parse(_FILTER_MATRIX_PY.read_text(encoding="utf-8")).body:
        target = getattr(node, "target", None) or next(
            iter(getattr(node, "targets", [])), None
        )
        if isinstance(target, ast.Name) and isinstance(
            getattr(node, "value", None), (ast.List, ast.Constant)
        ):
            declared[target.id] = ast.literal_eval(node.value)
    return declared


def _executorch_cuda_rows() -> set[str]:
    """CUDA rows the delegate can take: the wheel matrix filtered to its CUDA major.

    Read from the filter script rather than restated, so this asserts the two agree.
    """
    declared = _filter_matrix_declarations()
    major = declared["EXECUTORCH_CUDA_MAJOR"]
    return {
        cuda
        for cuda in declared["x86_cuda_versions"]  # type: ignore[union-attr]
        if re.fullmatch(rf"cu{major}\d+", cuda)
    }


_RUNTIME_SETUP_PY = _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/setup.py"
_RUNTIME_INIT_PY = (
    _REPO_ROOT
    / "py/torch-tensorrt-executorch-runtime/torch_tensorrt_executorch_runtime/__init__.py"
)

# The RUNPATH the build declares, TORCH_TENSORRT_DELEGATE_RUNPATH in native/CMakeLists.txt joined
# with ':'. Production hands this to the guard as its fourth argument, which selects the
# exact-whole-RUNPATH branch.
_GUARD_GOOD_RUNPATH = (
    "$ORIGIN:$ORIGIN/../../executorch/lib:$ORIGIN/../../tensorrt_libs"
    ":$ORIGIN/../../nvidia/cu13/lib"
)
# The same for a TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME build, which also reaches TensorRT's lean wheel.
_GUARD_LEAN_RUNPATH = (
    "$ORIGIN:$ORIGIN/../../executorch/lib:$ORIGIN/../../tensorrt_lean_libs"
    ":$ORIGIN/../../tensorrt_libs:$ORIGIN/../../nvidia/cu13/lib"
)
_GUARD_LEAN_CASES = {
    "lean_runtime",
    "lean_build_links_libnvinfer",
    "lean_runtime_without_build_runpath",
}
# Cases kept on the 3-argument invocation so the fallback branch (the elif in the guard that
# spot-checks for '$ORIGIN/../../executorch/lib' when no expected RUNPATH is passed) and the
# absolute-entry check below it stay covered. Everything else runs with the fourth argument the
# way production does, exercising the exact-whole-RUNPATH branch.
_THREE_ARG_CASES = {
    "wrong_depth_runpath",
    "runpath_missing_executorch",
    "absolute_runpath",
    "runpath_fallback_reaches_executorch",
    "lean_runtime_without_build_runpath",
}


@pytest.mark.unit
@pytest.mark.parametrize(
    "case", ["present", "absent", "optional", "repeat", "function", "versioned"]
)
def test_the_cmake_package_defines_a_linkable_target(tmp_path, case):
    """Discover the fixed wheel library and restore outputs in each caller's scope."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not installed")
    config = _RUNTIME_SETUP_PY.parent / "cmake/executorch_backend_tensorrt-config.cmake"
    prefix = tmp_path / "prefix"
    cmake_dir = prefix / "lib/cmake/executorch_backend_tensorrt"
    cmake_dir.mkdir(parents=True)
    shutil.copy2(config, cmake_dir / config.name)
    library = prefix / "lib/libexecutorch_backend_tensorrt.so"
    if case not in {"absent", "optional"}:
        library.write_bytes(b"stub")
    if case == "versioned":
        library.with_suffix(".so.9").write_bytes(b"decoy")

    discovery = "find_package(executorch_backend_tensorrt REQUIRED)\n"
    if case == "repeat":
        discovery += (
            "unset(EXECUTORCH_BACKEND_TENSORRT_LIBRARIES)\n"
            "find_package(executorch_backend_tensorrt REQUIRED)\n"
        )
    elif case == "function":
        discovery = (
            "function(discover)\n"
            + discovery
            + "endfunction()\ndiscover()\n"
            + discovery
        )
    elif case == "optional":
        discovery = "find_package(executorch_backend_tensorrt QUIET)\n"
    if case in {"absent", "optional"}:
        checks = (
            "if(executorch_backend_tensorrt_FOUND OR TARGET executorch::backend_tensorrt)\n"
            '  message(FATAL_ERROR "missing delegate accepted")\nendif()\n'
        )
    else:
        checks = (
            'if(NOT EXECUTORCH_BACKEND_TENSORRT_LIBRARIES STREQUAL "executorch::backend_tensorrt")\n'
            '  message(FATAL_ERROR "missing library list")\nendif()\n'
            "get_target_property(location executorch::backend_tensorrt IMPORTED_LOCATION)\n"
            f'if(NOT location STREQUAL "{library}")\n'
            '  message(FATAL_ERROR "wrong delegate selected: ${location}")\nendif()\n'
            "get_target_property(options executorch::backend_tensorrt INTERFACE_LINK_OPTIONS)\n"
            'if(NOT options MATCHES "no-as-needed")\n'
            '  message(FATAL_ERROR "missing retention options")\nendif()\n'
        )
    app = tmp_path / "app"
    app.mkdir()
    (app / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(probe LANGUAGES NONE)\n"
        + discovery
        + checks
    )
    result = subprocess.run(
        [
            cmake,
            "-S",
            str(app),
            "-B",
            str(tmp_path / "build"),
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_SYSTEM_NAME=Linux",
        ],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    if case == "absent":
        assert result.returncode != 0, output
        assert "EXECUTORCH_BACKEND_TENSORRT_BACKEND_LIBRARY" in output, output
    else:
        assert result.returncode == 0, output


@pytest.mark.unit
@pytest.mark.parametrize("removed", ["required", "not_found", "outputs", "fixed_name"])
def test_cmake_discovery_rejects_removed_guards(monkeypatch, tmp_path, removed):
    config = _RUNTIME_SETUP_PY.parent / "cmake/executorch_backend_tensorrt-config.cmake"
    text = config.read_text()
    if removed == "required":
        text, count = re.subn(
            r"find_package_handle_standard_args\(\s*executorch_backend_tensorrt\s*"
            r"REQUIRED_VARS \$\{_executorch_backend_tensorrt_required_vars\}\s*\)",
            "",
            text,
        )
        assert count == 1
        case = "absent"
    elif removed == "not_found":
        original = "if(NOT executorch_backend_tensorrt_FOUND)\n  return()\nendif()"
        assert text.count(original) == 1
        text = text.replace(original, "")
        case = "optional"
    elif removed == "outputs":
        original = (
            "set(EXECUTORCH_BACKEND_TENSORRT_LIBRARIES executorch::backend_tensorrt)"
        )
        assert text.count(original) == 1
        text = text.replace(original, "") + "\n" + original + "\n"
        case = "repeat"
    else:
        assert "libexecutorch_backend_tensorrt.so" in text
        text = text.replace(
            "libexecutorch_backend_tensorrt.so", "libexecutorch_backend_tensorrt.so.9"
        )
        case = "versioned"
    copied = tmp_path / "source/cmake" / config.name
    copied.parent.mkdir(parents=True)
    copied.write_text(text)
    monkeypatch.setitem(globals(), "_RUNTIME_SETUP_PY", copied.parents[1] / "setup.py")
    with pytest.raises(AssertionError):
        test_the_cmake_package_defines_a_linkable_target(tmp_path, case)


@pytest.mark.unit
def test_the_delegate_follows_the_main_wheels_cuda_versions():
    """The delegate follows the validated CUDA 13 nightly rows on both Linux architectures."""
    matrix = {
        "include": [
            {
                "python_version": "3.12",
                "desired_cuda": cuda,
                "gpu_arch_version": cuda[2:],
                "gpu_arch_type": arch_type,
                "validation_runner": "runner",
                "container_image": "image",
                "package_type": "wheel",
                "build_name": f"b_{cuda}_{arch}",
                "channel": "nightly",
                "upload_to_base_dir": "d",
                "stable_version": "s",
                "use-rtx": "false",
                "os": os_name,
                "arch": arch,
            }
            for cuda in ("cu126", "cu130", "cu132", "cu134")
            for os_name, arch, arch_type in (
                ("linux", "x86_64", "cuda"),
                ("linux-aarch64", "aarch64", "cuda-aarch64"),
            )
        ]
    }
    result = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / ".github/scripts/filter-matrix.py"),
            "--executorch-runtime",
            "--matrix",
            json.dumps(matrix),
            "--use-rtx",
            "false",
            "--limit-pr-builds",
            "false",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = json.loads(result.stdout.strip().splitlines()[-1])["include"]
    by_arch = {}
    for row in rows:
        by_arch.setdefault(row["os"], set()).add(row["desired_cuda"])

    assert by_arch == {
        "linux": _executorch_cuda_rows(),
        "linux-aarch64": _executorch_cuda_rows(),
    }


@pytest.mark.unit
def test_the_delegate_flag_drops_a_cuda_12_row_the_ordinary_filter_keeps(capsys):
    """Measure the CUDA 13 gate where it is the only thing that can drop the row.

    Both row lists are CUDA 13 only, so the ordinary filter already drops every CUDA 12 row and a
    test that runs the script as a subprocess cannot tell the gate from that: deleting the gate
    leaves it green. Widening the lists in process leaves the gate standing alone.
    """
    spec = importlib.util.spec_from_file_location("filter_matrix", _FILTER_MATRIX_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.x86_cuda_versions = ["cu126", "cu134"]
    module.arm_cuda_versions = ["cu126", "cu134"]
    matrix = json.dumps(
        {
            "include": [
                {
                    "python_version": "3.12",
                    "desired_cuda": cuda,
                    "gpu_arch_type": "cuda",
                }
                for cuda in ("cu126", "cu134")
            ]
        }
    )

    def kept(*extra: str) -> set[str]:
        module.main(["--matrix", matrix, *extra])
        return {
            row["desired_cuda"]
            for row in json.loads(capsys.readouterr().out)["include"]
        }

    assert kept() == {"cu126", "cu134"}
    assert kept("--executorch-runtime") == {"cu134"}


@pytest.mark.parametrize(
    "workflow",
    [
        "executorch-test-linux.yml",
        "release-linux-x86_64.yml",
        "release-linux-aarch64.yml",
    ],
)
@pytest.mark.parametrize("channel", ["nightly", "test"])
@pytest.mark.unit
def test_runtime_workflows_filter_cuda_12_without_changing_main_releases(
    tmp_path, workflow, channel
):
    """Run the real matrix steps; release rows must survive companion-only CUDA gating."""
    import shlex

    import yaml

    jobs = yaml.safe_load((_REPO_ROOT / ".github/workflows" / workflow).read_text())[
        "jobs"
    ]
    release = workflow.startswith("release-")
    job_name = "generate-release-wheel-matrix" if release else "filter-matrix"
    job = jobs[job_name]
    step = next(step for step in job["steps"] if step.get("id") == "generate")
    arch = "cuda-aarch64" if "aarch64" in workflow else "cuda"
    matrix = {
        "include": [
            {
                "python_version": "3.12",
                "desired_cuda": cuda,
                "gpu_arch_type": arch,
                "channel": channel,
            }
            for cuda in ("cu126", "cu130", "cu132", "cu134")
        ]
    }
    script = re.sub(
        r"\$\{\{ toJSON\([^\n]+\) \}\}",
        lambda _: shlex.quote(json.dumps(matrix)),
        step["run"],
    )
    script = re.sub(r"\$\{\{[^\n]+\}\}", "false", script)
    output = tmp_path / "outputs"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    result = subprocess.run(
        ["bash", "-c", script], cwd=_REPO_ROOT, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if release:
        assert "executorch-matrix" not in job["outputs"]
        assert "release-executorch-runtime-wheel-artifacts" not in jobs
        assert (
            jobs["release-wheel-artifacts"]["with"]["build-executorch-runtime"] is True
        )
        assert jobs["release-wheel-artifacts"]["with"]["build-matrix"] == (
            "${{ needs.generate-release-wheel-matrix.outputs.matrix }}"
        )
        ordinary = {
            row["desired_cuda"] for row in json.loads(outputs["matrix"])["include"]
        }
        assert ordinary == _executorch_cuda_rows()
        return
    selected = outputs["matrix"]
    assert {
        row["desired_cuda"] for row in json.loads(selected)["include"]
    } == _executorch_cuda_rows()


@pytest.mark.parametrize(
    "arch,is_jetpack,python_only,floor,retag",
    [
        ("x86_64", False, False, "2_28", None),
        ("aarch64", False, False, "2_35", "manylinux_2_39_aarch64"),
        # JetPack and Python-only wheels keep the manylinux_2_28 repair.
        ("aarch64", True, False, "2_35", None),
        ("aarch64", False, True, "2_35", None),
    ],
    ids=["x86_64", "aarch64", "aarch64_jetpack", "aarch64_python_only"],
)
@pytest.mark.unit
def test_shared_repair_preserves_the_companion_payload(
    tmp_path, arch, is_jetpack, python_only, floor, retag
):
    """Run the shared repair loop with real wheels and check tags, hashes, and routing."""
    from email.parser import BytesParser

    from wheel.wheelfile import WheelFile

    dist = tmp_path / "dist"
    dist.mkdir()
    name = "torch_tensorrt_executorch_runtime-0.1.0"
    wheel = dist / f"{name}-py3-none-linux_{arch}.whl"
    payload = b"ELF fixture: repair must not change the delegate"
    member = "torch_tensorrt_executorch_runtime/lib/libexecutorch_backend_tensorrt.so"
    with WheelFile(wheel, "w") as archive:
        archive.writestr(member, payload)
        archive.writestr(
            f"{name}.dist-info/WHEEL",
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-linux_{arch}\n",
        )
        archive.writestr(
            f"{name}.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: torch-tensorrt-executorch-runtime\nVersion: 0.1.0\n",
        )
    standard_name = "torch_tensorrt-2.15.0"
    standard = dist / f"{standard_name}-cp312-cp312-linux_{arch}.whl"
    with WheelFile(standard, "w") as archive:
        archive.writestr(
            f"{standard_name}.dist-info/WHEEL",
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_{arch}\n",
        )
        archive.writestr(
            f"{standard_name}.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: torch-tensorrt\nVersion: 2.15.0\n",
        )
    repair = tmp_path / "test-infra/.github/scripts/repair_manylinux_2_28.sh"
    repair.parent.mkdir(parents=True)
    repair.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$REPAIR_CALLS"\n')
    repair.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # The step installs a newer wheel package, which must not change the test environment.
    (bin_dir / "python").write_text(
        f'#!/bin/sh\n[ "$1 $2" = "-m pip" ] && exit 0\nexec "{sys.executable}" "$@"\n'
    )
    (bin_dir / "python").chmod(0o755)
    build_env = tmp_path / "build-env"
    build_env.write_text("export CONDA_RUN=''\n")
    calls = tmp_path / "repair-calls"
    step = next(
        step
        for step in _runtime_build_steps()
        if step.get("name") == "Repair Manylinux_2_28 Wheel"
    )
    script = (
        step["run"]
        .replace("${{ inputs.repository }}", str(tmp_path))
        .replace("${{ inputs.is-jetpack }}", str(is_jetpack).lower())
        .replace("${{ inputs.python-only }}", str(python_only).lower())
    )
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "BUILD_ENV_FILE": str(build_env),
            "ARCH": arch,
            "REPAIR_CALLS": str(calls),
        },
        timeout=30,
    )
    (tmp_path / "stdout.log").write_text(result.stdout)
    (tmp_path / "stderr.log").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    if retag:
        # Built in manylinux_2_39, the SBSA wheel needs that floor rather than 2_28.
        assert not calls.exists()
        assert (dist / f"{standard_name}-cp312-cp312-{retag}.whl").exists()
    else:
        assert calls.read_text().splitlines() == [str(standard)]
    assert not wheel.exists()
    tag = f"py3-none-manylinux_{floor}_{arch}"
    with WheelFile(dist / f"{name}-{tag}.whl") as archive:
        assert archive.read(member) == payload
        metadata = BytesParser().parsebytes(archive.read(f"{name}.dist-info/WHEEL"))
        assert metadata.get_all("Tag") == [tag]
        assert metadata["Root-Is-Purelib"] == "false"
        for member in archive.namelist():
            archive.read(member)


def _runtime_build_steps():
    import yaml

    workflow = yaml.safe_load(
        (_REPO_ROOT / ".github/workflows/build_linux.yml").read_text()
    )
    return workflow["jobs"]["build"]["steps"]


@pytest.mark.unit
def test_artifact_checks_run_after_the_shared_build():
    """Artifact checks do not depend on GPU availability."""
    steps = _runtime_build_steps()
    check = next(
        step
        for step in steps
        if step.get("name") == "Check the retagged ExecuTorch runtime wheel"
    )
    assert check["if"] == "${{ steps.executorch-runtime.outcome == 'success' }}"
    assert "torch.cuda.is_available" not in check["run"]
    assert "ldd -r" in check["run"]


@pytest.mark.unit
def test_the_build_script_never_imports_torch_tensorrt():
    """Building must not require a GPU through a compiler-package import.

    The lowering passes query CUDA device capability at import time. Locate the
    installed main wheel through distribution metadata on either architecture.
    """
    script = next(
        step["run"]
        for step in _runtime_build_steps()
        if step.get("id") == "executorch-runtime"
    )

    for forbidden in (
        "import torch_tensorrt\n",
        "from torch_tensorrt",
        "import torch_tensorrt ",
    ):
        assert forbidden not in script, (
            f"the build script contains {forbidden.strip()!r}, which pulls in "
            "torch.cuda.get_device_capability() at import time and fails on a builder with no GPU"
        )
    # torch_tensorrt_executorch_runtime is a different distribution and is fine: it dlopens the
    # delegate and never imports the compiler package
    bare = [
        line
        for line in script.splitlines()
        if "torch_tensorrt" in line
        and "torch_tensorrt_executorch_runtime" not in line
        and "torch-tensorrt" not in line
        and line.strip().startswith(("python", "import", "from"))
    ]
    assert not bare, f"the build script still imports torch_tensorrt: {bare}"


@pytest.mark.unit
@pytest.mark.parametrize("use_rtx", [False, True], ids=["standard", "rtx"])
def test_the_delegate_is_built_for_every_architecture_the_main_wheel_ships(use_rtx):
    """Both Linux architectures build each engine family's matching companion."""
    import yaml

    workflows = _REPO_ROOT / ".github/workflows"
    shared = yaml.safe_load((workflows / "_test-linux.yml").read_text())["jobs"][
        "build"
    ]
    assert shared["uses"] == "./.github/workflows/build_linux.yml"
    assert shared["with"]["architecture"] == "${{ inputs.architecture }}"
    assert shared["with"]["build-executorch-runtime"] == "${{ !inputs.python-only }}"
    for filename, arch, os_name in (
        ("ci-linux-x86_64.yml", "x86_64", "linux"),
        ("ci-sbsa.yml", "aarch64", "linux-aarch64"),
    ):
        jobs = yaml.safe_load((workflows / filename).read_text())["jobs"]
        assert jobs["generate-matrix"]["with"]["os"] == os_name
        callers = [
            job
            for job in jobs.values()
            if job.get("uses") == "./.github/workflows/_test-linux.yml"
            and not job["with"].get("python-only")
            and job["with"].get("use-rtx", False) == use_rtx
        ]
        assert callers
        assert all(job["with"].get("architecture", "x86_64") == arch for job in callers)
        assert "executorch-runtime-build" not in jobs
    steps = _runtime_build_steps()
    build_at = next(
        i for i, step in enumerate(steps) if step.get("id") == "executorch-runtime"
    )
    assert any(
        step.get("name") == "Build the wheel (setup-py)" for step in steps[:build_at]
    )
    assert not (workflows / "executorch-build-linux.yml").exists()


def _cmake_code_only(source: str) -> str:
    """CMake source with its comments removed, so a reading cannot be satisfied by one.

    A hash starts a comment unless it sits inside a quoted string, and a hash followed by an open
    bracket starts a block that runs to the matching close. Both forms hid a deleted argument from
    this file's checks while they stayed green.
    """
    out: list[str] = []
    rest = source
    while True:
        start = -1
        quoted = False
        for i, ch in enumerate(rest):
            if ch == '"' and (i == 0 or rest[i - 1] != "\\"):
                quoted = not quoted
            elif ch == "#" and not quoted:
                start = i
                break
            elif ch == "\n":
                quoted = False
        if start < 0:
            out.append(rest)
            break
        out.append(rest[:start])
        after = rest[start + 1 :]
        if after.startswith("[["):
            end = after.find("]]")
            rest = after[end + 2 :] if end >= 0 else ""
        else:
            nl = after.find("\n")
            rest = after[nl:] if nl >= 0 else ""
    return "".join(out)


@pytest.mark.unit
def test_the_guard_is_given_the_platform_it_must_compare_against():
    """Production passes the full architecture-specific tag to the artifact guard."""
    # Stripped once, here, so every reading below sees code. Stripping the slice instead left the
    # set() search twelve lines down reading raw text, where a commented-out assignment matched.
    cmake = _cmake_code_only(
        (
            _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
        ).read_text(encoding="utf-8")
    )
    guard = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime/native/check_imports_executorch_runtime.sh"
    ).read_text(encoding="utf-8")

    assert "TORCH_TENSORRT_MANYLINUX_TAG" in cmake, (
        "the build never computes a manylinux tag, so the guard receives nothing and skips the "
        "symbol version ceiling without saying so"
    )
    invocation = cmake[cmake.index("check_imports_executorch_runtime.sh") :]
    invocation = invocation[: invocation.index("VERBATIM")]
    assert (
        "${TORCH_TENSORRT_MANYLINUX_TAG}" in invocation
    ), "the tag is computed but not passed to the guard, so the ceiling is skipped"
    assert (
        'manylinux_tag="${5-}"' in guard
    ), "the guard does not read a fifth argument, so the tag the build passes is ignored"
    # Per architecture, not one constant. Asserted on the set() calls rather than on the text,
    # because the tag names also appear in the comment explaining why they differ, so a substring
    # search stayed green when both branches were collapsed to the same value.
    assigned = set(
        re.findall(r"set\(TORCH_TENSORRT_MANYLINUX_TAG \"([^\"]+)\"\)", cmake)
    )
    assert assigned == {"manylinux_2_28_x86_64", "manylinux_2_35_aarch64"}, (
        "the build assigns "
        f"{sorted(assigned)} as its manylinux tag, but the two architectures ship under different "
        "platforms and using one for both rejects the aarch64 row for requiring exactly what its "
        "own builder image provides"
    )
    for tag in ("_2_28_x86_64", "_2_35_aarch64"):
        assert tag in guard, f"the guard has no floor entry for manylinux{tag}"


@pytest.mark.unit
def test_the_wheel_ships_a_cmake_package_for_cpp_consumers():
    """The delegate has to be linkable from C++, not just importable from Python.

    ExecuTorch ships each of its backends as a prebuilt shared library plus a CMake package, so a
    C++ app links ``executorch::backend_cuda`` and the backend registers itself. This wheel is an
    out-of-tree backend and needs the same two pieces, or its shared library is reachable only by
    building this repository from source.

    Three things are asserted because each fails differently. Without the config file there is no
    target to link. With the library outside ``lib/`` the config cannot find it, and the Python
    loader and the C++ consumer would disagree about where it lives. Without ``--no-as-needed`` the
    link succeeds and the backend silently never registers, which is the worst of the three because
    it fails at run time with an unregistered backend rather than at build time.
    """
    package_dir = _REPO_ROOT / "py/torch-tensorrt-executorch-runtime"
    config = package_dir / "cmake/executorch_backend_tensorrt-config.cmake"
    assert (
        config.is_file()
    ), "no CMake package config, so a C++ app cannot link the delegate out of the wheel"
    config_text = config.read_text(encoding="utf-8")

    assert (
        "SHARED IMPORTED" in config_text
    ), "the config does not define an imported shared library target"
    assert "/lib/${_executorch_backend_tensorrt_filename}" in config_text, (
        "the config does not look for the delegate under lib/, where the wheel installs it and "
        "where ExecuTorch keeps its own backends"
    )
    # Asserted against the LINKER: line, not the whole file, because the comment above it also says
    # --no-as-needed. A substring test over the file would pass on a config that explains the flag
    # and then does not pass it.
    link_options = [
        line
        for line in config_text.splitlines()
        if "LINKER:" in line and "no-as-needed" in line
    ]
    assert link_options, (
        "the config does not force the delegate onto the link line; nothing references a symbol "
        "it defines, so the linker would drop it and the backend would never register"
    )

    # A config that sits in the source tree and never reaches the wheel is the same as no config at
    # all, and the three checks above all passed with the call that copies it deleted. Read from the
    # parsed build step rather than the text, so a commented-out call does not satisfy it.
    build = ast.parse((package_dir / "setup.py").read_text(encoding="utf-8"))
    installer = "_install_cmake_package"
    calls = [
        node
        for node in ast.walk(build)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == installer
    ]
    assert calls, (
        f"the build never calls {installer}, so the config above stays in the source tree and the "
        "wheel ships without a CMake package"
    )
    assert "push-state" in link_options[0] and "pop-state" in link_options[0], (
        "--no-as-needed is not bracketed with push-state/pop-state, so it leaks into the rest of "
        "the consumer's link line"
    )

    # setup.py has to actually ship both files, and put the library where the config looks.
    setup_text = (package_dir / "setup.py").read_text(encoding="utf-8")
    for fragment in (
        "lib/cmake/{CMAKE_PACKAGE}/*.cmake",
        "lib/{DELEGATE_LIBRARY}",
    ):
        assert (
            fragment in setup_text
        ), f"setup.py does not package {fragment}, so the wheel would omit it"
    # The directory the build WRITES to has to be the one package_data names. Those are two
    # separate statements in setup.py, and when they disagree the build writes the CMake package
    # somewhere the wheel never collects, so the wheel ships no package at all and every C++
    # consumer fails at find_package. Asserting the path components rather than a joined string,
    # since setup.py builds it with pathlib.
    assert re.search(
        r'cmake_dir\s*=\s*package_dir\s*/\s*"lib"\s*/\s*"cmake"\s*/\s*CMAKE_PACKAGE',
        setup_text,
    ), (
        "setup.py writes the CMake package somewhere other than lib/cmake/executorch_backend_tensorrt, so "
        "it no longer agrees with the path package_data collects and the wheel would ship no "
        "CMake package"
    )
    assert "{CMAKE_PACKAGE}-config-version.cmake" in setup_text, (
        "setup.py writes no version file, so find_package(executorch_backend_tensorrt 2.15) would match "
        "any version at all"
    )
    # The package has to REFUSE a prefix with no library, rather than export a target pointing
    # nowhere. Without this gate find_package reports success and IMPORTED_LOCATION comes out empty,
    # which was measured: "FOUND_ANYWAY, IMPORTED_LOCATION=[]". The consumer then fails at link time
    # with a message that names neither this package nor the missing file.
    assert "find_package_handle_standard_args(" in config_text, (
        "the config never calls find_package_handle_standard_args, so a prefix with no delegate "
        "still reports success"
    )
    assert (
        "REQUIRED_VARS ${_executorch_backend_tensorrt_required_vars}" in config_text
        and "set(_executorch_backend_tensorrt_required_vars EXECUTORCH_BACKEND_TENSORRT_BACKEND_LIBRARY)"
        in config_text
    ), (
        "the library is not listed in REQUIRED_VARS, so find_package succeeds when the delegate is "
        "absent and exports a target with an empty IMPORTED_LOCATION"
    )
    assert "if(NOT executorch_backend_tensorrt_FOUND)" in config_text, (
        "the config does not return early when the library is missing, so it goes on to define an "
        "imported target from an empty path"
    )
    # The version file has to consult the upper end of a range and the major, not just ask whether
    # the installed version is at least the requested one. A lone VERSION_LESS accepts two requests
    # it must refuse: 2.14...<2.15 is handed 2.15, and a request for 1.0 is satisfied by 2.15, so a
    # consumer written against a different major links this delegate anyway. Both were measured
    # against write_basic_package_version_file(COMPATIBILITY SameMajorVersion), which refuses them.
    for required, why in (
        ("PACKAGE_FIND_VERSION_RANGE", "the upper end of a version range is ignored"),
        ("PACKAGE_FIND_VERSION_MAX", "a range's maximum is never compared"),
        ("PACKAGE_FIND_VERSION_MAJOR", "a request from another major is accepted"),
    ):
        assert required in setup_text, (
            f"the generated version file does not mention {required}, so {why} and find_package "
            "matches versions it was told not to"
        )


@pytest.mark.unit
def test_the_runtime_package_ships_no_runtime_api():
    """The delegate wheel registers a backend, and keeps the entry points it used to publish.

    It used to carry a ``runtime.py`` wrapping ExecuTorch's ``Runtime``/``Program``, which duplicated
    what ExecuTorch already exports and put a second inference API in a wheel whose only job is
    registration. The submodule inside the delegate package survives only because the published main
    wheel imports ``load`` from it by name, so deleting it would turn
    torch_tensorrt.load(format="executorch") into a ModuleNotFoundError for anyone who upgrades this
    package alone. It must be a forwarder and nothing more.
    """
    legacy_loader = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime"
        / "torch_tensorrt_executorch_runtime/runtime.py"
    )
    assert (
        legacy_loader.exists()
    ), "the published main wheel imports load from this submodule"
    loader_source = legacy_loader.read_text(encoding="utf-8")
    assert "DeprecationWarning" in loader_source, loader_source
    # It forwards to the main wheel's loader, not to ExecuTorch's. That is what returns the object
    # the published API returned, carrying run() and forward() and raising for a missing path.
    # Where that forwarding leads is checked where the shape matters, in test_load_compatibility.
    tree = ast.parse(loader_source)
    load = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "load"
    )
    returns = [
        ast.unparse(node.value)
        for node in ast.walk(load)
        if isinstance(node, ast.Return) and node.value is not None
    ]
    assert (
        returns
    ), "the forwarder returns nothing, so a caller of the published API gets None"
    # A forwarder, not a second inference API: no runtime or program wrapper may come back.
    for reintroduced in (
        "class Program",
        "class Runtime",
        "def run_method",
        "class Module",
    ):
        assert reintroduced not in loader_source, reintroduced

    # The registration surface, plus the two names the published wheel already exported. Removing
    # those outright breaks code written against it, so both stay as deprecated forwarders that
    # warn and hand back what ExecuTorch itself provides.
    delegate_init = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime"
        / "torch_tensorrt_executorch_runtime/__init__.py"
    ).read_text(encoding="utf-8")
    exported = ast.literal_eval(
        re.search(r"^__all__\s*=\s*(\[[^\]]*\])", delegate_init, re.MULTILINE).group(1)
    )
    assert set(exported) == {
        "BACKEND_NAME",
        "DelegateCompatibilityError",
        "activate",
        "get_runtime",
        "register",
    }, (
        "the delegate package exports something beyond its registration surface and the "
        f"entry points it has to keep: {sorted(exported)}"
    )
    # Both forward to ExecuTorch rather than returning None, so a caller that used the return value
    # of the published API still gets something usable. Read the parsed function rather than the
    # text: a substring is satisfied by a commented-out line, which is the shape of the change this
    # is meant to catch. What the forwarding actually does at run time is covered where the shims
    # are called, in test_shared_runtime_workflow.
    forwards = {"activate": "portable_lib", "get_runtime": "Runtime"}
    functions = {
        node.name: node
        for node in ast.parse(delegate_init).body
        if isinstance(node, ast.FunctionDef)
    }
    for name, expected in forwards.items():
        returns = [
            ast.unparse(node.value)
            for node in ast.walk(functions[name])
            if isinstance(node, ast.Return) and node.value is not None
        ]
        assert (
            returns
        ), f"{name} returns nothing, so a caller of the published API gets None"
        assert any(
            expected in returned for returned in returns
        ), f"{name} does not forward to {expected}: {returns}"


@pytest.mark.unit
def test_runtime_extension_has_dependency_wheel_rpaths():
    """The search path that actually ships is the patchelf literal, so assert on that one.

    The list is declared once and consumed twice: as INSTALL_RPATH for the linker, and as the
    value handed to ``patchelf --set-rpath``. patchelf runs ``--remove-rpath`` first, so only its
    copy reaches the artifact -- which is why this asserts that both consumers really do read the
    one declaration, rather than that two literals happen to agree today.

    Set equality rather than membership, so an entry silently added to the shipped path fails here
    too and has to be justified.
    """
    cmake = "\n".join(
        line
        for line in (
            _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "BUILD_WITH_INSTALL_RPATH ON" in cmake
    assert "-Wl,-Bsymbolic" not in cmake

    declared = re.search(
        r'set\(\s*TORCH_TENSORRT_DELEGATE_RUNPATH\s+((?:"[^"]+"\s*)+)\)', cmake
    )
    assert (
        declared
    ), "the RUNPATH list is no longer a single declaration this test can read"
    entries = set(re.findall(r'"([^"]+)"', declared.group(1)))
    # libexecutorch.so belongs to the executorch distribution, not this one, so the delegate has
    # to reach out of its own package to find it. Two levels: this artifact installs under lib/ in
    # the package directory, so site-packages is two levels above $ORIGIN.
    # No torch/lib or CUDA 12 path: this delegate links only the CUDA 13 runtime.
    assert entries == {
        "$ORIGIN",
        "$ORIGIN/../../executorch/lib",
        "$ORIGIN/../../tensorrt_libs",
        "$ORIGIN/../../nvidia/cu13/lib",
    }
    # The single-level form is the bug this guards against: it was right when the artifact
    # installed flat in the package directory, and it is wrong now that it installs under lib/.
    # A stale one-level entry resolves to site-packages/torch_tensorrt_executorch_runtime
    # instead of site-packages, so the delegate cannot find libexecutorch.so and a C++ consumer
    # fails to link it with undefined references to cudart and nvinfer.
    assert "$ORIGIN/../executorch/lib" not in cmake

    # The linker's copy has to say the same thing. It does not reach the artifact, since patchelf
    # removes it, but a build without patchelf and every in-tree consumer read it, and two lists
    # that are supposed to be the same path are a bug once they disagree.
    # Both consumers have to read the declaration rather than restate it, or the deduplication
    # is cosmetic and the copies can drift apart again.
    assert (
        'INSTALL_RPATH "${TORCH_TENSORRT_DELEGATE_RUNPATH}"' in cmake
    ), "INSTALL_RPATH no longer reads the shared RUNPATH declaration"
    assert (
        '"${TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS}"' in cmake
    ), "patchelf --set-rpath no longer reads the shared RUNPATH declaration"
    assert re.search(
        r'string\(JOIN ":" TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS\s+\$\{TORCH_TENSORRT_DELEGATE_RUNPATH\}\)',
        cmake,
    ), "the colon-joined form is not derived from the same list"

    # DT_RUNPATH, not the older DT_RPATH: --force-rpath would flip the tag, and the pinned
    # ExecuTorch passes --enable-new-dtags precisely to avoid it. Comments are stripped first,
    # because the CMakeLists explains this in prose and the prose names the flag.
    code = "\n".join(
        line for line in cmake.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--force-rpath" not in code


@pytest.mark.unit
def test_runtime_extension_consumes_the_prebuilt_executorch_runtime():
    """The wheel must link ExecuTorch's shipped runtime, not rebuild one of its own.

    Rebuilding it would give the delegate a second copy of the backend registry and of the
    caller-stream thread-local, so registration would land somewhere the user's ExecuTorch
    never reads. Both spellings are asserted because the build is only correct if it takes the
    runtime from the package and never adds ExecuTorch's own source tree.
    """
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")

    assert "find_package(executorch REQUIRED)" in cmake

    # Scoped to the link call: both names also appear in the required-target guard above it, so
    # searching the whole file would pass even if the delegate linked neither. Matched by
    # balancing parens rather than with a non-greedy regex, which would stop at the first `)`
    # and silently truncate the block if a generator expression were added to the call.
    opening = re.search(r"target_link_libraries\(executorch_backend_tensorrt\b", cmake)
    assert opening, "the delegate no longer links anything"
    depth, end = 1, None
    for index in range(opening.end(), len(cmake)):
        if cmake[index] == "(":
            depth += 1
        elif cmake[index] == ")":
            depth -= 1
            if depth == 0:
                end = index
                break
    assert end is not None, "unbalanced target_link_libraries call"
    linked = cmake[opening.end() : end]
    for required in ("executorch::runtime", "executorch::extension_cuda"):
        assert required in linked, f"the delegate does not link {required}"

    code = [line for line in cmake.splitlines() if not line.lstrip().startswith("#")]
    for forbidden in ("add_subdirectory", "EXECUTORCH_BUILD_"):
        offenders = [line for line in code if forbidden in line]
        assert not offenders, (
            f"{forbidden} builds ExecuTorch from source, which defeats the point of "
            f"linking its prebuilt runtime: {offenders}"
        )


@pytest.mark.unit
def test_the_delegate_checks_the_runtime_and_platform_policy():
    """The runtime supplies registration; the platform supplies system symbol versions."""
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")
    guard = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime/native/check_imports_executorch_runtime.sh"
    ).read_text(encoding="utf-8")

    # The runtime has to be handed to the guard, or it has nothing to compare against.
    assert "$<TARGET_FILE:executorch::runtime>" in cmake
    for family in ("GLIBCXX", "CXXABI"):
        assert family in guard, f"the guard does not look at {family} versions"
    assert "policy_versions" in guard
    assert "manylinux_2_28_x86_64" in guard
    assert "manylinux_2_35_aarch64" in guard


@pytest.mark.unit
def test_the_delegate_ships_no_absolute_runpath():
    """ExecuTorch's imported targets add the build machine's own path, and it must not ship.

    The entry arrives as a raw ``INTERFACE_LINK_OPTIONS`` ``-rpath``, so
    ``BUILD_WITH_INSTALL_RPATH`` does not suppress it and ``cmake --install`` does not rewrite
    it. It also sorts ahead of the relative entries, so on any host whose site-packages path
    matches the builder's the loader never consults ``$ORIGIN/../../executorch/lib`` -- which is
    what let an earlier wrong RUNPATH depth go unnoticed. Stripping it is what makes the
    relative entries load-bearing, and therefore testable.
    """
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")
    guard = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime/native/check_imports_executorch_runtime.sh"
    ).read_text(encoding="utf-8")

    # Comments name --set-rpath in prose (the CMakeLists explains why it avoids --force-rpath), so
    # deleting the whole patchelf command would leave a raw-text "--set-rpath" in cmake satisfied by
    # that comment. Match the live command instead: --remove-rpath then --set-rpath reading the
    # shared colon-joined declaration, all in code with comments stripped.
    code = "\n".join(
        line for line in cmake.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--remove-rpath" in code
    assert re.search(
        r'--set-rpath\s*\n?\s*"\$\{TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS\}"', code
    ), "patchelf --set-rpath no longer reads the shared RUNPATH declaration"
    declared = re.search(
        r'set\(\s*TORCH_TENSORRT_DELEGATE_RUNPATH\s+((?:"[^"]+"\s*)+)\)', cmake
    )
    assert (
        declared
    ), "the RUNPATH list is no longer a single declaration this test can read"
    for entry in re.findall(r'"([^"]+)"', declared.group(1)):
        assert entry.startswith("$ORIGIN"), f"{entry} is not relative to the artifact"
    # And the guard has to assert the strip happened, or a regression ships silently.
    assert "not relative to the artifact" in guard


@pytest.mark.unit
def test_the_in_tree_target_survives_as_needed():
    """A registration-only library is dropped by --as-needed unless the link says otherwise.

    The delegate registers from a static initializer, so a consumer references no symbol from it.
    Measured on a real link: with a plain target the DT_NEEDED entry disappears under
    ``-Wl,--as-needed`` and the initializer never runs, silently. ExecuTorch wraps its own
    registration-only component libraries in scoped retention for exactly this reason, so the alias
    this file advertises has to carry it too or the advertised parity is false.

    Source-text only, deliberately: a matching text pattern still passes when the retention is
    dead code (``if(FALSE)``, ``if(WIN32)``, a reordered option list). The behaviour itself is
    covered by test_a_consumer_of_the_alias_keeps_the_delegate_linked, which links a consumer.
    """
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in cmake.splitlines() if not line.lstrip().startswith("#")
    )
    # The whole option in one pattern, in order: a list whose --pop-state precedes the library,
    # or whose library is not the generator expression, retains nothing.
    assert re.search(
        r'"LINKER:--push-state,--no-as-needed,'
        r'\$<TARGET_FILE:executorch_backend_tensorrt>,--pop-state"',
        code,
    ), "the retention option is missing, reordered, or no longer names the delegate"
    assert re.search(
        r"target_link_options\(\s*executorch_backend_tensorrt\s+INTERFACE", code
    )
    # Guarded on Linux, and on nothing narrower: if(FALSE) and if(WIN32) both disable it while
    # leaving the option text above intact.
    guard_line = re.search(
        r"if\((.*?)\)\s*\n\s*target_link_options\(\s*executorch_backend_tensorrt\s+INTERFACE",
        code,
    )
    assert (
        guard_line
    ), "the retention is not inside a platform condition this test can read"
    assert (
        guard_line.group(1) == 'CMAKE_SYSTEM_NAME STREQUAL "Linux"'
    ), f"retention is conditioned on {guard_line.group(1)!r}, so it does not apply on Linux builds"


@pytest.mark.unit
def test_a_consumer_of_the_alias_keeps_the_delegate_linked(tmp_path):
    """Link a real consumer and check the DT_NEEDED survives.

    The text assertions above pin the option's shape, but a shape is not a behaviour: the option
    can be present and still retain nothing. This runs the production CMake file itself against a
    stand-in target of the same name, links a consumer that references no symbol from it under
    ``-Wl,--as-needed``, and requires both that the dependency is retained and that the static
    initializer runs. Including the real file rather than copying a regex match out of it is what
    makes an outer ``if(FALSE)`` around the retention block visible: a copy is still a copy of a
    line that production may no longer execute. Skipped where the toolchain is absent.
    """
    cmake_bin = shutil.which("cmake")
    if cmake_bin is None or shutil.which("readelf") is None or sys.platform != "linux":
        pytest.skip("needs cmake, readelf, and a Linux linker")

    production = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    )
    # Everything from the retention comment to the install() call: the block under test, lifted
    # whole so any condition wrapping it comes along. Anchored on the comment rather than the
    # if(), so an outer guard cannot be left behind.
    block = re.search(
        r"\n(# Registration happens in a static initializer.*?)\ninstall\(TARGETS",
        production.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert (
        block
    ), "the retention block is no longer identifiable in the production CMake file"
    retention = block.group(1).replace("executorch_backend_tensorrt", "delegate")

    # Lifting the block proves the flags work; it cannot see a condition wrapped around them
    # upstream. So also require the production block to be unconditional: flipping
    # CMAKE_SYSTEM_NAME around it left this test green while the flags reached no build.
    prologue = production.read_text(encoding="utf-8")[: block.start(1)]
    open_conditions: list[str] = []
    for line in prologue.splitlines():
        stripped = line.strip()
        if re.match(_CMAKE_BLOCK_OPEN, stripped, re.IGNORECASE):
            open_conditions.append(stripped)
        elif re.match(_CMAKE_BLOCK_CLOSE, stripped, re.IGNORECASE) and open_conditions:
            open_conditions.pop()
    assert not open_conditions, (
        "the retention block sits inside a conditional, so the flags it sets may not reach the "
        f"build this test proves them against: {open_conditions}"
    )

    (tmp_path / "reg.cpp").write_text(
        '#include <cstdio>\nnamespace { struct R { R() { printf("registered\\n"); } } r; }\n'
    )
    (tmp_path / "main.cpp").write_text("int main() { return 0; }\n")
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(retention CXX)\n"
        "add_library(delegate SHARED reg.cpp)\n"
        f"{retention}\n"
        "add_library(ns::delegate ALIAS delegate)\n"
        "add_executable(app main.cpp)\n"
        "target_link_options(app PRIVATE -Wl,--as-needed)\n"
        "target_link_libraries(app PRIVATE ns::delegate)\n"
        'set_target_properties(app PROPERTIES BUILD_RPATH "$ORIGIN")\n'
    )
    build = tmp_path / "build"
    # Fail rather than skip: the fixture is generated from the production block, so a
    # configure or build error is usually that block being malformed, which is the thing under
    # test. Skipping on it would turn the interesting failure into a silent pass.
    for stage in (
        [cmake_bin, "-S", str(tmp_path), "-B", str(build)],
        [cmake_bin, "--build", str(build)],
    ):
        done = subprocess.run(stage, capture_output=True, text=True)
        assert done.returncode == 0, (
            f"the fixture project failed at {' '.join(stage[1:3])}:\n"
            f"{done.stdout}\n{done.stderr}"
        )

    needed = subprocess.run(
        ["readelf", "-dW", str(build / "app")], capture_output=True, text=True
    ).stdout
    assert (
        "libdelegate.so" in needed
    ), "the linker dropped the registration-only dependency despite the retention option"
    ran = subprocess.run([str(build / "app")], capture_output=True, text=True)
    assert "registered" in ran.stdout, "the static initializer never ran"


def _assert_the_checker_is_reachable(prologue: str) -> None:
    """Fail if anything in ``prologue`` can stop the wheel checker from running.

    Checked with ``bash -n`` and anchored scans, never by executing. An earlier version sliced the
    raw YAML and ran it with ``bash -c``, which downloaded bazelisk, put it on PATH and pip
    installed ExecuTorch, once per parameter case.
    """
    parsed = subprocess.run(
        ["bash", "-n", "-c", prologue], capture_output=True, text=True
    )
    # An unterminated compound command leaves the prologue an incomplete script, which is what a
    # condition wrapped around the checker produces.
    assert "unexpected end of file" not in parsed.stderr, (
        "the wheel checker runs under an unterminated shell condition, so the rules this test "
        f"proves may never execute in CI: {parsed.stderr.strip()[:200]}"
    )
    # Syntax is not reachability: these parse cleanly and still skip the checker.
    for pattern, why in (
        (r"^[ \t]*if\b[^\n]*\bfi[ \t]*$", "an inline conditional"),
        (r"^[ \t]*(?:false|true)[ \t]*(?:&&|\|\|)", "a short-circuit that skips it"),
    ):
        offender = re.search(pattern, prologue, re.MULTILINE)
        assert not offender, (
            f"the wheel checker sits after {why}, so it may never run: "
            f"{offender.group(0).strip()[:80]!r}"
        )
    # An unconditional exit skips the checker whatever its indentation, so a column-0 scan misses
    # an indented `exit 0`. But the real prologue legitimately exits from inside a case arm for an
    # unsupported platform, so a scan that flags any indented exit is a false positive. Track block
    # depth instead: exit, exec or return is unconditional only at depth 0, outside every
    # if/case/for/while/until block.
    #
    # Split each line into commands on the shell separators too, or `: && exit 0`, `foo || exit 1`
    # and `{ exit 0; }` slip past a scan that only reads the first word: the exit is unconditional
    # but does not start the line. Heredoc bodies are skipped rather than scanned, or a body line
    # beginning with `if` desynchronises the depth counter and hides a later top-level exit. `exec`
    # is only a bypass when it replaces the shell with another program: a bare `exec 3>&1` or
    # `exec >log` is a redirection that returns, so it does not count.
    depth = 0
    block_opener = re.compile(r"^\s*(?:if|case|for|while|until|select)\b")
    block_closer = re.compile(r"^\s*(?:fi|esac|done)\b")
    heredoc_delimiter = None
    for raw_line in prologue.splitlines():
        stripped = raw_line.strip()
        if heredoc_delimiter is not None:
            if stripped == heredoc_delimiter:
                heredoc_delimiter = None
            continue
        if not stripped or stripped.startswith("#"):
            continue
        opening_heredoc = re.search(
            r"<<-?\s*[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?", raw_line
        )
        if opening_heredoc:
            heredoc_delimiter = opening_heredoc.group(1)
        if block_closer.match(raw_line):
            depth = max(0, depth - 1)
            continue
        # An exit inside an inline block on this same line is conditional, not a bypass:
        # `if ...; then exit 1; fi` and `case x in ...) exit 0 ;; esac` guard the exit behind
        # `then` or `do` or a case pattern. Only the part of the line before any such keyword runs
        # unconditionally, so scan that prefix: it still sees `: && exit 0`, `foo || exit 1` and
        # `{ exit 0; }`, but not an exit the same line makes conditional.
        unconditional_prefix = re.split(r"\b(?:then|do|in)\b", raw_line, maxsplit=1)[0]
        if depth == 0:
            for command in re.split(r"&&|\|\||;|\{|\}", unconditional_prefix):
                command = command.strip()
                if re.match(r"(?:exit|return)\b", command) or re.match(
                    r"exec\s+[^0-9<>&]", command
                ):
                    raise AssertionError(
                        "the wheel checker sits after an unconditional exit, so it may never "
                        f"run: {stripped[:80]!r}"
                    )
        if block_opener.match(raw_line) and not re.search(
            r"\b(?:fi|esac|done)\b", stripped
        ):
            depth += 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,expect_pass",
    [
        ("good", True),
        ("no_register_backend", False),
        ("defines_register_backend", False),
        # The Python package cannot import without this export, so a build that drops it
        # must not reach an index.
        ("no_ownership_query", False),
        ("local_ownership_query", False),
        ("no_runpath", False),
        ("wrong_depth_runpath", False),
        ("dt_rpath", False),
        ("runpath_missing_executorch", False),
        ("absolute_runpath", False),
        ("floor_above_runtime", False),
        ("no_cxxabi", False),
        ("glibc_above_runtime", False),
        ("named_node_missing_from_runtime", True),
        ("lower_compatible_nodes", True),
        # GLIBCXX_3.4.22 is below the manylinux_2_28 ceiling of 3.4.24, so it is legitimately
        # accepted now: the guard compares against the platform, not against the sibling wheel.
        ("one_std_thread_above_the_runtime", True),
        ("above_the_runtime", False),
        # GCC_4.8.0 is below the platform ceiling, so no longer a rejection.
        ("gcc_above_the_runtime", True),
        ("cxxabi_above_the_runtime", False),
        # A family the runtime declares nothing from is fine: the host provides libstdc++, not the
        # sibling wheel. GLIBCXX_3.4.21 is far below the platform ceiling.
        ("family_absent_from_runtime", True),
        ("no_needed_executorch", False),
        ("no_needed_extension_cuda", False),
        ("no_needed_libstdcxx", False),
        ("cuda_12_runtime", False),
        ("cuda_13_runtime", True),
        # A build with TORCH_TENSORRT_EXECUTORCH_LEAN_RUNTIME links libnvinfer_lean instead, and only
        # such a build may.
        ("lean_runtime", True),
        ("lean_build_links_libnvinfer", False),
        ("lean_library_in_default_build", False),
        # Lean is read from the library's own RUNPATH, so this passes on 3 arguments.
        ("lean_runtime_without_build_runpath", True),
        ("runtime_only_imports_register_backend", False),
        ("runtime_exports_a_near_miss", False),
        ("elfutils_bare_rpath", False),
        ("elfutils_undef_dialect", True),
        ("readelf_v_broken", False),
        ("readelf_broken", False),
        # The --dyn-syms check: an unversioned std C++ UND is rejected, a versioned one accepted,
        # and a readelf that cannot list dynamic symbols fails closed.
        ("unversioned_cxx_undef", False),
        ("versioned_cxx_undef", True),
        ("readelf_dynsyms_broken", False),
        # Policy membership must not depend on the runtime's numeric or textual node order.
        ("runtime_numbered_nodes_out_of_text_order", True),
        # Exercises the 4-argument exact-whole-RUNPATH branch production always selects.
        ("runpath_missing_a_sibling", False),
        # Keeps the 3-argument fallback branch covered.
        ("runpath_fallback_reaches_executorch", True),
        # The pybindings extension seeds the symbol-version ceiling; a missing one must hard-fail
        # rather than silently narrow the guard.
        ("no_pybindings_extension", False),
    ],
)
def test_the_guard_actually_rejects_a_bad_artifact(tmp_path, case, expect_pass):
    """Run the guard, rather than reading it.

    Every other assertion in this file checks that the guard's *source* contains certain words.
    None of them notice if the guard is never invoked, or returns 0 unconditionally: replacing
    ``COMMAND sh`` with ``COMMAND true``, or inserting ``exit 0`` after ``set -u``, leaves them
    all green. The guard takes readelf as its first argument precisely so it can be driven, so
    drive it with a stub and require the right exit status for each artifact shape.
    """
    guard = (
        _REPO_ROOT
        / "py/torch-tensorrt-executorch-runtime/native/check_imports_executorch_runtime.sh"
    )

    # Default to the whole RUNPATH the build declares, so the exact-match branch passes and the
    # version and symbol checks are what decide each case. The RUNPATH-shape cases below override
    # it and run on the 3-argument fallback.
    runpaths = {
        "no_runpath": None,
        # A run path entry at the wrong depth, so it names an executorch/lib that is not the one
        # beside this wheel.
        "wrong_depth_runpath": "$ORIGIN:$ORIGIN/xy/executorch/lib",
        "runpath_missing_executorch": "$ORIGIN:$ORIGIN/../torch/lib",
        "absolute_runpath": "$ORIGIN:$ORIGIN/../../executorch/lib:/build/site-packages/lib",
        # A RUNPATH the loader could resolve on the build host but that omits two of the four
        # sibling directories. Only the exact-whole-set branch, which production always selects,
        # rejects it; the fallback that spot-checks executorch/lib alone lets it through.
        "runpath_missing_a_sibling": "$ORIGIN:$ORIGIN/../../executorch/lib",
        # The 3-argument fallback: a bare relative RUNPATH that reaches executorch/lib is accepted
        # when no build string is given, which keeps that branch covered.
        "runpath_fallback_reaches_executorch": "$ORIGIN:$ORIGIN/../../executorch/lib",
        "dt_rpath": _GUARD_GOOD_RUNPATH,
        "elfutils_bare_rpath": _GUARD_GOOD_RUNPATH,
    }
    default_runpath = (
        _GUARD_LEAN_RUNPATH if case in _GUARD_LEAN_CASES else _GUARD_GOOD_RUNPATH
    )
    tag = "RPATH" if case == "dt_rpath" else "RUNPATH"
    # No DT_NEEDED on the runtime means the delegate resolves register_backend from nowhere. This
    # case drops only this line and keeps the extension_cuda line below, so the libexecutorch.so
    # branch is the one that rejects it and the case pins that branch.
    dyn = (
        ""
        if case == "no_needed_executorch"
        else " 0x0000000000000001 (NEEDED) Shared library: [libexecutorch.so]\n"
    )
    # extension_cuda is linked PRIVATE and shared, so a well-formed delegate carries this DT_NEEDED.
    # The no_needed_extension_cuda case drops it to exercise the static-link rejection. The
    # no_needed_executorch case keeps it, so only the libexecutorch.so line is missing and the
    # branch that case is named for is the one that fires, not this one two checks below.
    if case != "no_needed_extension_cuda":
        dyn += (
            " 0x0000000000000001 (NEEDED) Shared library: "
            "[libexecutorch_extension_cuda.so]\n"
        )
    # The delegate calls out-of-line libstdc++ functions, so a well-formed one records a
    # DT_NEEDED on the C++ runtime. The no_needed_libstdcxx case drops it to exercise the
    # under-linked rejection the guard adds for the symbol lld silently discards.
    if case != "no_needed_libstdcxx":
        dyn += " 0x0000000000000001 (NEEDED) Shared library: [libstdc++.so.6]\n"
    # The toolkit can differ from torch.version.cuda, so check the linked major too.
    if case == "cuda_12_runtime":
        dyn += " 0x0000000000000001 (NEEDED) Shared library: [libcudart.so.12]\n"
    if case == "cuda_13_runtime":
        dyn += " 0x0000000000000001 (NEEDED) Shared library: [libcudart.so.13]\n"
    if case in (
        "lean_runtime",
        "lean_build_links_libnvinfer",
        "lean_library_in_default_build",
        "lean_runtime_without_build_runpath",
    ):
        dyn += " 0x0000000000000001 (NEEDED) Shared library: [libnvinfer_lean.so.11]\n"
    if case == "lean_build_links_libnvinfer":
        dyn += " 0x0000000000000001 (NEEDED) Shared library: [libnvinfer.so.11]\n"
    rp = runpaths.get(case, default_runpath)
    if rp:
        if case == "elfutils_bare_rpath":
            # eu-readelf prints the tag bare, where binutils parenthesises it. The guard claims to
            # reject DT_RPATH in either dialect, so exercise the one binutils never emits.
            dyn += f"  RPATH                Library rpath: [{rp}]\n"
        else:
            dyn += f" 0x000000000000001d ({tag})   Library runpath: [{rp}]\n"
    # The mangled name, because that is what the guard greps .dynsym for.
    mangled = "_ZN10executorch7runtime16register_backendERKNS0_7BackendE"
    # eu-readelf spells an undefined symbol UNDEF where binutils spells it UND. Both must be
    # accepted, so one case uses the elfutils spelling.
    undefined = "UNDEF" if case == "elfutils_undef_dialect" else "UND"
    syms = "" if case == "no_register_backend" else f"  1: {undefined} {mangled}\n"
    if case == "defines_register_backend":
        syms = f"  1: 000123 FUNC GLOBAL DEFAULT 12 {mangled}\n"
    # ctypes resolves this through the dynamic symbol table, so a definition the linker kept local
    # is as useless to the Python package as no definition at all.
    if case != "no_ownership_query":
        binding = "LOCAL" if case == "local_ownership_query" else "GLOBAL"
        syms += (
            f"  2: 000456    31 FUNC {binding} DEFAULT 12 "
            "torch_tensorrt_owns_executorch_registration\n"
        )
    # What the runtime's own symbol table says. A defined export carries a section index; the
    # runtime_only_imports case carries UND instead, which is a runtime that imports the symbol
    # rather than providing it, and must be rejected.
    runtime_syms = f"  1: 000123    82 FUNC GLOBAL DEFAULT 8 {mangled}\n"
    if case == "runtime_only_imports_register_backend":
        runtime_syms = f"  1: 000000     0 FUNC GLOBAL DEFAULT UND {mangled}\n"
    if case == "runtime_exports_a_near_miss":
        runtime_syms = (
            "  1: 000456    82 FUNC GLOBAL DEFAULT 8 "
            "_ZN10executorch7runtime16register_backendERKNS0_9BackendV2E\n"
        )
    # Start with one allowed CXXABI requirement and vary only the family under test.
    target_v = "CXXABI_1.3.9"
    if case == "floor_above_runtime":
        target_v = "GLIBCXX_3.4.30 CXXABI_1.3.9"
    if case == "no_cxxabi":
        target_v = ""
    # GLIBC has its own platform policy, independent of the C++ families.
    if case == "glibc_above_runtime":
        target_v = "CXXABI_1.3.9 GLIBC_2.38"
    # CXXABI_TM_1 carries no dotted version, so a pattern demanding digits drops it silently.
    if case == "named_node_missing_from_runtime":
        target_v = "CXXABI_1.3.9 CXXABI_TM_1"
    # Accepted: the platform permits this node even when the runtime does not require it.
    if case == "one_std_thread_above_the_runtime":
        target_v = "CXXABI_1.3.9 GLIBCXX_3.4.22"
    # Must be REJECTED. Further above still: GLIBCXX_3.4.26 is GCC 9's std::filesystem.
    if case == "above_the_runtime":
        target_v = "CXXABI_1.3.9 GLIBCXX_3.4.26"
    # GCC_4.8.0 belongs to the x86_64 policy; above-policy rejection has separate coverage.
    if case == "gcc_above_the_runtime":
        target_v = "CXXABI_1.3.9 GCC_4.8.0"
    # Must be REJECTED. CXXABI had the same gap GCC did: dropping it from the loop left every case
    # green, because every other case declares a CXXABI the runtime satisfies.
    if case == "cxxabi_above_the_runtime":
        target_v = "CXXABI_1.3.15"
    # Accepted: the platform policy does not depend on which families the runtime uses.
    if case == "family_absent_from_runtime":
        target_v = "CXXABI_1.3.9 GLIBCXX_3.4.21"
    if case == "lower_compatible_nodes":
        target_v = "CXXABI_1.3 CXXABI_1.3.9 GLIBC_2.4 GLIBC_2.17 GLIBCXX_3.4.11 GCC_3.0"
    # Accepted regardless of the order of the runtime's requirements.
    if case == "runtime_numbered_nodes_out_of_text_order":
        target_v = "CXXABI_1.3.9 GLIBCXX_3.4.21"
    # The runtime declares a spread, not just its maximum, the way a real library does.
    runtime_v = "GLIBCXX_3.4 GLIBCXX_3.4.21 CXXABI_1.3 CXXABI_1.3.9 GLIBC_2.2.5 GLIBC_2.34 GCC_3.0"
    if case == "family_absent_from_runtime":
        runtime_v = "CXXABI_1.3 CXXABI_1.3.9 GLIBC_2.2.5 GLIBC_2.34 GCC_3.0"
    # Two numbered GLIBCXX nodes whose text order inverts their numeric order: text sort ranks
    # 3.4.9 above 3.4.21, numeric sort ranks 3.4.21 above 3.4.9.
    if case == "runtime_numbered_nodes_out_of_text_order":
        runtime_v = (
            "GLIBCXX_3.4.9 GLIBCXX_3.4.21 CXXABI_1.3 CXXABI_1.3.9 GLIBC_2.34 GCC_3.0"
        )
    # What readelf --dyn-syms lists for the target. The guard rejects an UNVERSIONED undefined std
    # C++ symbol (a newer-toolchain helper the nonshared archive failed to supply) and accepts one
    # that carries an @GLIBCXX version. Default to a well-formed versioned symbol so the ordinary
    # cases pass this check; the two named cases below drive the reject and accept branches.
    dyn_syms = (
        "    1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND "
        "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_appendEPKcm@GLIBCXX_3.4.21\n"
    )
    if case == "unversioned_cxx_undef":
        dyn_syms = (
            "    1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND "
            "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE15_M_replace_coldEPcmPKcmm\n"
        )
    if case == "versioned_cxx_undef":
        dyn_syms = (
            "    1: 0000000000000000 0 FUNC GLOBAL DEFAULT UND "
            "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_appendEPKcm@GLIBCXX_3.4.21\n"
        )
    stub = tmp_path / "readelf"
    stub.write_text(
        "#!/bin/sh\n" + ("exit 3\n" if case == "readelf_broken" else "")
        # -V broken for the target only, not the runtime: the case is named for the target-side
        # read, so breaking both lets the runtime-side read decide it and the named branch never
        # runs. The target is the second argument to -V; the runtime ends in libexecutorch.so.
        + (
            '[ "$1" = "-V" ] && case "$2" in *libexecutorch.so) ;; *) exit 3 ;; esac\n'
            if case == "readelf_v_broken"
            else ""
        )
        + (
            '[ "$1" = "--dyn-syms" ] && exit 3\n'
            if case == "readelf_dynsyms_broken"
            else ""
        )
        + 'case "$1" in\n'
        f"  -d) printf %s '{dyn}' ;;\n"
        f"  --dyn-syms) printf %s '{dyn_syms}' ;;\n"
        '  -Ws) case "$2" in\n'
        f"        *libexecutorch.so) printf %s '{runtime_syms}' ;;\n"
        f"        *) printf %s '{syms}' ;;\n"
        "      esac ;;\n"
        '  -V) case "$2" in\n'
        f"        *libexecutorch.so) echo '{runtime_v}' ;;\n"
        f"        *) echo '{target_v}' ;;\n"
        "      esac ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    # The runtime lives in a per-case lib/ subdirectory so the guard's ../extension/pybindings path
    # resolves inside this case's tmp_path rather than the parent tmp_path shared across the whole
    # parametrization. Sharing it let one case's pybindings stub leak into no_pybindings_extension.
    libdir = tmp_path / "lib"
    libdir.mkdir()
    target = libdir / "libexecutorch_backend_tensorrt.so"
    target.write_bytes(b"\x7fELF")
    runtime = libdir / "libexecutorch.so"
    runtime.write_bytes(b"\x7fELF")

    # The guard seeds its symbol-version ceiling from the pybindings extension, which sits at
    # runtime_dir/../extension/pybindings/_C.*.so, so a well-formed layout has it. The
    # no_pybindings_extension case leaves it out to exercise the hard-fail that keeps a missing
    # extension from silently narrowing the ceiling.
    if case != "no_pybindings_extension":
        pybindings_dir = tmp_path / "extension" / "pybindings"
        pybindings_dir.mkdir(parents=True, exist_ok=True)
        (pybindings_dir / "_C.cpython-311-x86_64-linux-gnu.so").write_bytes(b"\x7fELF")

    # Production always passes the fourth argument (TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS, the
    # RUNPATH the build declares), which selects the exact-whole-RUNPATH branch. Drive that branch
    # here with the RUNPATH the build declares, except for the cases kept on the 3-argument
    # fallback so it stays covered too.
    argv = ["sh", str(guard), str(stub), str(target), str(runtime)]
    if case not in _THREE_ARG_CASES:
        argv.append(default_runpath)
        # The manylinux tag the row ships under. Without it the guard skips the symbol version
        # ceiling entirely, so every ceiling case would pass for the wrong reason.
        argv.append("manylinux_2_28_x86_64")

    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
    )
    # Named branches whose parametrize case must reach that branch and no other. Asserting the
    # exit status alone let a case pass by any route that also exits non-zero: the three readelf
    # and no-RUNPATH cases each survived their own branch being deleted because a later check still
    # failed. Requiring the branch's own message pins each case to the branch it is named for.
    # One entry per rejection case, because a non-zero status on its own proves nothing: point the
    # test at a tree with no guard script and the shell fails to open the file, which also exits
    # non-zero. Sixteen of these cases passed that way before they were given a message to match.
    expected_messages = {
        "no_runpath": "carries no RUNPATH",
        "no_needed_executorch": "has no DT_NEEDED on libexecutorch.so",
        "no_needed_extension_cuda": "has no DT_NEEDED on libexecutorch_extension_cuda.so",
        "no_needed_libstdcxx": "has no DT_NEEDED on libstdc++",
        "cuda_12_runtime": "this delegate requires CUDA 13",
        "lean_build_links_libnvinfer": "is a lean build but links",
        "lean_library_in_default_build": "which only a lean build may link",
        "readelf_broken": "could not inspect",
        "readelf_v_broken": "could not read symbol versions of",
        "unversioned_cxx_undef": "unversioned undefined C++ runtime symbols",
        "readelf_dynsyms_broken": "could not read the dynamic symbols of",
        "no_pybindings_extension": "could not find the pybindings extension",
        "no_register_backend": "does not reference register_backend at all",
        "defines_register_backend": "defines register_backend instead of importing it",
        "no_ownership_query": "does not export torch_tensorrt_owns_executorch_registration",
        "local_ownership_query": "does not export torch_tensorrt_owns_executorch_registration",
        "runtime_only_imports_register_backend": "does not export",
        "runtime_exports_a_near_miss": "does not export",
        "dt_rpath": "carries DT_RPATH rather than DT_RUNPATH",
        "absolute_runpath": "RUNPATH entries that are not relative to the artifact",
        "elfutils_bare_rpath": "carries DT_RPATH rather than DT_RUNPATH",
        "wrong_depth_runpath": "has a RUNPATH but not $ORIGIN/../../executorch/lib",
        "runpath_missing_executorch": "has a RUNPATH but not $ORIGIN/../../executorch/lib",
        "runpath_missing_a_sibling": "carries a RUNPATH the build did not ask for",
        "no_cxxabi": "declares no CXXABI requirement",
        "floor_above_runtime": "which manylinux",
        "glibc_above_runtime": "which manylinux",
        "above_the_runtime": "requires GLIBCXX_3.4.26, which manylinux",
        "cxxabi_above_the_runtime": "requires CXXABI_1.3.15, which manylinux",
    }
    if expect_pass:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0, f"{case} was accepted:\n{result.stdout}"
        # The guard prefixes every refusal, so this is what tells a real rejection apart from the
        # shell failing to start the script at all.
        assert "FATAL:" in result.stderr, (
            f"{case} exited non-zero without the guard refusing it, so the guard may not have run:\n"
            f"{result.stderr}"
        )
        expected = expected_messages[case]
        assert expected in result.stderr, (
            f"{case} failed, but not through its own branch: expected {expected!r} in\n"
            f"{result.stderr}"
        )


@pytest.mark.unit
def test_the_guard_is_wired_into_the_build():
    """The guard has to be invoked, not merely present.

    Replacing ``COMMAND sh`` with ``COMMAND true`` in the POST_BUILD rule disables the check
    completely and leaves every source-text assertion in this file green, so pin the wiring:
    a POST_BUILD command on the delegate that runs this script with the two artifacts.
    """
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in cmake.splitlines() if not line.lstrip().startswith("#")
    )
    invocation = re.search(
        r"add_custom_command\(\s*TARGET\s+executorch_backend_tensorrt\s+POST_BUILD\s+"
        r"COMMAND\s+sh\s+\"\$\{CMAKE_CURRENT_LIST_DIR\}/check_imports_executorch_runtime\.sh\"",
        code,
    )
    assert invocation, "the guard is not invoked by a POST_BUILD command running sh"
    # The enclosing condition too. Mitigated by the FATAL_ERROR above it on Linux, but the
    # invocation being present says nothing about whether it is reached, and if(FALSE) here left
    # every other assertion in this test green.
    # Track block depth to the invocation rather than matching the nearest condition, so that
    # every enclosing condition is checked and not just the innermost.
    enclosing: list[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        opened = re.match(_CMAKE_BLOCK_OPEN, stripped, re.IGNORECASE)
        if opened:
            # Strip whatever the command name actually was, since a fixed-width slice assumes
            # one spelling and garbles "if (X)" and every command longer than "if".
            enclosing.append(stripped[opened.end() :].strip().rstrip(")"))
        elif re.match(r"else\s*\(|elseif\s*\(", stripped, re.IGNORECASE):
            # Case-insensitive like the opens and closes. An uppercase ELSE() was a false accept:
            # it left the recorded condition untouched while control moved into the else branch.
            if enclosing:
                enclosing[-1] = stripped
        elif re.match(_CMAKE_BLOCK_CLOSE, stripped, re.IGNORECASE):
            if enclosing:
                enclosing.pop()
        elif "check_imports_executorch_runtime.sh" in stripped:
            break
    else:
        raise AssertionError(
            "the guard invocation was not found while scanning conditions"
        )
    # And that nothing reassigns the variable before the block reads it: the condition being
    # spelled correctly says nothing if TORCH_TENSORRT_READELF is cleared one line above. The
    # variable is only ever meant to come from find_program, so reject any set() of it before the
    # guard regardless of the value. Enumerating CMake's falsy literals missed the quoted forms
    # set(TORCH_TENSORRT_READELF "OFF") and set(TORCH_TENSORRT_READELF "" CACHE INTERNAL ""), each
    # of which is falsy to if() and disables the whole block.
    guard_at = code.index("check_imports_executorch_runtime.sh")
    disabled = re.search(
        r"set\(\s*TORCH_TENSORRT_READELF\b",
        code[:guard_at],
        re.IGNORECASE,
    )
    assert (
        not disabled
    ), "TORCH_TENSORRT_READELF is reassigned before the guard block, so the guard may never run"
    assert enclosing == [
        'TORCH_TENSORRT_READELF AND CMAKE_SYSTEM_NAME STREQUAL "Linux"'
    ], (
        "the guard's POST_BUILD command must be reached whenever readelf exists, but it sits "
        f"under {enclosing}"
    )
    # Both artifacts, or the symbol-floor comparison silently degrades to the two-argument form.
    assert "$<TARGET_FILE:executorch_backend_tensorrt>" in code
    assert "$<TARGET_FILE:executorch::runtime>" in code
    # And the build's own RUNPATH string, or the guard falls back to spot-checking one entry and a
    # delegate missing tensorrt_libs or the CUDA entry ships. Scoped to the invocation's argument
    # list, since the variable is also set earlier in the file where patchelf consumes it.
    arguments = code[invocation.end() : code.index("VERBATIM", invocation.end())]
    assert "${TORCH_TENSORRT_DELEGATE_RUNPATH_COLONS}" in arguments, (
        "the guard is not given the RUNPATH the build asks for, so it cannot compare the whole "
        "set and a missing entry ships"
    )


@pytest.mark.unit
def test_the_delegate_is_exported_the_way_executorch_exports_its_backends():
    """The delegate must be linkable in-tree as executorch::backend_tensorrt.

    Match ExecuTorch's backend naming in-tree. Installed consumers use the wheel's
    separate CMake package, which discovers the installed runtime and delegate.
    """
    cmake = (
        _REPO_ROOT / "py/torch-tensorrt-executorch-runtime/native/CMakeLists.txt"
    ).read_text(encoding="utf-8")

    # The target, and therefore the shipped libexecutorch_backend_tensorrt.so.
    assert "add_library(executorch_backend_tensorrt SHARED" in cmake
    assert (
        "add_library(executorch::backend_tensorrt ALIAS executorch_backend_tensorrt)"
        in cmake
    )
    # The old name would ship the library as libtorch_tensorrt_executorch_backend.so.
    assert "torch_tensorrt_executorch_backend" not in cmake
    # The wheel's hand-written config defines its imported target without an export set.
    code = [line for line in cmake.splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in code if "install(EXPORT" in line]

    # The package withholds every imported target below this, without failing find_package,
    # so a lower floor would configure cleanly and then fail on the first executorch:: target.
    assert "cmake_minimum_required(VERSION 3.28)" in cmake


def _runtime_setup_tree():
    return ast.parse(_RUNTIME_SETUP_PY.read_text(encoding="utf-8"))


def _setup_tree():
    return ast.parse(_SETUP_PY.read_text(encoding="utf-8"))


def _assignment_value(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return node.value
    raise AssertionError(f"Could not find assignment for {name}")


def _function_def(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Could not find function {name}")


@pytest.mark.unit
def test_runtime_wheel_uses_public_torch_version():
    function = _function_def(_runtime_setup_tree(), "public_version")
    namespace = {}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "<setup.py>", "exec"),
        namespace,
    )

    assert namespace["public_version"]("2.14.0.dev20260726+cu132") == (
        "2.14.0.dev20260726"
    )


@pytest.mark.unit
def test_runtime_wheel_version_is_independent_of_the_main_wheel(monkeypatch, tmp_path):
    """The companion uses its own base version, including for source-only builds."""
    function = _function_def(_runtime_setup_tree(), "get_runtime_version")
    (tmp_path / "version.txt").write_text("0.1.0\n")
    namespace = {
        "os": os,
        "subprocess": subprocess,
        "REPO_ROOT": _REPO_ROOT,
        "HERE": tmp_path,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), str(_RUNTIME_SETUP_PY), "exec"
        ),
        namespace,
    )
    monkeypatch.setenv(
        "TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION", "0.1.0.dev20200103+cu132"
    )
    assert namespace["get_runtime_version"]() == "0.1.0.dev20200103+cu132"
    monkeypatch.delenv("TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "abcdef0\n")
    assert namespace["get_runtime_version"]() == "0.1.0.dev0+abcdef0"


@pytest.mark.unit
@pytest.mark.parametrize(
    "requested",
    [
        "0.1.0",
        "0.2.0 EXACT",
        "0.3.0",
        "2.15.0",
        "0.1...0.2",
        "0.1...<0.2",
        "0.2...0.3",
        "0.1...<1",
        "0.1...1",
        "0.1...<1.1",
        "0.1...<2",
    ],
)
def test_cmake_version_uses_the_companion_distribution(tmp_path, requested):
    """Compare real find_package results with CMake's SameMajorVersion generator."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not installed")
    build = next(
        node
        for node in _runtime_setup_tree().body
        if isinstance(node, ast.ClassDef) and node.name == "BazelBuild"
    )
    namespace = {
        "build_py": object,
        "CMAKE_PACKAGE": "executorch_backend_tensorrt",
        "USE_RTX": False,
        "pathlib": pathlib,
        "shutil": shutil,
        "re": re,
        "_CMAKE_CONFIG_SOURCE": _RUNTIME_SETUP_PY.parent
        / "cmake/executorch_backend_tensorrt-config.cmake",
    }
    exec(
        compile(
            ast.Module(body=[build], type_ignores=[]), str(_RUNTIME_SETUP_PY), "exec"
        ),
        namespace,
    )
    command = namespace["BazelBuild"]()
    command.distribution = types.SimpleNamespace(
        get_version=lambda: "0.2.0.dev20200103+cu132"
    )
    command._install_cmake_package(tmp_path)
    version_file = (
        tmp_path
        / "lib/cmake/executorch_backend_tensorrt/executorch_backend_tensorrt-config-version.cmake"
    )
    text = version_file.read_text()
    assert 'set(PACKAGE_VERSION "0.2.0")' in text
    assert (
        'set(EXECUTORCH_BACKEND_TENSORRT_FULL_VERSION "0.2.0.dev20200103+cu132")'
        in text
    )
    standard = tmp_path / "standard.cmake"
    generator = tmp_path / "generate.cmake"
    generator.write_text(
        "include(CMakePackageConfigHelpers)\n"
        f'write_basic_package_version_file("{standard}" VERSION "0.2.0" '
        "COMPATIBILITY SameMajorVersion ARCH_INDEPENDENT)\n"
    )
    result = subprocess.run(
        [cmake, "-P", str(generator)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    found = []
    for name, version in (("generated", version_file), ("standard", standard)):
        prefix = tmp_path / name / "prefix"
        prefix.mkdir(parents=True)
        (prefix / "probe-config.cmake").write_text("set(probe_FOUND TRUE)\n")
        shutil.copyfile(version, prefix / "probe-config-version.cmake")
        source = tmp_path / name / "app"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.28)\nproject(probe LANGUAGES NONE)\n"
            f'find_package(probe {requested} QUIET CONFIG PATHS "{prefix}" NO_DEFAULT_PATH)\n'
            'file(WRITE "${CMAKE_BINARY_DIR}/found.txt" "${probe_FOUND}")\n'
        )
        binary = tmp_path / name / "build"
        result = subprocess.run(
            [cmake, "-S", str(source), "-B", str(binary)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        found.append((binary / "found.txt").read_text())
    assert (
        found[0] == found[1]
    ), f"{requested}: generated={found[0]}, standard={found[1]}"


@pytest.mark.unit
@pytest.mark.parametrize("requested", ["0.1...1", "0.1...<1.1", "0.1...<2"])
def test_cmake_version_rejects_missing_range_major_guard(
    monkeypatch, tmp_path, requested
):
    copyfile = shutil.copyfile

    def without_range_major_guard(source, destination, **kwargs):
        result = copyfile(source, destination, **kwargs)
        if source.name == "executorch_backend_tensorrt-config-version.cmake":
            text, count = re.subn(
                r'  if\(PACKAGE_FIND_VERSION_RANGE_MAX STREQUAL "INCLUDE"\n'
                r".*?  elseif\(PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION_MIN\)",
                "  if(PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION_MIN)",
                Path(destination).read_text(),
                flags=re.DOTALL,
            )
            assert count == 1
            Path(destination).write_text(text)
        return result

    monkeypatch.setattr(shutil, "copyfile", without_range_major_guard)
    with pytest.raises(AssertionError, match="generated=1, standard=0"):
        test_cmake_version_uses_the_companion_distribution(tmp_path, requested)


@pytest.mark.unit
def test_runtime_readme_build_recipe_sets_the_version():
    """The optional version override in the build recipe must name the companion, not its dependency."""
    readme = (_REPO_ROOT / "py/torch-tensorrt-executorch-runtime/README.md").read_text(
        encoding="utf-8"
    )
    recipes = [
        block
        # Any language tag, not just bash/sh: the README also carries a ```cmake block, and a
        # pattern that does not recognise an opener treats it as content, which shifts every
        # fence pair after it and hides the recipe this test exists to read.
        for block in re.findall(r"```[a-zA-Z]*\n(.*?)```", readme, re.DOTALL)
        if "pip wheel" in block
    ]
    assert recipes, "the README no longer carries a pip wheel build recipe"
    variable = "TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION"
    for recipe in recipes:
        exports = [
            line
            for line in recipe.splitlines()
            if re.match(rf"\s*(?:export\s+)?{variable}=", line)
            and not line.lstrip().startswith("#")
        ]
        assert exports, (
            f"the build recipe does not set {variable} on an uncommented line, so the build would "
            "stop rather than record the version the wheel requires"
        )
        # The recipe sets its CUDA row once and reuses it, so a reader on another row edits one line.
        # Expand from the whole file, since the setting and the use are in different blocks of one
        # sequence.
        assignments = dict(
            re.findall(r"(?m)^\s*(?:export\s+)?(\w+)=[\"']?([^\"'\s]+)", readme)
        )
        for line in exports:
            value = line.split("=", 1)[1].strip().strip("\"'")
            for name, setting in assignments.items():
                value = value.replace(f"${{{name}}}", setting).replace(
                    f"${name}", setting
                )
            assert (
                "$" not in value
            ), f"unexpanded variable in {value}, file sets {assignments}"
            from packaging.version import Version

            assert (
                Version(value).base_version
                == (_RUNTIME_SETUP_PY.parent / "version.txt").read_text().strip()
            )


def _co_names_and_consts(code) -> list[str]:
    """Every name and string constant the compiled code actually carries, nested code included.

    Reading the code object rather than the source is what makes the reachability check meaningful:
    a commented-out tail leaves no trace here, while it stays fully visible to a substring search of
    the text.
    """
    found = [*code.co_names, *code.co_varnames]
    for constant in code.co_consts:
        if isinstance(constant, str):
            found.append(constant)
        elif isinstance(constant, types.CodeType):
            found.extend(_co_names_and_consts(constant))
    return found


def _executable_source(path: Path) -> str:
    """The module's code with every docstring dropped, so prose cannot satisfy a check.

    Comments go too, because ``ast`` never keeps them. A plain text search over this file was
    satisfied by a copy reduced to a docstring and an empty ``main``, which is the whole reason the
    check reads the parsed tree instead.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _assert_the_device_export_checks_its_boundary(path: Path) -> None:
    source = _executable_source(path)
    for fragment in (
        "skip_h2d_for_method_inputs=True",
        "skip_d2h_for_method_outputs=True",
        "alloc_graph_input=False",
        "alloc_graph_output=False",
        "_h2d_copy",
        "_d2h_copy",
        "plan.operators",
    ):
        assert fragment in source, (
            f"{path.name} no longer contains {fragment!r} in its code, so it does not "
            "prove the boundary copies are absent"
        )


@pytest.mark.parametrize("gutted", [False, True])
@pytest.mark.unit
def test_device_export_checks_the_serialized_boundary(tmp_path, gutted):
    """Keep serialized boundary checks alongside the separate workflow execution tests.

    Reading the example rather than running it, because running it needs a GPU and the whole export
    stack, and this test lane has neither. What it can do is refuse to be satisfied by text that
    never executes: the gutted case is the real file turned into one docstring with an empty
    ``main`` under it, which the earlier search could not tell from the real thing.
    """
    path = _REPO_ROOT / "examples/torchtrt_executorch_example/export_device_resident.py"
    if not gutted:
        _assert_the_device_export_checks_its_boundary(path)
        return
    prose = path.read_text(encoding="utf-8").replace('"""', "'''")
    gutted_path = tmp_path / path.name
    gutted_path.write_text(
        f'"""{prose}"""\n\n\ndef main() -> None:\n    pass\n', encoding="utf-8"
    )
    with pytest.raises(AssertionError):
        _assert_the_device_export_checks_its_boundary(gutted_path)


@pytest.mark.unit
def test_ci_runtime_check_asserts_the_delegate_loads_and_registers():
    """Keep the installed delegate load and backend-registration check effective.

    Numerical export and execution are separate checks in the same test lane.
    This check must fail through sys.exit even under optimized Python.
    """
    import yaml

    workflow_text = (
        _REPO_ROOT / ".github/workflows/executorch-test-linux.yml"
    ).read_text(encoding="utf-8")

    match = re.search(r"runtime_check='([^']*)'", workflow_text)
    assert (
        match
    ), "executorch-test-linux.yml no longer defines a runtime_check one-liner"
    runtime_check = match.group(1)

    # Every required fragment has to be REACHABLE, not merely present. The one-liner is Python, so a
    # single "#" anywhere in it comments out the rest of the statement while leaving the text intact
    # for the substring checks below: `import sys, torch; # ...the whole check...` satisfies all of
    # them and exits 0 on a machine with no delegate installed. Commenting out the leading print is
    # the natural first move when debugging this step, and the print comes first in the string. The
    # sibling reachability test strips whole-line YAML comments for the same reason, but a mid-line
    # "#" here is a Python comment, so that pass does not see it.
    #
    # Compile the string and read the code object, which is the only view that agrees with what the
    # interpreter will actually run.
    compiled = compile(runtime_check, "<runtime_check>", "exec")
    reachable = "\n".join(
        instruction
        for instruction in _co_names_and_consts(compiled)
        if isinstance(instruction, str)
    )

    for fragment in (
        "EXECUTORCH_COMPANION",
        "BACKEND_NAME",
        "Runtime",
        "is_available",
        "XnnpackBackend",
        "CudaBackend",
        "sys.exit",
    ):
        assert fragment in runtime_check, (
            f"the CI runtime check no longer contains {fragment!r}, so it no longer proves the "
            f"delegate loads and registers: {runtime_check}"
        )
        # The attribute chains appear in the code object split across names, so compare on the last
        # segment, which is the part a comment would remove.
        needle = fragment.rsplit(".", 1)[-1]
        assert needle in reachable, (
            f"the CI runtime check mentions {fragment!r} but the interpreter never reaches it, so "
            "the step would pass without loading the delegate. A '#' inside the one-liner comments "
            f"out the rest of the statement: {runtime_check}"
        )
    # assert would be compiled out under python -O, which is why the check uses sys.exit; guard
    # that reasoning too, so a rewrite back to assert is caught.
    assert "assert " not in runtime_check, (
        "the CI runtime check uses assert, which python -O compiles out, so a runtime with no "
        "backends registered would pass"
    )

    # The string has to actually run in a step, or asserting its content proves nothing. Parse the
    # workflow and require a script that both defines it and runs it as the invocation whose exit
    # status becomes the step's. A second, identical-looking call sits inside
    # `if [[ "${check_status}" -ne 0 ]]` as a gdb backtrace and ends in `|| true`, so it runs only
    # after the check has already failed and can never fail the job; a plain substring search is
    # satisfied by that decoy even when the real call is neutered. Anchor on the executing form:
    # the env-prefixed call that begins its line. The gdb copy begins with `--args python`, so it
    # does not match, and replacing the status-bearing call with `true ||` turns this red.
    document = yaml.safe_load(workflow_text)
    scripts = [
        text
        for job in document["jobs"].values()
        if isinstance(job, dict)
        for text in (
            [str((job.get("with") or {}).get("script") or "")]
            + [
                str(step.get("run") or "")
                for step in job.get("steps") or []
                if isinstance(step, dict)
            ]
        )
    ]
    executing = [
        text
        for text in scripts
        if "runtime_check='" in text
        and re.search(
            r'^\s*PYTHONFAULTHANDLER=1 python -u -X faulthandler -c "\$\{runtime_check\}"',
            text,
            re.MULTILINE,
        )
    ]
    assert executing, (
        "no workflow script both defines runtime_check and runs it as the status-bearing "
        "invocation, so the delegate load check does not execute in CI"
    )


@pytest.mark.unit
@pytest.mark.parametrize("companion", ["0.1.0.dev20200103+cu130", "0.1.0"])
@pytest.mark.parametrize("cuda", [None, "12.6", "12.8", "13.0", "13.2", "14.0"])
def test_runtime_wheel_pins_its_cuda_13_dependencies(monkeypatch, cuda, companion):
    """Run setup with simulated installed versions and inspect the metadata it hands setuptools."""
    import runpy

    import setuptools

    fake_torch = types.ModuleType("torch")
    fake_torch.version = types.SimpleNamespace(cuda=cuda)
    fake_torch.__version__ = "2.15.0.dev20200103+cu130"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION", companion)
    # No torch-tensorrt entry: the build no longer asks for its version, and leaving it here would
    # make the query assertion below pass against a build that had started asking again.
    versions = {
        "executorch": "1.5.0.dev20200103+cu130",
        "tensorrt-cu13": "11.2.1",
        "nvidia-cuda-runtime": "13.0.0",
    }
    queries = []
    original_version = importlib.metadata.version

    def installed_version(name):
        if name in versions or name in {"tensorrt-cu12", "nvidia-cuda-runtime-cu12"}:
            queries.append(name)
            return versions[name]
        return original_version(name)

    monkeypatch.setattr(importlib.metadata, "version", installed_version)
    metadata = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: metadata.update(kwargs))
    if cuda not in {"13.0", "13.2"}:
        with pytest.raises(RuntimeError, match="CUDA 13 is required"):
            runpy.run_path(str(_RUNTIME_SETUP_PY))
        assert queries == []
        assert metadata == {}
    else:
        runpy.run_path(str(_RUNTIME_SETUP_PY))
        assert queries == list(versions)
        assert metadata["version"] == companion
        # Only what the delegate links, and ExecuTorch keeps the label (except on PyPI, below) because the delegate links one
        # specific build of it. The inference library and the CUDA runtime have no label to keep.
        # PyTorch and Torch-TensorRT are deliberately absent: neither is linked, requiring the second
        # would make this wheel depend on the project that builds it, and ExecuTorch leaves the choice
        # of PyTorch build to the user rather than pinning one.
        # A wheel for PyPI has no label, so neither does its ExecuTorch requirement: PyPI's
        # ExecuTorch has none to match.
        executorch = versions["executorch"]
        if "+" not in companion:
            executorch = executorch.partition("+")[0]
        assert set(metadata["install_requires"]) == {
            f"executorch=={executorch}",
            "torch",
            f"tensorrt-cu13=={versions['tensorrt-cu13'].partition('+')[0]}",
            f"nvidia-cuda-runtime=={versions['nvidia-cuda-runtime'].partition('+')[0]}",
        }


@pytest.mark.unit
def test_packaging_declares_executorch_extra():
    tree = _setup_tree()
    extras = _assignment_value(tree, "EXTRAS_REQUIRE")
    assert isinstance(extras, ast.Dict)

    extras_by_name = {
        key.value: value
        for key, value in zip(extras.keys, extras.values)
        if isinstance(key, ast.Constant)
    }
    for extra_name in ("executorch", "all"):
        assert extra_name in extras_by_name
        requirements = extras_by_name[extra_name]
        assert isinstance(requirements, ast.List)
        # Authoring follows the source pin. A published build adds its companion after
        # this literal, where its own index also carries the ExecuTorch the companion pins.
        named = [e.id for e in requirements.elts if isinstance(e, ast.Name)]
        assert named == ["EXECUTORCH_REQUIREMENT"], named

    setup_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setup"
    )
    extras_keyword = next(
        (keyword for keyword in setup_call.keywords if keyword.arg == "extras_require"),
        None,
    )
    assert extras_keyword is not None
    assert isinstance(extras_keyword.value, ast.Name)
    assert extras_keyword.value.id == "EXTRAS_REQUIRE"


@pytest.mark.unit
def test_executorch_is_not_base_install_requirement():
    tree = _setup_tree()
    for function_name in (
        "get_jetpack_requirements",
        "get_sbsa_requirements",
        "get_x86_64_requirements",
        "get_requirements",
    ):
        function = _function_def(tree, function_name)
        assert not any(
            isinstance(node, ast.Name) and node.id == "EXECUTORCH_REQUIREMENT"
            for node in ast.walk(function)
        )


@pytest.mark.unit
def test_main_wheel_does_not_package_executorch_delegate_headers():
    assert "include/torch_tensorrt/executorch/*.h" not in _SETUP_PY.read_text(
        encoding="utf-8"
    )


def _stub_node(name, target=None):
    return types.SimpleNamespace(name=name, target=name if target is None else target)


def _stub_exported_program(constants, name_to_fqn=None):
    sig = (
        None
        if name_to_fqn is None
        else types.SimpleNamespace(inputs_to_lifted_custom_objs=name_to_fqn)
    )
    return types.SimpleNamespace(constants=constants, graph_signature=sig)


@_needs_exporter
@pytest.mark.unit
def test_resolve_lifted_custom_obj_via_signature_fqn():
    # Modern torch.export: placeholder name differs from the constants FQN key.
    sentinel = object()
    ep = _stub_exported_program({"engine_fqn": sentinel}, {"obj_engine": "engine_fqn"})
    assert _resolve_lifted_custom_obj(ep, _stub_node("obj_engine")) is sentinel


@_needs_exporter
@pytest.mark.unit
def test_resolve_lifted_custom_obj_legacy_fallback():
    # No signature mapping: fall back to a direct name/target lookup.
    sentinel = object()
    ep = _stub_exported_program({"engine": sentinel}, name_to_fqn=None)
    assert _resolve_lifted_custom_obj(ep, _stub_node("engine")) is sentinel


@_needs_exporter
@pytest.mark.unit
def test_resolve_lifted_custom_obj_signature_present_name_absent_is_none():
    # A present-but-incomplete mapping must not bind a different object by name.
    ep = _stub_exported_program({"engine": object()}, {"some_other_obj": "x"})
    assert _resolve_lifted_custom_obj(ep, _stub_node("engine")) is None


@_needs_exporter
@pytest.mark.unit
def test_resolve_lifted_custom_obj_missing_is_none():
    ep = _stub_exported_program({}, name_to_fqn=None)
    assert _resolve_lifted_custom_obj(ep, _stub_node("missing")) is None


@_needs_exporter
@pytest.mark.unit
def test_resolve_lifted_custom_obj_unwraps_fake_script_object():
    class _Real:
        pass

    fake = FakeScriptObject(object(), "Engine", _Real())
    ep = _stub_exported_program({"engine_fqn": fake}, {"obj_engine": "engine_fqn"})
    resolved = _resolve_lifted_custom_obj(ep, _stub_node("obj_engine"))
    assert not isinstance(resolved, FakeScriptObject)
    assert isinstance(resolved, _Real)


# --- per-partition target_device (TensorRTPartitioner) -----------------------
# These exercise the partitioner directly, so they need ExecuTorch installed;
# they run in the dedicated executorch CI job and skip elsewhere.


@pytest.mark.unit
def test_resolve_target_device_uses_partition_engine(monkeypatch):
    """The device comes from the partition's own engine node, read as metadata only.

    DEVICE_IDX is the only slot wanted, and this runs once per partition on every
    export that does not pin ``target_device`` -- the default -- so reading the full
    record would re-serialize each engine to look at one string.
    """
    pytest.importorskip("executorch.exir")
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import DEVICE_IDX
    from torch_tensorrt.executorch import partitioner as P

    part = P.TensorRTPartitioner()
    engine_node = object()
    monkeypatch.setattr(P, "_get_engine_nodes_in", lambda nodes: [engine_node])
    info = ["0"] * (DEVICE_IDX + 1)
    info[DEVICE_IDX] = "2"
    calls = []

    def _spy(ep, n, **kwargs):
        calls.append(kwargs)
        return info

    monkeypatch.setattr(P, "_get_engine_info_for_node", _spy)

    partition = types.SimpleNamespace(id=0, nodes=[engine_node])
    assert part._resolve_target_device_for_partition(object(), partition) == b"cuda:2"
    assert calls == [{"metadata_only": True}]


@pytest.mark.unit
def test_resolve_target_device_falls_back_when_not_one_engine(monkeypatch):
    pytest.importorskip("executorch.exir")
    from torch_tensorrt.executorch import partitioner as P

    part = P.TensorRTPartitioner()
    partition = types.SimpleNamespace(id=1, nodes=[])

    monkeypatch.setattr(P, "_get_engine_nodes_in", lambda nodes: [])
    assert part._resolve_target_device_for_partition(object(), partition) == b"cuda:0"

    monkeypatch.setattr(P, "_get_engine_nodes_in", lambda nodes: [object(), object()])
    assert part._resolve_target_device_for_partition(object(), partition) == b"cuda:0"


@pytest.mark.unit
def test_per_partition_distinct_target_devices(monkeypatch):
    pytest.importorskip("executorch.exir")
    from torch_tensorrt.dynamo.runtime._TorchTensorRTModule import DEVICE_IDX
    from torch_tensorrt.executorch import partitioner as P

    part = P.TensorRTPartitioner()
    # Each partition's engine node carries its own device id as its value.
    monkeypatch.setattr(P, "_get_engine_nodes_in", lambda nodes: [nodes[0]])

    def fake_info(ep, node, **kwargs):
        info = ["0"] * (DEVICE_IDX + 1)
        info[DEVICE_IDX] = str(node)
        return info

    monkeypatch.setattr(P, "_get_engine_info_for_node", fake_info)
    d0 = part._resolve_target_device_for_partition(
        object(), types.SimpleNamespace(id=0, nodes=["0"])
    )
    d1 = part._resolve_target_device_for_partition(
        object(), types.SimpleNamespace(id=1, nodes=["1"])
    )
    assert d0 == b"cuda:0"
    assert d1 == b"cuda:1"
    assert d0 != d1


# --- lift() preserves constant dtype/device ----------------------------------
# lift() replaces get_attr constants with placeholders and copies a fake meta
# "val". It must fakify the source constant through the graph's own fake_mode
# (fake_mode.from_tensor), preserving dtype, device and stride; otherwise a
# non-fp32 or non-CPU lifted constant silently gets fp32/cpu meta.


def _traced_gm_with_parameter(dtype, device, requires_grad=False):
    """A symbolically-traced GraphModule with one get_attr parameter (`c`) of the
    given dtype/device, plus a stub graph_signature lift() can mutate."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c = torch.nn.Parameter(
                torch.zeros(3, 3, dtype=dtype, device=device),
                requires_grad=requires_grad,
            )

        def forward(self, x):
            return x + self.c

    gm = torch.fx.symbolic_trace(M())
    # lift() calls detect_fake_mode over the placeholder "val" metas, so the user
    # input needs a FakeTensor meta.
    fake_mode = FakeTensorMode()
    with fake_mode:
        fake_x = torch.empty(3, 3)
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            node.meta["val"] = fake_x
    sig = types.SimpleNamespace(input_specs=[], output_specs=[], user_inputs=["x"])
    return gm, sig


def _lifted_constant_meta(gm, sig):
    lifted_gm, _, _, _ = lift(gm, sig)
    lifted = [
        n for n in lifted_gm.graph.nodes if n.op == "placeholder" and n.name != "x"
    ]
    assert len(lifted) == 1, f"expected 1 lifted constant, got {len(lifted)}"
    return lifted[0].meta["val"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "dtype, device",
    [
        (torch.bfloat16, "cpu"),
        (torch.float32, "cuda"),
    ],
)
@_needs_exporter
def test_lift_preserves_constant_dtype_device(dtype, device):
    # Runtime gate (not a module-level skipif, which resolves at collection time
    # and is fragile on remote-GPU runners): skip the CUDA case only when no GPU.
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gm, sig = _traced_gm_with_parameter(dtype, device)
    val = _lifted_constant_meta(gm, sig)
    assert isinstance(val, FakeTensor)
    assert val.dtype == dtype
    assert val.device.type == device
    # The source constant is a contiguous 3x3, so from_tensor must carry its real
    # (3, 1) stride onto the meta, not the old all-ones synthetic stride.
    assert val.stride() == torch.zeros(3, 3).stride()


# --- lift() preserves parameter kind and requires_grad -----------------------


@_needs_exporter
@pytest.mark.unit
@pytest.mark.parametrize(
    "dtype, requires_grad",
    [
        (torch.uint8, False),
        (torch.int8, False),
        (torch.float32, False),
        # A trainable weight, so hardcoding either flag value fails the test.
        (torch.float32, True),
    ],
)
def test_lift_keeps_parameter_for_any_dtype(dtype, requires_grad):
    gm, sig = _traced_gm_with_parameter(dtype, "cpu", requires_grad)
    _, graph_signature, state_dict, constants = lift(gm, sig)

    kinds = [spec.kind for spec in graph_signature.input_specs]
    assert InputKind.PARAMETER in kinds, f"expected a PARAMETER, got {kinds}"

    # The weight belongs in the state dict as a parameter, not in constants, or a
    # caller can no longer load a checkpoint into the exported module.
    assert "c" in state_dict, f"weight missing from state_dict: {list(state_dict)}"
    assert isinstance(state_dict["c"], torch.nn.Parameter)
    assert state_dict["c"].dtype == dtype
    assert "c" not in constants

    assert state_dict["c"].requires_grad is requires_grad


# --- save(output_format="executorch") forwards ExecuTorch lowering kwargs -------
# After #4440, _save_as_executorch no longer runs the lowering itself: it delegates to
# torch_tensorrt.executorch.export() (which owns the TRT graph surgery + lowering and
# defaults compile_config to get_edge_compile_config()) and then calls
# edge_program.to_executorch(config=backend_config). save() must forward each of
# transform_passes / constant_methods / compile_config / generate_etrecord /
# partitioners / compile_specs into export(), let export() apply
# get_edge_compile_config() when compile_config is omitted (_check_ir_validity=False,
# since the TRT execute_engine placeholder graph fails edge IR validation), and route
# backend_config to to_executorch(). generate_etrecord persists a "<base>_etrecord.bin"
# next to the .pte.


class _FakeData:
    """File-backed data as ExecuTorch's consuming save sees it."""

    def __init__(self, path):
        self.path = str(path)
        self.moved = False


def _patch_executorch_lowering(
    monkeypatch,
    captured,
    log=None,
    supports_consume=True,
    sources=(),
    move=None,
    free=0,
):
    """Spy the seams _save_as_executorch delegates to after #4440, without running a
    real TRT lowering. Records the kwargs forwarded into
    torch_tensorrt.executorch.export() (captured["export_kwargs"]); lets the real
    export() run so its defaults apply, but replaces the innermost
    ExecuTorch lowering, so the kwargs export() finally hands that lowering --
    including the get_edge_compile_config() it substitutes for an omitted
    compile_config -- land in `captured`; and records backend_config from
    to_executorch(). Fills `captured`; returns nothing. With `log`, records the order of
    the ETRecord, program and .ptd writes, and whether each program and .ptd write
    consumes. With `supports_consume=False`, the program is like one from an ExecuTorch
    release before the move: its writes take no consume argument and its data has no
    file_backed_buffers. `sources` are the _FakeData the program's data owns, and
    `move(path)` runs in each consuming write, in place of ExecuTorch's move. `free` is the
    free disk space the save sees; by default a copy doesn't fit."""
    import executorch.exir as exir
    import torch_tensorrt._compile as tc
    import torch_tensorrt.executorch as tte

    class _FakeETRecord:
        def save(self, path):
            if log is not None:
                log.append("etrecord")
            with open(path, "wb") as fh:
                fh.write(b"etrecord")

    class _FakeCord(bytes):
        def file_backed_buffers(self):
            return list(sources)

    class _FakeExec:
        _pte_data = _FakeCord(b"program")
        _tensor_data = {"model": _FakeCord()}

        def save(self, path, *, consume=False):
            if log is not None:
                log.append(("program", consume))
            if consume and move is not None:
                move(path)
            with open(path, "wb") as fh:
                fh.write(b"program")

        def write_to_file(self, f):
            if log is not None:
                log.append(("program", False))
            f.write(b"program")

        def write_tensor_data_to_file(self, outdir, *, consume=False):
            if log is not None:
                log.append(("ptd", consume))
            if consume and move is not None:
                move(os.path.join(outdir, "model.ptd"))

        def get_etrecord(self):
            return _FakeETRecord()

    class _OldExec(_FakeExec):
        _pte_data = b"program"
        _tensor_data = {"model": b""}

        def save(self, path):
            # A released save logs a failed write and returns, so the copy must not use it.
            if log is not None:
                log.append("save")

        def write_tensor_data_to_file(self, outdir):
            super().write_tensor_data_to_file(outdir)

    class _FakeEdge:
        # export() reorders each method's mutations after lowering, over every
        # method the manager holds. No method here holds a program to reorder.
        methods = ()

        def to_executorch(self, config=None):
            captured["backend_config"] = config
            return _FakeExec() if supports_consume else _OldExec()

    # Innermost real lowering seam, called inside export(): capture the kwargs it
    # receives, notably compile_config already resolved to its default when omitted.
    def _fake_lower(exp_program, **kw):
        captured.update(kw)
        return _FakeEdge()

    monkeypatch.setattr(exir, "to_edge_transform_and_lower", _fake_lower)
    monkeypatch.setattr(
        tc.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free)
    )

    # Record what _save_as_executorch forwards into export(), then run the real
    # export() so its default-application and graph staging still execute.
    real_export = tte.export

    def _spy_export(source, **kw):
        captured["export_kwargs"] = kw
        return real_export(source, **kw)

    monkeypatch.setattr(tte, "export", _spy_export)
    # ENABLED_FEATURES is an immutable namedtuple; swap the whole module attribute.
    monkeypatch.setattr(
        tc, "ENABLED_FEATURES", types.SimpleNamespace(torch_tensorrt_runtime=True)
    )


@pytest.mark.unit
def test_save_executorch_forwards_lowering_kwargs(monkeypatch, tmp_path):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig

    captured = {}
    _patch_executorch_lowering(monkeypatch, captured)

    sentinel_passes = [object()]
    sentinel_methods = {"get_max_seq_len": 128}
    caller_cfg = EdgeCompileConfig(_check_ir_validity=True)
    out = str(tmp_path / "model.pte")

    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    default_alignment = ExecutorchBackendConfig().memory_planning_pass.alignment
    tc._save_as_executorch(
        ep,
        out,
        partitioners=[],
        compile_specs=[],
        backend_config=None,
        constant_methods=sentinel_methods,
        transform_passes=sentinel_passes,
        compile_config=caller_cfg,
        generate_etrecord=True,
    )

    # Every ExecuTorch lowering kwarg is forwarded verbatim into export().
    export_kwargs = captured["export_kwargs"]
    assert export_kwargs["transform_passes"] is sentinel_passes
    assert export_kwargs["constant_methods"] is sentinel_methods
    assert export_kwargs["compile_config"] is caller_cfg
    assert export_kwargs["generate_etrecord"] is True
    assert export_kwargs["partitioners"] == []
    assert export_kwargs["compile_specs"] == []
    # A caller-supplied compile_config reaches the lowering verbatim (explicit override
    # respected, not replaced with the default even though it sets
    # _check_ir_validity=True).
    assert captured["compile_config"] is caller_cfg
    assert captured["compile_config"]._check_ir_validity is True
    # With no backend_config, to_executorch() gets ExecuTorch's defaults with memory
    # planned on TensorRT's 256-byte boundary.
    assert captured["backend_config"].memory_planning_pass.alignment == 256
    # ExecutorchBackendConfig's default planner is one instance shared by every config in the
    # process, so it must be copied rather than raised in place.
    assert ExecutorchBackendConfig().memory_planning_pass.alignment == default_alignment
    # ETRecord persisted next to the .pte per ET's "<base>_etrecord.bin" convention.
    assert (tmp_path / "model_etrecord.bin").exists()


@pytest.mark.unit
def test_save_executorch_does_not_consume(monkeypatch, tmp_path):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc

    log = []
    _patch_executorch_lowering(monkeypatch, {}, log=log)
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    tc._save_as_executorch(ep, str(tmp_path / "model.pte"))

    assert log == [("program", False), ("ptd", False)]


@pytest.mark.unit
@pytest.mark.parametrize(
    "free, old_output, moves",
    [(0, 0, True), (2**40, 0, False), (0, 64, False)],  # the old output is replaced
)
def test_save_in_the_offload_block_moves_the_engines_when_a_copy_does_not_fit(
    monkeypatch, tmp_path, free, old_output, moves
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_to_disk,
    )

    log = []
    _patch_executorch_lowering(monkeypatch, {}, log=log, free=free)
    if old_output:
        (tmp_path / "model.pte").write_bytes(b"p" * old_output)
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    # The block compile_and_save saves in, where the engine files are deleted after the save.
    with offload_engines_to_disk():
        tc._save_as_executorch(ep, tmp_path / "model.pte")

    assert log == [("program", moves), ("ptd", moves)]


@pytest.mark.unit
def test_save_in_the_offload_block_warns_when_the_program_name_blocks_the_move(
    monkeypatch, tmp_path, caplog
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_to_disk,
    )

    engine = tmp_path / "a.engine"
    engine.write_bytes(b"e" * 64)
    log = []
    _patch_executorch_lowering(monkeypatch, {}, log=log, sources=[_FakeData(engine)])
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    caplog.set_level("WARNING", logger=tc.logger.name)
    # ExecuTorch's save takes only a .pte path; its .ptd write moves data for any name.
    with offload_engines_to_disk():
        tc._save_as_executorch(ep, str(tmp_path / "model.bin"))

    assert log == [("program", False), ("ptd", True)]
    assert "ends with .pte" in caplog.text


@pytest.mark.unit
def test_save_in_the_offload_block_copies_with_an_executorch_without_consume(
    monkeypatch, tmp_path
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_to_disk,
    )

    log = []
    _patch_executorch_lowering(monkeypatch, {}, log=log, supports_consume=False)
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    with offload_engines_to_disk():
        tc._save_as_executorch(ep, str(tmp_path / "model.pte"))

    assert log == [("program", False), ("ptd", False)]
    assert (tmp_path / "model.pte").read_bytes() == b"program"


@pytest.mark.unit
def test_save_in_the_offload_block_copies_when_writing_an_etrecord(
    monkeypatch, tmp_path
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_to_disk,
    )

    log = []
    _patch_executorch_lowering(monkeypatch, {}, log=log)
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    with offload_engines_to_disk():
        tc._save_as_executorch(ep, str(tmp_path / "model.pte"), generate_etrecord=True)

    # The ETRecord reads the engines after the program is written.
    assert log == [("program", False), ("ptd", False), "etrecord"]


@pytest.mark.unit
@pytest.mark.parametrize("moved", [True, False])
def test_a_failed_move_deletes_its_outputs_and_the_files_it_moved_from(
    monkeypatch, tmp_path, moved
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc
    from torch_tensorrt.dynamo.runtime._offloaded_engines import (
        offload_engines_to_disk,
    )

    # Other data the save moves, such as CUDA weights: one moved from, one untouched.
    cut, kept = _FakeData(tmp_path / "cut.data"), _FakeData(tmp_path / "kept.data")
    for data in (cut, kept):
        pathlib.Path(data.path).write_bytes(b"w" * 64)
    pte, ptd = tmp_path / "model.pte", tmp_path / "model.ptd"

    def stopped(path):
        # The program is written; the disk fills during the .ptd.
        if path.endswith(".ptd"):
            pathlib.Path(path).write_bytes(b"part")
            cut.moved = moved
            raise OSError(errno.ENOSPC, "No space left on device")

    _patch_executorch_lowering(monkeypatch, {}, sources=[cut, kept], move=stopped)
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    with offload_engines_to_disk():
        with pytest.raises(OSError, match="No space left") as raised:
            tc._save_as_executorch(ep, str(pte))

    # Once data moved, the outputs can't be finished; before that, the failure is a copy's.
    assert os.path.exists(kept.path)
    assert [os.path.exists(p) for p in (cut.path, pte, ptd)] == [not moved] * 3
    notes = getattr(raised.value, "__notes__", [])
    assert any("Export again" in note for note in notes) == moved


@_needs_torch_tensorrt
@pytest.mark.unit
@pytest.mark.parametrize(
    "free, old_ptd, fits",
    [
        (1649, None, False),  # 1000 + 500 bytes with a tenth to spare need 1650
        (1650, None, True),
        (1649, "dense", True),  # the old .ptd is replaced, so its blocks count as free
        (1649, "sparse", False),  # a sparse old .ptd holds no blocks
    ],
)
def test_a_copy_fits_with_room_for_every_output_and_a_tenth_more(
    monkeypatch, tmp_path, free, old_ptd, fits
):
    import torch_tensorrt._compile as tc

    measured = []
    monkeypatch.setattr(
        tc.shutil,
        "disk_usage",
        lambda path: measured.append(path) or types.SimpleNamespace(free=free),
    )
    program = types.SimpleNamespace(
        _pte_data=b"p" * 1000, _tensor_data={"model": b"d" * 500}
    )
    pte, ptd = tmp_path / "model.pte", tmp_path / "model.ptd"
    if old_ptd == "dense":
        ptd.write_bytes(os.urandom(64 * 1024))
    elif old_ptd == "sparse":
        ptd.touch()
        os.truncate(ptd, 64 * 1024)

    assert tc._copy_fits(program, [str(pte), str(ptd)]) is fits
    assert measured == [str(tmp_path)]


@pytest.mark.unit
def test_save_executorch_defaults_when_lowering_kwargs_omitted(monkeypatch, tmp_path):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc

    captured = {}
    _patch_executorch_lowering(monkeypatch, captured)

    out = str(tmp_path / "model.pte")
    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    tc._save_as_executorch(ep, out)

    # _save_as_executorch forwards None for every omitted lowering kwarg, delegating
    # the defaults to export().
    export_kwargs = captured["export_kwargs"]
    assert export_kwargs["compile_config"] is None
    assert export_kwargs["transform_passes"] is None
    assert export_kwargs["constant_methods"] is None
    assert export_kwargs["partitioners"] is None
    assert export_kwargs["compile_specs"] is None
    assert export_kwargs["generate_etrecord"] is False
    # export() substitutes get_edge_compile_config() for the omitted compile_config
    # (_check_ir_validity=False) and that config reaches the lowering.
    assert captured["compile_config"]._check_ir_validity is False
    assert captured["transform_passes"] is None
    assert captured["generate_etrecord"] is False
    # No etrecord written when generate_etrecord is falsy.
    assert not (tmp_path / "model_etrecord.bin").exists()


@pytest.mark.unit
def test_save_executorch_does_not_require_the_cpp_runtime(monkeypatch, tmp_path):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt._compile as tc

    captured = {}
    _patch_executorch_lowering(monkeypatch, captured)
    monkeypatch.setattr(
        tc, "ENABLED_FEATURES", types.SimpleNamespace(torch_tensorrt_runtime=False)
    )

    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    tc._save_as_executorch(ep, str(tmp_path / "python-only.pte"))

    assert "export_kwargs" in captured
    assert (tmp_path / "python-only.pte").is_file()


# --- the same lowering kwargs flow through the *public* torch_tensorrt.save() -----
# save() pops the ExecuTorch-only kwargs and forwards them to _save_as_executorch
# from three dispatch branches: an ExportedProgram input, a GraphModule with
# retrace=True (re-exported here), and a GraphModule with retrace=False (routed
# through the dynamo exporter). Each must extract the options and forward them.


class _AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1


def _stub_save_as_executorch(monkeypatch):
    """Capture the (module, file_path, kwargs) that save() forwards to
    _save_as_executorch without running the real lowering."""
    import torch_tensorrt._compile as tc

    calls = []

    def _fake(module, file_path, **kw):
        calls.append({"module": module, "file_path": file_path, "kwargs": kw})

    monkeypatch.setattr(tc, "_save_as_executorch", _fake)
    return calls


def _assert_lowering_kwargs_forwarded(kw, methods, passes, cfg):
    assert kw["constant_methods"] is methods
    assert kw["transform_passes"] is passes
    assert kw["compile_config"] is cfg
    assert kw["generate_etrecord"] is True
    assert kw["partitioners"] == []
    assert kw["compile_specs"] == []
    assert kw["backend_config"] is None


@pytest.mark.unit
def test_public_save_forwards_lowering_kwargs_exported_program(monkeypatch, tmp_path):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt
    from executorch.exir import EdgeCompileConfig

    calls = _stub_save_as_executorch(monkeypatch)
    methods = {"get_max_seq_len": 128}
    passes = [object()]
    cfg = EdgeCompileConfig(_check_ir_validity=False)
    out = str(tmp_path / "ep.pte")

    ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    torch_tensorrt.save(
        ep,
        out,
        output_format="executorch",
        partitioners=[],
        compile_specs=[],
        backend_config=None,
        constant_methods=methods,
        transform_passes=passes,
        compile_config=cfg,
        generate_etrecord=True,
    )

    assert len(calls) == 1
    assert calls[0]["module"] is ep
    _assert_lowering_kwargs_forwarded(calls[0]["kwargs"], methods, passes, cfg)


@pytest.mark.unit
def test_public_save_forwards_lowering_kwargs_graphmodule_retrace(
    monkeypatch, tmp_path
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt
    from executorch.exir import EdgeCompileConfig

    calls = _stub_save_as_executorch(monkeypatch)
    methods = {"get_max_seq_len": 128}
    passes = [object()]
    cfg = EdgeCompileConfig(_check_ir_validity=False)
    out = str(tmp_path / "gm_retrace.pte")

    gm = torch.export.export(_AddOne(), (torch.randn(2, 2),)).module()
    torch_tensorrt.save(
        gm,
        out,
        output_format="executorch",
        retrace=True,
        arg_inputs=(torch.randn(2, 2),),
        partitioners=[],
        compile_specs=[],
        backend_config=None,
        constant_methods=methods,
        transform_passes=passes,
        compile_config=cfg,
        generate_etrecord=True,
    )

    assert len(calls) == 1
    _assert_lowering_kwargs_forwarded(calls[0]["kwargs"], methods, passes, cfg)


@pytest.mark.unit
def test_public_save_forwards_lowering_kwargs_graphmodule_no_retrace(
    monkeypatch, tmp_path
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt
    import torch_tensorrt.dynamo._exporter as _exporter
    from executorch.exir import EdgeCompileConfig

    calls = _stub_save_as_executorch(monkeypatch)
    # retrace=False routes through the dynamo exporter (TRT-specific graph surgery);
    # stub it so the test isolates save()'s option extraction + forwarding. The stub
    # returns a real ExportedProgram because save() runs
    # _declare_aliased_kv_mutations_on_ep over the exporter's result before forwarding
    # it, and that pass reads .graph_module / .graph_signature. This program has no
    # engine nodes, so the pass returns it unchanged and the identity assertion below
    # still pins exactly what the exporter produced.
    stub_ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    monkeypatch.setattr(_exporter, "export", lambda *a, **k: stub_ep)

    methods = {"get_max_seq_len": 128}
    passes = [object()]
    cfg = EdgeCompileConfig(_check_ir_validity=False)
    out = str(tmp_path / "gm_no_retrace.pte")

    gm = torch.export.export(_AddOne(), (torch.randn(2, 2),)).module()
    torch_tensorrt.save(
        gm,
        out,
        output_format="executorch",
        retrace=False,
        partitioners=[],
        compile_specs=[],
        backend_config=None,
        constant_methods=methods,
        transform_passes=passes,
        compile_config=cfg,
        generate_etrecord=True,
    )

    assert len(calls) == 1
    assert calls[0]["module"] is stub_ep
    _assert_lowering_kwargs_forwarded(calls[0]["kwargs"], methods, passes, cfg)


@pytest.mark.unit
@_needs_torch_tensorrt
def test_public_save_graphmodule_to_executorch_skips_retrace_by_default(
    monkeypatch, tmp_path
):
    pytest.importorskip("executorch.exir")
    import torch_tensorrt
    import torch_tensorrt.dynamo._exporter as _exporter

    calls = _stub_save_as_executorch(monkeypatch)
    stub_ep = torch.export.export(_AddOne(), (torch.randn(2, 2),))
    exporter_calls = []

    def _fake_export(*args, **kwargs):
        exporter_calls.append(kwargs)
        return stub_ep

    monkeypatch.setattr(_exporter, "export", _fake_export)

    # Neither retrace nor inputs: a retrace would refuse to run without inputs.
    gm = torch.export.export(_AddOne(), (torch.randn(2, 2),)).module()
    torch_tensorrt.save(gm, str(tmp_path / "gm.pte"), output_format="executorch")

    assert len(exporter_calls) == 1
    assert exporter_calls[0]["use_legacy_exporter"] is True
    assert len(calls) == 1
    assert calls[0]["module"] is stub_ep


@pytest.mark.unit
@_needs_torch_tensorrt
def test_public_save_graphmodule_to_exported_program_still_retraces_by_default(
    tmp_path,
):
    import torch_tensorrt

    gm = torch.export.export(_AddOne(), (torch.randn(2, 2),)).module()
    with pytest.raises(ValueError, match="retrace is True"):
        torch_tensorrt.save(gm, str(tmp_path / "gm.ep"))


@pytest.mark.unit
def test_save_executorch_real_etrecord_is_inspector_consumable(tmp_path):
    """A real lowering with generate_etrecord=True writes a sidecar that ExecuTorch's
    devtools can parse back into an Inspector-consumable ETRecord."""
    pytest.importorskip("executorch.exir")
    pytest.importorskip("executorch.devtools")
    import torch_tensorrt
    from executorch.devtools.etrecord import parse_etrecord
    from torch_tensorrt._features import ENABLED_FEATURES

    if not ENABLED_FEATURES.torch_tensorrt_runtime:
        pytest.skip("output_format='executorch' requires the torch_tensorrt runtime")

    ep = torch.export.export(_AddOne(), (torch.randn(4, 4),))
    out = str(tmp_path / "tiny.pte")
    torch_tensorrt.save(ep, out, output_format="executorch", generate_etrecord=True)

    etrecord_path = tmp_path / "tiny_etrecord.bin"
    assert etrecord_path.exists()

    record = parse_etrecord(str(etrecord_path))
    assert record is not None
    # The parsed record carries the edge-dialect program the Inspector correlates
    # runtime events against.
    assert getattr(record, "edge_dialect_program", None) is not None


_ELF_MACHINES = {"x86_64": 0x3E, "aarch64": 0xB7}


def _elf_object(architecture: str) -> bytes:
    """The first twenty bytes of a 64-bit shared object, which is all the checker reads.

    The platform tag is a claim about the payload, so a wheel has to be able to carry a payload that
    contradicts it. Offsets are from the ELF specification: the machine sits at 18.
    """
    return (
        b"\x7fELF\x02\x01\x01"
        + bytes(9)
        + (3).to_bytes(2, "little")
        + _ELF_MACHINES[architecture].to_bytes(2, "little")
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,should_pass",
    [
        ("well_formed", True),
        ("well_formed_rtx", True),
        ("well_formed_rtx_aarch64", True),
        ("rtx_with_standard_dependency", False),
        ("aarch64_tag", True),
        # A wheel for PyPI has no label, and its ExecuTorch requirement must not have one either.
        ("pypi_release", True),
        ("pypi_release_keeps_the_executorch_label", False),
        ("payload_for_the_other_architecture", False),
        ("truncated_payload", False),
        ("unrepaired_tag", False),
        ("wrong_architecture_floor", False),
        ("wheel_tag_mismatch", False),
        # Taking the expected TensorRT and CUDA versions from the same environment that
        # produced the requirement made the comparison agree with itself, so a wheel built
        # against the wrong ones validated clean.
        ("built_against_an_unpinned_tensorrt", False),
        ("bundles_a_stowaway", False),
        ("bundles_the_executorch_runtime", False),
        ("bundles_the_executorch_runtime_under_a_non_so_name", False),
        ("payload_carries_a_mangled_name", False),
        ("ships_no_cmake_package", False),
        ("declares_itself_pure_python", False),
        ("platform_independent_tag", False),
        ("windows_compound_tag", False),
        ("alien_architecture_tag", False),
        ("requires_an_unpinned_executorch", False),
        ("requires_no_executorch", False),
        ("requires_a_mismatched_executorch_pin", False),
        # Only a PyPI wheel may be built against PyPI's unlabelled ExecuTorch.
        ("labelled_wheel_built_against_unlabelled_executorch", False),
        ("pypi_release_built_against_unlabelled_executorch", True),
        # Only a CUDA build of the pinned major links. Its label comes from the metadata, or from
        # version.py when the metadata has none, and version.py has to describe the same version.
        ("pypi_release_built_against_unlabelled_cpu_executorch", False),
        ("pypi_release_built_against_unlabelled_bare_executorch", False),
        ("pypi_release_built_against_unlabelled_mismatched_executorch", False),
        ("built_against_a_cpu_executorch", False),
        ("built_against_a_cpu_executorch_whose_version_py_says_cuda", False),
        ("built_against_a_cuda12_executorch", False),
        ("requires_torch_tensorrt", False),
        ("pins_torch", False),
        ("requires_no_tensorrt", False),
        ("requires_an_unpinned_cuda_runtime", False),
        ("requirement_carries_a_local_label", False),
        ("no_metadata_at_all", False),
    ],
)
def test_the_wheel_checker_rejects_a_bad_wheel(tmp_path, case, should_pass):
    """The wheel checker has to reject, not just pass on the artifact of the day.

    It is the only thing enforcing wheel contents, platform tag, purelib and Requires-Dist, and
    the first time it rejected anything it rejected this project's own wheel -- a local version
    label on one requirement -- with no test having exercised a rejecting case. Both halves of
    that need a fixture: the label case, and the pin mismatch that motivates reading METADATA at
    all, since setup.py derives every dependency from whatever happens to be installed. That same
    derivation applies to tensorrt-cu13 and nvidia-cuda-runtime, so a wheel that drops one or
    loosens it to a range is exercised too.

    The real checker runs against generated wheels, and its shared-workflow invocation is checked
    for ordering, so changes to either side cannot silently remove validation.
    """
    from wheel.wheelfile import WheelFile

    checker = _REPO_ROOT / ".github/scripts/check-executorch-runtime-wheel.py"
    steps = _runtime_build_steps()
    check_at = next(
        i
        for i, step in enumerate(steps)
        if "check-executorch-runtime-wheel.py" in step.get("run", "")
    )
    check = steps[check_at]
    assert check["if"] == "${{ steps.executorch-runtime.outcome == 'success' }}"
    assert any("Repair Manylinux" in step.get("name", "") for step in steps[:check_at])
    assert any(
        step.get("name") == "Upload wheel to GitHub" for step in steps[check_at + 1 :]
    )
    _assert_the_checker_is_reachable(
        check["run"].split(
            "${CONDA_RUN} python .github/scripts/check-executorch-runtime-wheel.py"
        )[0]
    )
    pins = (_REPO_ROOT / "dev_dep_versions.yml").read_text(encoding="utf-8")

    def _pin(field):
        return re.search(rf'^{field}:\s*"?([^"\s]+)"?\s*$', pins, re.MULTILINE).group(1)

    pin = _pin("__executorch_version__")
    # The checker compares these two against the repository as well, because taking the expected
    # value from the same environment that produced the requirement made the comparison agree with
    # itself. So a fixture standing in for a correct build has to agree with the pins too.
    tensorrt_version = f'{_pin("__tensorrt_version__")}.99'
    cuda_runtime_version = f'{_pin("__cuda_version__")}.131'
    cuda_major = _pin("__cuda_version__").split(".")[0]

    # ExecuTorch belongs here with the others. The checker reads each of these through
    # importlib.metadata, and the subprocess below runs with this directory ahead of site-packages,
    # so a synthetic distribution here is the version it sees. Leaving ExecuTorch out made it read
    # whatever the machine happened to have, which is why this group used to skip everywhere except
    # an environment matching the pin, and why a change to the checker could reach CI with a green
    # local run behind it. The label is part of it because the checker compares the whole version.
    installed_executorch = f"{pin}+cu132"
    if case == "built_against_a_cpu_executorch":
        installed_executorch = f"{pin}+cpu"
    elif case == "built_against_a_cpu_executorch_whose_version_py_says_cuda":
        installed_executorch = f"{pin}+cpu"
        (tmp_path / "executorch").mkdir()
        (tmp_path / "executorch/version.py").write_text(
            f'__version__ = "{pin}+cu132"\n'
        )
    elif case == "built_against_a_cuda12_executorch":
        installed_executorch = f"{pin}+cu126"
    elif "_built_against_unlabelled_" in case:
        installed_executorch = pin
        (tmp_path / "executorch").mkdir()
        built_as = {"cpu": f"{pin}+cpu", "bare": pin, "mismatched": "0.0.1+cu132"}.get(
            case.split("_")[-2], f"{pin}+cu132"
        )
        # The shape of the real file, where __version__ is not on the first line.
        (tmp_path / "executorch/version.py").write_text(
            "from typing import Optional\n"
            '__all__ = ["__version__", "git_version"]\n'
            f'__version__ = "{built_as}"\n'
        )
    dependencies = {
        "executorch": installed_executorch,
        "tensorrt-cu13": tensorrt_version,
        "nvidia-cuda-runtime": cuda_runtime_version,
    }
    for name, version in dependencies.items():
        info = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )

    package = "torch_tensorrt_executorch_runtime/"
    payload = [package + "lib/libexecutorch_backend_tensorrt.so"]
    # The three the delegate links. PyTorch and Torch-TensorRT are not required by the wheel any more,
    # so a fixture that lists them is testing a shape the build cannot produce.
    requires = [
        f"executorch=={installed_executorch}",
        "torch",
        f"tensorrt-cu13=={tensorrt_version}",
        f"nvidia-cuda-runtime=={cuda_runtime_version}",
    ]
    purelib, tag, arch = "false", "manylinux_2_28_x86_64", "x86_64"
    elf_machine = None

    if case in {"aarch64_tag", "well_formed_rtx_aarch64"}:
        tag, arch = "manylinux_2_35_aarch64", "aarch64"
    elif case == "payload_for_the_other_architecture":
        # The tag is a claim about the payload. Nothing read the payload to check it, so a wheel
        # tagged for one architecture could carry a library built for the other and pass.
        tag, arch, elf_machine = "manylinux_2_35_aarch64", "aarch64", "x86_64"
    elif case == "unrepaired_tag":
        tag = "linux_x86_64"
    elif case == "wrong_architecture_floor":
        # A floor the companion does not ship, so the guard has to refuse it.
        tag, arch = "manylinux_2_39_aarch64", "aarch64"
    elif case == "built_against_an_unpinned_tensorrt":
        stale = "9.9.9"
        dependencies["tensorrt-cu13"] = stale
        requires = [
            f"tensorrt-cu13=={stale}" if r.startswith("tensorrt-cu13==") else r
            for r in requires
        ]
        for info in tmp_path.glob("tensorrt_cu13-*.dist-info"):
            shutil.rmtree(info)
        info = tmp_path / f"tensorrt_cu13-{stale}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: tensorrt-cu13\nVersion: {stale}\n"
        )
    elif case == "bundles_a_stowaway":
        payload.append(package + "libnvinfer.so.10")
    elif case == "bundles_the_executorch_runtime":
        payload.append(package + "libexecutorch.so")
    elif case == "bundles_the_executorch_runtime_under_a_non_so_name":
        # The count check only matches names ending in .so or .so.<n>, so an ExecuTorch component
        # shipped under any other name slips past it. Only the forbidden-component list, which
        # matches every name in the archive, catches this, so deleting that list opens a real hole.
        payload.append(package + "executorch/lib/libexecutorch.so.debug")
    elif case == "payload_carries_a_mangled_name":
        # Exactly one object, but under the setuptools-mangled name the build_py redesign exists to
        # prevent. The count check passes on it, so only the exact-name branch can reject it: with
        # that branch gone the wheel ships a delegate pip cannot import under the expected name.
        payload = [
            package + "_executorch_backend_tensorrt.cpython-310-x86_64-linux-gnu.so"
        ]
    elif case == "declares_itself_pure_python":
        purelib = "true"
    elif case == "platform_independent_tag":
        tag = "any"
    elif case == "windows_compound_tag":
        # The whole tag set has to equal the one expected tag, so a compound tag is rejected even
        # though a substring test would accept it for the part that does match.
        tag = "win_amd64.linux_x86_64"
    elif case == "alien_architecture_tag":
        # Same exact comparison, which is what rejects a Linux tag for an architecture this wheel
        # is not built for, rather than only rejecting non-Linux tags.
        tag = "linux_ppc64le"
    elif case == "requires_an_unpinned_executorch":
        requires = [
            f"executorch>={pin}" if r.startswith("executorch==") else r
            for r in requires
        ]
    elif case == "requires_no_executorch":
        requires = [
            "torch",
            f"tensorrt-cu13=={tensorrt_version}",
            f"nvidia-cuda-runtime=={cuda_runtime_version}",
        ]
    elif case == "requires_a_mismatched_executorch_pin":
        # Every requirement present and exactly pinned, but executorch names a different version
        # than the repository. The presence loop is satisfied, so only the pin comparison can
        # reject it: with that branch gone the wheel ships requiring an executorch it was not built
        # against and every other check still passes. The wrong version is derived from the pin
        # rather than written as a literal so the repository-wide "==<digit>" pin scan does not read
        # this fixture as a real, mispinned requirement site.
        wrong_pin = pin.rsplit(".dev", 1)[0] + ".dev20200101"
        requires = [
            f"executorch=={wrong_pin}",
            "torch",
            f"tensorrt-cu13=={tensorrt_version}",
            f"nvidia-cuda-runtime=={cuda_runtime_version}",
        ]
    elif case == "requires_torch_tensorrt":
        # torch present, so the refusal is about the parent project and nothing else.
        # The inverse of what this case once asserted. Requiring the project that builds this
        # wheel makes it depend on its own parent, which no resolver can satisfy in general, so
        # the checker has to refuse the requirement rather than insist on it.
        requires = [
            "torch",
            f"executorch=={installed_executorch}",
            "torch-tensorrt==2.15.0.dev20260824+cu132",
            f"tensorrt-cu13=={tensorrt_version}",
            f"nvidia-cuda-runtime=={cuda_runtime_version}",
        ]
    elif case == "pins_torch":
        # torch is required, but unbounded, because ExecuTorch leaves the choice to whoever
        # installs it. A pin here would take that choice away.
        requires = [
            f"executorch=={installed_executorch}",
            "torch==2.15.0.dev20260824+cu132",
            f"tensorrt-cu13=={tensorrt_version}",
            f"nvidia-cuda-runtime=={cuda_runtime_version}",
        ]
    elif case == "requires_no_tensorrt":
        # setup.py derives tensorrt-cu13 the same way it derives executorch, so a wheel that drops
        # it ships with the dependency missing and every content check above still passes.
        requires = [
            f"executorch=={installed_executorch}",
            "torch",
            "nvidia-cuda-runtime==13.2.0",
        ]
    elif case == "requires_an_unpinned_cuda_runtime":
        # A derived requirement loosened to a range no longer binds the wheel to the version it was
        # built beside, which is the whole reason the metadata is read.
        requires = [
            f"executorch=={installed_executorch}",
            "torch",
            f"tensorrt-cu13=={tensorrt_version}",
            "nvidia-cuda-runtime>=13.2.0",
        ]
    elif case == "requirement_carries_a_local_label":
        # The exact rejection this change's own CI hit: a label binds the wheel to one CUDA train.
        # Carried on the inference library now, since that is the requirement which must stay label
        # free and the one this used to relabel is no longer declared at all.
        requires = [
            r + "+cu130" if r.startswith("tensorrt-cu13==") else r for r in requires
        ]

    wheel_version = "0.1.0+cu132"
    if case.startswith("pypi_release"):
        wheel_version = "0.1.0"
        if case == "pypi_release":
            requires = [
                r.partition("+")[0] if r.startswith("executorch==") else r
                for r in requires
            ]

    object_bytes = _elf_object(elf_machine or arch)
    if case == "truncated_payload":
        # Slicing past the end is not an error and int.from_bytes accepts a short slice, so the
        # machine word read out of nineteen bytes still matched and the object passed.
        object_bytes = object_bytes[:19]

    wheel = (
        tmp_path
        / f"torch_tensorrt_executorch_runtime-{wheel_version}-py3-none-{tag}.whl"
    )
    with WheelFile(wheel, "w") as archive:
        for name in payload:
            archive.writestr(name, object_bytes)
        # The CMake package a C++ consumer links through. Present in every case except the one that
        # deliberately drops it, so the other cases fail for their own reason rather than this one.
        if case != "ships_no_cmake_package":
            for cmake_name in (
                "executorch_backend_tensorrt-config.cmake",
                "executorch_backend_tensorrt-config-version.cmake",
            ):
                archive.writestr(
                    f"{package}lib/cmake/executorch_backend_tensorrt/{cmake_name}",
                    "# stub\n",
                )
        info = f"torch_tensorrt_executorch_runtime-{wheel_version}.dist-info"
        metadata_tag = "any" if case == "wheel_tag_mismatch" else tag
        archive.writestr(
            f"{info}/WHEEL",
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: {purelib}\nTag: py3-none-{metadata_tag}\n",
        )
        if case != "no_metadata_at_all":
            archive.writestr(
                f"{info}/METADATA",
                "Metadata-Version: 2.1\nName: torch-tensorrt-executorch-runtime\n"
                + f"Version: {wheel_version}\n"
                + "".join(f"Requires-Dist: {r}\n" for r in requires),
            )

    if case in {
        "well_formed_rtx",
        "well_formed_rtx_aarch64",
        "rtx_with_standard_dependency",
    }:
        import zipfile

        rtx_version = _pin("__tensorrt_rtx_version__")
        info = tmp_path / f"tensorrt_rtx_cu13-{rtx_version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: tensorrt-rtx-cu13\nVersion: {rtx_version}\n"
        )
        rtx_wheel = wheel.with_name(
            wheel.name.replace("executorch_runtime", "executorch_rtx_runtime")
        )
        with zipfile.ZipFile(wheel) as source, WheelFile(rtx_wheel, "w") as destination:
            for filename in source.namelist():
                if filename.endswith("/RECORD"):
                    continue
                data = source.read(filename)
                if filename.endswith("/METADATA"):
                    text = data.decode().replace(
                        "torch-tensorrt-executorch-runtime",
                        "torch-tensorrt-executorch-rtx-runtime",
                    )
                    if case in {"well_formed_rtx", "well_formed_rtx_aarch64"}:
                        text = re.sub(
                            r"tensorrt-cu13==[^\n]+",
                            f"tensorrt-rtx-cu13=={rtx_version}",
                            text,
                        )
                    data = text.encode()
                filename = filename.replace(
                    "torch_tensorrt_executorch_runtime",
                    "torch_tensorrt_executorch_rtx_runtime",
                )
                filename = filename.replace(
                    "executorch_backend_tensorrt", "executorch_backend_tensorrt_rtx"
                )
                destination.writestr(filename, data)
        wheel = rtx_wheel

    completed = subprocess.run(
        [sys.executable, str(checker), str(wheel), "--architecture", arch],
        cwd=_REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    accepted = completed.returncode == 0
    assert accepted is should_pass, (
        f"{case}: checker exited {completed.returncode}, expected "
        f"{'acceptance' if should_pass else 'rejection'}\n{completed.stdout}{completed.stderr}"
    )
    # Named branches whose case must reject through that branch and no other. Exit-status alone let
    # a case pass by any route that also rejects: the mangled-name and pin-mismatch payloads each
    # survived their own branch being deleted because an earlier check rejected a sibling payload
    # that also dropped other requirements. Requiring the branch's own message pins each to it.
    expected_messages = {
        "built_against_an_unpinned_tensorrt": "the repository pins __tensorrt_version__",
        "payload_carries_a_mangled_name": (
            "expected torch_tensorrt_executorch_runtime/lib/libexecutorch_backend_tensorrt.so"
        ),
        "ships_no_cmake_package": "the wheel ships no CMake package",
        "requires_an_unpinned_executorch": "the repository pins executorch==",
        "requires_a_mismatched_executorch_pin": "the repository pins executorch==",
        "requires_no_executorch": "the repository pins executorch==",
        "pins_torch": "is required unbounded so the user chooses it",
        "requires_torch_tensorrt": (
            "the wheel requires torch-tensorrt, which the delegate does not link"
        ),
        "requires_no_tensorrt": "the build used tensorrt-cu13==",
        "requires_an_unpinned_cuda_runtime": "the build used nvidia-cuda-runtime==",
        "labelled_wheel_built_against_unlabelled_executorch": "which has no label to require",
        "pypi_release_built_against_unlabelled_cpu_executorch": (
            f"+cpu), which is not a CUDA {cuda_major} build"
        ),
        "pypi_release_built_against_unlabelled_bare_executorch": (
            f"records {pin}), which is not a CUDA {cuda_major} build"
        ),
        "pypi_release_built_against_unlabelled_mismatched_executorch": (
            "version.py records 0.0.1+cu132, another version"
        ),
        "built_against_a_cpu_executorch": f"+cpu, which is not a CUDA {cuda_major} build",
        "built_against_a_cpu_executorch_whose_version_py_says_cuda": (
            f"+cpu, which is not a CUDA {cuda_major} build"
        ),
        "built_against_a_cuda12_executorch": f"+cu126, which is not a CUDA {cuda_major} build",
    }
    expected_message = expected_messages.get(case)
    if expected_message is not None:
        assert expected_message in completed.stderr, (
            f"{case} was rejected, but not through its own branch: expected "
            f"{expected_message!r} in\n{completed.stderr}"
        )


@pytest.mark.unit
def test_the_wheel_checker_rejects_removed_exactness(tmp_path):
    """Removing exact-version enforcement must admit the otherwise valid loose fixture."""
    test_the_wheel_checker_rejects_a_bad_wheel(
        tmp_path, "requires_an_unpinned_executorch", False
    )
    checker = _REPO_ROOT / ".github/scripts/check-executorch-runtime-wheel.py"
    source = checker.read_text()
    clause = '                or str(matched[0].specifier) != f"=={expected_version}"\n'
    assert source.count(clause) == 1
    wheel = next(tmp_path.glob("*.whl"))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; __file__ = sys.argv.pop(1); "
            "exec(compile(sys.argv.pop(1), __file__, 'exec'))",
            str(checker),
            source.replace(clause, ""),
            str(wheel),
            "--architecture",
            "x86_64",
        ],
        cwd=_REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validated " in result.stdout


@pytest.mark.unit
@pytest.mark.parametrize("use_rtx", [False, True], ids=["standard", "rtx"])
@pytest.mark.parametrize("mutation", ["false-condition", "removed", "disabled-step"])
def test_installed_check_rejects_disabled_resolution_guard(
    tmp_path, monkeypatch, mutation, use_rtx
):
    steps = _runtime_build_steps()
    step = next(
        s
        for s in steps
        if s.get("name") == "Check the retagged ExecuTorch runtime wheel"
    )
    guard = 'if grep -E "not found|undefined symbol" <<< "${resolution}"; then'
    assert step["run"].count(guard) == 1
    if mutation == "disabled-step":
        step["if"] = "${{ false }}"
    elif mutation == "false-condition":
        step["run"] = step["run"].replace(guard, "if false; then")
    else:
        start = step["run"].index(guard)
        end = step["run"].index("fi\n", start) + len("fi\n")
        step["run"] = step["run"][:start] + step["run"][end:]
    monkeypatch.setitem(
        test_the_wheel_build_resolves_the_delegate_from_its_installed_location.__globals__,
        "_runtime_build_steps",
        lambda: steps,
    )
    with pytest.raises(AssertionError):
        test_the_wheel_build_resolves_the_delegate_from_its_installed_location(
            tmp_path, "not found", "x86_64", use_rtx
        )


@pytest.mark.unit
@pytest.mark.parametrize("use_rtx", [False, True], ids=["standard", "rtx"])
@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.parametrize(
    "failure", ["", "not found", "undefined symbol", "ldd", "import"]
)
def test_the_wheel_build_resolves_the_delegate_from_its_installed_location(
    tmp_path, failure, arch, use_rtx
):
    """Execute the shared check step with fake tools to verify ordering and failure propagation."""
    step = next(
        step
        for step in _runtime_build_steps()
        if step.get("name") == "Check the retagged ExecuTorch runtime wheel"
    )
    assert step["if"] == "${{ steps.executorch-runtime.outcome == 'success' }}"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    module = (
        "torch_tensorrt_executorch_rtx_runtime"
        if use_rtx
        else "torch_tensorrt_executorch_runtime"
    )
    case = "well_formed_rtx" if use_rtx else "well_formed"
    if arch == "aarch64":
        case = "well_formed_rtx_aarch64" if use_rtx else "aarch64_tag"
    test_the_wheel_checker_rejects_a_bad_wheel(tmp_path, case, True)
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = next(tmp_path.glob(f"{module}-*.whl"))
    wheel.rename(dist / wheel.name)
    checker = tmp_path / ".github/scripts/check-executorch-runtime-wheel.py"
    checker.parent.mkdir(parents=True)
    checker.symlink_to(_REPO_ROOT / ".github/scripts/check-executorch-runtime-wheel.py")
    delegate = (
        tmp_path
        / f"installed/{module}/lib/libexecutorch_backend_tensorrt{'_rtx' if use_rtx else ''}.so"
    )
    env_file = tmp_path / "build-env"
    env_file.write_text("export CONDA_RUN=''\n")
    python = bin_dir / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "from wheel.wheelfile import WheelFile\n"
        "args = sys.argv[1:]\n"
        "delegate = Path(os.environ['DELEGATE'])\n"
        "if args[0] == '.github/scripts/check-executorch-runtime-wheel.py':\n"
        "    subprocess.run([sys.executable, *args], check=True, timeout=15)\n"
        "    event = 'checked'\n"
        "elif args[:4] == ['-m', 'pip', 'install', '--no-deps']:\n"
        "    with WheelFile(args[4]) as wheel: wheel.extractall('installed')\n"
        "    event = 'installed'\n"
        f"elif args == ['-c', 'import {module} as m; print(m._delegate_path())']:\n"
        "    assert os.environ.get('TORCH_TENSORRT_SKIP_DELEGATE_REGISTRATION') == '1'\n"
        "    assert delegate.is_file()\n"
        "    event = 'path'; print(delegate)\n"
        "else:\n"
        f"    assert args == ['-c', 'import {module}']\n"
        "    assert 'LD_LIBRARY_PATH' not in os.environ\n"
        # The prefix, not the whole file. The fixture's payload grew a full header when the checker
        # started reading the machine type, and comparing every byte made this fail for a reason that
        # had nothing to do with what it was checking.
        "    assert delegate.read_bytes().startswith(b'\\x7fELF')\n"
        "    event = 'imported'\n"
        "with open(os.environ['EVENTS'], 'a') as f: f.write(event + '\\n')\n"
        "if event == 'imported' and os.environ['FAILURE'] == 'import': sys.exit(1)\n"
    )
    ldd = bin_dir / "ldd"
    ldd.write_text(
        "#!/bin/bash\nset -eu\n"
        '[[ -z "${LD_LIBRARY_PATH:-}" ]]\n'
        '[[ "$#" == 2 && "$1" == -r && "$2" == "$DELEGATE" && -f "$2" ]]\n'
        'echo resolved >> "$EVENTS"\n'
        'echo "$FAILURE"\n'
        '[[ "$FAILURE" != ldd ]]\n'
    )
    python.chmod(0o755)
    ldd.chmod(0o755)
    events = tmp_path / "events"
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "BUILD_ENV_FILE": str(env_file),
            "ARCH": arch,
            "EVENTS": str(events),
            "FAILURE": failure,
            "DELEGATE": str(delegate),
            "PYTHONPATH": str(tmp_path),
            "LD_LIBRARY_PATH": "/build-only",
            "USE_TRT_RTX": "true" if use_rtx else "false",
        },
        timeout=30,
    )
    (tmp_path / "stdout.log").write_text(result.stdout)
    (tmp_path / "stderr.log").write_text(result.stderr)
    assert (result.returncode == 0) is (failure == ""), result.stdout + result.stderr
    expected = ["checked", "installed", "path", "resolved"]
    if failure in {"", "import"}:
        expected.append("imported")
    assert events.read_text().splitlines() == expected
