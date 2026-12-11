# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU-only command-boundary tests for the shared companion workflows."""

import ast
import importlib
import json
import os
import shutil
import subprocess
import sys
import types
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from wheel.wheelfile import WheelFile

from packaging.requirements import Requirement

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]


def _workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def _run(script, root, env):
    result = subprocess.run(
        [shutil.which("bash"), "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **env},
        text=True,
        capture_output=True,
        timeout=30,
    )
    (root / "stdout.log").write_text(result.stdout)
    (root / "stderr.log").write_text(result.stderr)
    return result


def _assert_test_wheel_dependency(command):
    requirements = [Requirement(arg) for arg in command if arg.startswith("wheel")]
    assert len(requirements) == 1, "ExecuTorch tests require wheel>=0.40"
    assert "0.40.0" in requirements[0].specifier
    assert "0.37.1" not in requirements[0].specifier


def test_junit_collection_skips_are_reportable_without_changing_failures(tmp_path):
    path = tmp_path / "nested/results.xml"
    path.parent.mkdir()
    path.write_text("""<testsuites><testsuite tests="4" failures="1" skipped="3">
      <testcase name="collection"><skipped message="collection skipped"/></testcase>
      <testcase name="skip"><skipped type="pytest.skip" message="no GPU"/></testcase>
      <testcase name="xfail"><skipped type="pytest.xfail" message="known failure"/></testcase>
      <testcase name="failed"><failure message="real failure">traceback</failure></testcase>
    </testsuite></testsuites>""")
    original_failure = ET.tostring(ET.parse(path).find(".//failure"))
    steps = _workflow("linux-test.yml")["jobs"]["test"]["steps"]
    normalization = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Normalize JUnit skips for the pytest reporter"
    )
    step = steps[normalization]
    assert step["working-directory"] == "${{ runner.temp }}"
    assert step["run"].startswith('python -I - "${RUNNER_TEST_RESULTS_DIR}"')

    def normalize():
        result = _run_normalization(step["run"], tmp_path)
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert "Normalized 1 " in normalize()
    root = ET.parse(path)
    assert [node.get("type") for node in root.iter("skipped")] == [
        "pytest.skip",
        "pytest.skip",
        "pytest.xfail",
    ]
    assert ET.tostring(root.find(".//failure")) == original_failure
    assert "Normalized 0 " in normalize()
    reporter = next(
        i for i, step in enumerate(steps) if step.get("name") == "Surface failing tests"
    )
    assert normalization < reporter
    assert steps[normalization]["if"] == "always()"


def _run_normalization(script, results_dir, **env):
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=results_dir,
        env={**os.environ, "RUNNER_TEST_RESULTS_DIR": str(results_dir), **env},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_junit_normalization_does_not_import_checkout_code(tmp_path):
    steps = _workflow("linux-test.yml")["jobs"]["test"]["steps"]
    step = next(
        s
        for s in steps
        if s.get("name") == "Normalize JUnit skips for the pytest reporter"
    )
    # These would run on Python startup or shadow stdlib imports without -I.
    payload = 'raise RuntimeError("untrusted checkout code executed")\n'
    for name in ("sitecustomize.py", "pathlib.py", "xml.py"):
        (tmp_path / name).write_text(payload)
    (tmp_path / "results.xml").write_text(
        "<testsuite><testcase><skipped/></testcase></testsuite>"
    )
    result = _run_normalization(step["run"], tmp_path, PYTHONPATH=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "Normalized 1 " in result.stdout


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_rtx_release_companion_configuration(arch):
    job = _workflow(f"release-linux-{arch}_rtx.yml")["jobs"][
        "release-rtx-wheel-artifacts"
    ]
    assert job["with"]["use-rtx"] is True
    assert job["with"]["build-executorch-runtime"] is True


@pytest.mark.parametrize("lane", ["fast", "full", "nightly"])
def test_rtx_runtime_is_scheduled_in_pr_and_nightly_ci(monkeypatch, lane):
    monkeypatch.syspath_prepend(str(ROOT))
    from tests.ci import runner

    jobs = runner.select(lane=lane, variant="rtx", platform="linux-x86_64")
    suite, variant = next((s, v) for s, v in jobs if s.name == "executorch-rtx")
    args = runner.build_pytest_args(suite, variant)
    assert "executorch/test_rtx_runtime.py" in args
    assert suite.variants == ("rtx",)
    build = _workflow("_test-linux.yml")["jobs"]["build"]["with"]
    assert build["use-rtx"] == "${{ inputs.use-rtx }}"
    assert build["build-executorch-runtime"] == "${{ !inputs.python-only }}"


@pytest.mark.parametrize(
    "wheel_count,preflight_fails", [(0, False), (1, False), (2, False), (1, True)]
)
def test_rtx_ci_installs_companion_and_requires_preflight(
    tmp_path, wheel_count, preflight_fails
):
    script = _workflow("_test-linux.yml")["jobs"]["test"]["with"]["script"]
    script = script.replace("${{ matrix.suite }}", "executorch-rtx").replace(
        "${{ matrix.variant }}", "rtx"
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for index in range(wheel_count):
        (artifacts / f"torch_tensorrt_executorch_rtx_runtime-{index}.whl").touch()
    script = script.replace("/opt/torch-tensorrt-builds", str(artifacts))
    # Execute the workflow's shell, recording its Python invocations at the process boundary.
    calls = tmp_path / "calls.jsonl"
    executable = tmp_path / "python"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"with open({str(calls)!r}, 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:] == ['-']:\n"
        "    source = sys.stdin.read()\n"
        "    assert 'torch.cuda.is_available()' in source\n"
        "    assert 'TensorRTRTXBackend' in source\n"
        "    assert 'import executorch.exir' in source\n"
        "    assert 'import torch_tensorrt_executorch_rtx_runtime' in source\n"
        "    sys.exit(int(os.environ['PREFLIGHT_FAILS']))\n"
    )
    executable.chmod(0o755)
    result = _run(
        script,
        tmp_path,
        {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CU_VERSION": "cu134",
            "PREFLIGHT_FAILS": str(int(preflight_fails)),
        },
    )
    commands = (
        [json.loads(line) for line in calls.read_text().splitlines()]
        if calls.exists()
        else []
    )
    if wheel_count != 1:
        assert result.returncode != 0
        assert not commands
        return
    assert commands[0][-2:] == ["-r", "packaging/executorch_pin.txt"]
    assert commands[1] == [
        "-m",
        "pip",
        "install",
        "--no-deps",
        str(artifacts / "torch_tensorrt_executorch_rtx_runtime-0.whl"),
    ]
    assert commands[2] == ["-"]
    if preflight_fails:
        assert result.returncode != 0
        assert len(commands) == 3
    else:
        assert result.returncode == 0, result.stderr
        assert commands[3] == [
            "-m",
            "tests.ci",
            "run",
            "executorch-rtx",
            "--variant",
            "rtx",
        ]


@pytest.mark.parametrize("cuda", ["cu130", "cu132"])
def test_manifest_suite_provisions_wheel(monkeypatch, cuda):
    monkeypatch.syspath_prepend(str(ROOT))
    from tests.ci import runner

    monkeypatch.setenv("CU_VERSION", cuda)
    commands = runner._setup_commands("executorch")
    command, _ = next((argv, cwd) for argv, cwd in commands if "install" in argv)
    _assert_test_wheel_dependency(command)


@pytest.mark.parametrize("launcher", [["python"], ["uv", "run", "--no-sync", "python"]])
def test_kernel_compatibility_follow_command(monkeypatch, tmp_path, launcher):
    monkeypatch.syspath_prepend(str(ROOT))
    from tests.ci import runner

    monkeypatch.setenv("PYTHON", " ".join(launcher))
    monkeypatch.setenv("RUNNER_TEST_RESULTS_DIR", str(tmp_path))
    calls = []

    def record(argv, *, cwd, **kwargs):
        calls.append((argv, cwd))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", record)
    assert runner.run_suite(runner.by_name("kernels"), "standard") == 0
    command, cwd = calls[-1]
    assert command[: len(launcher)] == launcher
    script, version = command[len(launcher) :]
    script_path = (cwd / script).resolve()
    assert script_path == ROOT / "tests/ci/triton_compat.py"
    assert script_path.is_file()
    assert version == "3.5.0"


@pytest.mark.parametrize(
    "environment,expected",
    [
        (
            {"platform_machine": "aarch64", "sys_platform": "linux"},
            {"tensorrt"},
        ),
        (
            {"platform_machine": "x86_64", "sys_platform": "linux"},
            {"tensorrt-cu13", "tensorrt-cu13-bindings", "tensorrt-cu13-libs"},
        ),
        (
            {"platform_machine": "AMD64", "sys_platform": "win32"},
            {"tensorrt-cu13", "tensorrt-cu13-bindings", "tensorrt-cu13-libs"},
        ),
        (
            # Windows on Arm reports an Arm machine but is not SBSA, and takes the
            # CUDA 13 packages like every other Windows build.
            {"platform_machine": "aarch64", "sys_platform": "win32"},
            {"tensorrt-cu13", "tensorrt-cu13-bindings", "tensorrt-cu13-libs"},
        ),
    ],
)
def test_tensorrt_markers_select_one_package_per_machine(environment, expected):
    """setup.py names every TensorRT package; the markers decide which ones install.

    The names used to be chosen by an `if` on the building machine, which is why a
    uv.lock written on one architecture was stale on the other. Now that the choice
    happens at install time, these markers are what keeps each machine correct.
    """
    source = ast.parse((ROOT / "setup.py").read_text())
    wanted = {"get_tensorrt_requirements", "SBSA_MARKER", "NON_SBSA_MARKER"}
    body = [
        n
        for n in source.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)
        )
    ]
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "<markers>", "exec"), scope)
    requirements = [Requirement(r) for r in scope["get_tensorrt_requirements"]()]
    # Every requirement carries a marker, so none of them installs everywhere.
    assert all(r.marker is not None for r in requirements)
    chosen = {r.name for r in requirements if r.marker.evaluate(dict(environment))}
    assert chosen == expected


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.parametrize("cuda", ["cu130", "cu132"])
@pytest.mark.parametrize("release", [True, False])
def test_shared_build_provisions_tensorrt_metadata(tmp_path, arch, cuda, release):
    """Start with no TensorRT metadata; run the actual build step up to native build."""
    # Use the main wheel's real architecture-specific dependency selector.
    source = ast.parse((ROOT / "setup.py").read_text())
    selector = (
        "get_sbsa_requirements" if arch == "aarch64" else "get_x86_64_requirements"
    )
    # The selector delegates the TensorRT names to a shared helper, and that helper
    # reads the marker constants, so all three have to come across for the real code
    # to run here rather than a copy of it.
    wanted = {selector, "get_tensorrt_requirements", "SBSA_MARKER", "NON_SBSA_MARKER"}
    body = [
        n
        for n in source.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)
        )
    ]
    assert {
        n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in body
    } == wanted
    scope = {
        "IS_DLFW_CI": False,
        "USE_TRT_RTX": False,
        "torch": types.SimpleNamespace(
            version=types.SimpleNamespace(cuda={"cu130": "13.0", "cu132": "13.2"}[cuda])
        ),
    }
    exec(
        compile(ast.Module(body=body, type_ignores=[]), "<requirements>", "exec"),
        scope,
    )
    requirements = scope[selector]([])
    # The metadata now names every TensorRT package and lets markers choose, so filter
    # them the way the build step does: against the machine actually running. The arch
    # parameter drives the step's own inputs, not this selection, because a marker is
    # evaluated where the build happens, and this suite runs on one machine.
    # test_tensorrt_markers_select_one_package_per_machine covers the choice itself.
    expected = [
        r
        for r in requirements
        if Requirement(r).name.startswith("tensorrt")
        and (Requirement(r).marker is None or Requirement(r).marker.evaluate())
    ]
    assert expected

    site = tmp_path / "site"
    site.mkdir()
    dist = tmp_path / "dist"
    dist.mkdir()
    version = (ROOT / "version.txt").read_text().strip().removesuffix("a0")
    name = f"torch_tensorrt-{version}"
    with WheelFile(dist / f"{name}-py3-none-any.whl", "w") as wheel:
        wheel.writestr("torch_tensorrt/lib/libtorchtrt.so", b"native fixture")
        wheel.writestr(
            "torch_tensorrt/__init__.py", "raise AssertionError('compiler imported')\n"
        )
        wheel.writestr(
            f"{name}.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n"
        )
        wheel.writestr(
            f"{name}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: torch-tensorrt\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {r}\n" for r in requirements),
        )
    # Only the package-manager boundary is fake. Metadata lookups and selection run normally.
    # The installed version comes from the requirement the real selector produced, so a
    # TensorRT upgrade does not need editing here.
    lower_bound = next(
        specifier
        for specifier in Requirement(expected[0]).specifier
        if specifier.operator == ">="
    )
    installed_version = lower_bound.version.removesuffix(".0")
    (site / "pip.py").write_text(
        "import importlib.metadata as m, json, os, sys, zipfile\n"
        "from pathlib import Path\n"
        "from packaging.requirements import Requirement\n"
        "site = Path(__file__).parent\n"
        "args = sys.argv[1:]\n"
        f"pinned = {installed_version!r}\n"
        "with open(os.environ['EVENTS'], 'a') as f: f.write(json.dumps(args) + '\\n')\n"
        "if args[0] == 'install':\n"
        "    for arg in args[1:]:\n"
        "        if arg.endswith('.whl'):\n"
        "            with zipfile.ZipFile(arg) as w: w.extractall(site)\n"
        "        elif arg.startswith('tensorrt'):\n"
        "            r = Requirement(arg)\n"
        "            assert r.specifier.contains(pinned), (arg, pinned)\n"
        "            for name in (r.name, 'tensorrt-cu13', 'tensorrt-cu13-bindings', 'tensorrt-cu13-libs'):\n"
        "                info = site / (name.replace('-', '_') + '-' + pinned + '.dist-info')\n"
        "                info.mkdir(exist_ok=True)\n"
        "                (info / 'METADATA').write_text(f'Name: {name}\\nVersion: {pinned}\\n')\n"
        "elif args[0] == 'wheel':\n"
        "    installed = {d.metadata['Name']: d.version for d in m.distributions(path=[site])}\n"
        "    if 'tensorrt-cu13' not in installed: raise m.PackageNotFoundError('tensorrt-cu13')\n"
        "    assert installed['tensorrt-cu13'] == pinned\n"
        "    assert installed['tensorrt-cu13-libs'] == pinned\n"
        "    Path(os.environ['BUILT_VERSION']).write_text(os.environ['TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION'])\n"
        "else: raise AssertionError(args)\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_dir / "python").chmod(0o755)
    (tmp_path / "build-env").write_text("export CONDA_RUN=''\n")
    shutil.copy2(ROOT / "version.txt", tmp_path / "version.txt")
    runtime = tmp_path / "py/torch-tensorrt-executorch-runtime"
    runtime.mkdir(parents=True)
    (runtime / "version.txt").write_text("7.4.1\n")
    scripts = tmp_path / ".github/scripts"
    scripts.mkdir(parents=True)
    # pip reads the pinned requirement from this file, so the sandbox needs the real one: a stub
    # would let a wrong or missing pin pass here.
    packaging = tmp_path / "packaging"
    packaging.mkdir(parents=True)
    shutil.copy2(
        ROOT / "packaging/executorch_pin.txt", packaging / "executorch_pin.txt"
    )
    shutil.copy2(
        ROOT / "packaging/executorch_runtime_version.py",
        packaging / "executorch_runtime_version.py",
    )
    steps = _workflow("build_linux.yml")["jobs"]["build"]["steps"]
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": str(site),
        "BUILD_ENV_FILE": str(tmp_path / "build-env"),
        "BUILD_VERSION": version if release else f"{version}.dev20260911",
        "CU_VERSION": cuda,
        "CHANNEL": "nightly",
        "ARCH": arch,
        "EVENTS": str(tmp_path / "events"),
        "BUILT_VERSION": str(tmp_path / "built-version"),
        "GITHUB_ENV": str(tmp_path / "github-env"),
    }
    # The step that names the companion runs first and hands the version over through GITHUB_ENV,
    # as GitHub Actions does between steps.
    naming = next(
        s for s in steps if s.get("name") == "Name the ExecuTorch runtime companion"
    )
    result = _run(
        naming["run"].replace("${{ inputs.is-release-wheel }}", str(release).lower()),
        tmp_path,
        env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    env.update(
        line.split("=", 1)
        for line in (tmp_path / "github-env").read_text().splitlines()
    )
    step = next(s for s in steps if s.get("id") == "executorch-runtime")
    script = step["run"].replace("${{ inputs.is-release-wheel }}", str(release).lower())
    result = _run(script, tmp_path, env)
    assert result.returncode == 0, result.stdout + result.stderr
    events = [
        json.loads(line) for line in (tmp_path / "events").read_text().splitlines()
    ]
    selected = [
        arg
        for event in events
        if event[0] == "install"
        for arg in event[1:]
        if arg.startswith("tensorrt")
    ]
    assert [Requirement(r) for r in selected] == [Requirement(r) for r in expected]
    assert events[0][:2] == ["install", "--no-deps"]
    wheel_requirements = [
        Requirement(arg)
        for event in events
        if event[0] == "install"
        for arg in event[1:]
        if arg.startswith("wheel")
    ]
    assert len(wheel_requirements) == 1
    assert (
        "0.37.1" not in wheel_requirements[0].specifier
    ), "wheel tags needs wheel>=0.40"
    assert "0.40.0" in wheel_requirements[0].specifier
    assert events[-1] == [
        "wheel",
        "--no-build-isolation",
        "--no-deps",
        "--wheel-dir",
        "dist",
        "py/torch-tensorrt-executorch-runtime",
    ]
    assert (tmp_path / "built-version").read_text() == (
        "7.4.1" if release else f"7.4.1.dev20260911+{cuda}"
    )


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_missing_wheel_tool_minimum_is_detected(tmp_path, monkeypatch, arch):
    workflow = _workflow("build_linux.yml")
    step = next(
        s
        for s in workflow["jobs"]["build"]["steps"]
        if s.get("id") == "executorch-runtime"
    )
    assert step["run"].count('"wheel>=0.40"') == 1
    step["run"] = step["run"].replace('"wheel>=0.40"', "wheel")
    monkeypatch.setitem(globals(), "_workflow", lambda _: workflow)
    with pytest.raises(AssertionError, match="wheel tags needs"):
        test_shared_build_provisions_tensorrt_metadata(tmp_path, arch, "cu132", True)


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_missing_tensorrt_provisioning_is_detected(tmp_path, monkeypatch, arch):
    workflow = _workflow("build_linux.yml")
    step = next(
        s
        for s in workflow["jobs"]["build"]["steps"]
        if s.get("id") == "executorch-runtime"
    )
    command = (
        'subprocess.check_call([sys.executable, "-m", "pip", "install", *tensorrt])'
    )
    assert step["run"].count(command) == 1
    step["run"] = step["run"].replace(command, "pass")
    monkeypatch.setitem(
        test_shared_build_provisions_tensorrt_metadata.__globals__,
        "_workflow",
        lambda _: workflow,
    )
    with pytest.raises(
        AssertionError, match="No package metadata was found for tensorrt-cu13"
    ):
        test_shared_build_provisions_tensorrt_metadata(tmp_path, arch, "cu132", True)


def _device_extra_check() -> str:
    script = _workflow("executorch-test-linux.yml")["jobs"]["test"]["with"]["script"]
    start = script.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    return script[start : script.index("\nPY\n", start)]


@pytest.mark.parametrize("use_rtx", [False, True], ids=["standard", "rtx"])
@pytest.mark.parametrize(
    "channel, executorch, pin, passes",
    [
        # A development ExecuTorch build is only on the nightly index.
        ("nightly", "1.6.0.dev20261014", "built", True),
        ("nightly", "1.6.0.dev20261014", "other", False),
        ("nightly", "1.6.0.dev20261014", None, False),
        ("test", "1.6.0.dev20261014", None, True),
        ("test", "1.6.0.dev20261014", "built", False),
        # An ExecuTorch release is on the test index.
        ("test", "1.6.0", "built", True),
        ("test", "1.6.0", "other", False),
        ("test", "1.6.0", None, False),
        ("nightly", "1.6.0", None, True),
        ("nightly", "1.6.0", "built", False),
    ],
)
def test_the_device_job_checks_the_published_extra(
    tmp_path, channel, executorch, pin, passes, use_rtx
):
    """Run the device job's metadata check against installed wheels with known extras.

    A wheel must require exactly the companion built beside it when its own index also carries
    the ExecuTorch build that companion pins. Anywhere else pip could not meet that requirement,
    and would quietly pick another wheel, so the wheel must not name it. RTX extras remain
    unpinned until the first trusted companion is published.
    """
    compiler_project = "torch-tensorrt-rtx" if use_rtx else "torch-tensorrt"
    companion_project = (
        "torch-tensorrt-executorch-rtx-runtime"
        if use_rtx
        else "torch-tensorrt-executorch-runtime"
    )
    if use_rtx:
        passes = pin is None
    suffix = ".dev20261019" if channel == "nightly" else ""
    companion = f"0.3.0{suffix}+cu132"
    pins = {"built": companion, "other": f"0.3.0{suffix}+cu134"}
    requires = [f"executorch>={executorch},<1.7; extra == 'executorch'"]
    if pin:
        requires.append(f"{companion_project}=={pins[pin]}; extra == 'executorch'")
    for name, version, deps in (
        (compiler_project.replace("-", "_"), f"2.16.0{suffix}+cu132", requires),
        (
            companion_project.replace("-", "_"),
            companion,
            ["torch", f"executorch=={executorch}+cu132"],
        ),
    ):
        info = tmp_path / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {r}\n" for r in deps)
        )
    result = subprocess.run(
        [sys.executable, "-"],
        input=_device_extra_check(),
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CHANNEL": channel,
            "EXECUTORCH_COMPILER_PROJECT": compiler_project,
            "EXECUTORCH_COMPANION_PROJECT": companion_project,
        },
        # "python -" puts the working directory first on sys.path, where a built checkout's own
        # egg-info would shadow the fake metadata.
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert (result.returncode == 0) == passes, result.stderr


_DEVICE_EXPORT = 'python examples/torchtrt_executorch_example/export_device_resident.py \\\n  --model_path="${RUNNER_TEMP}/torchtrt-device-resident.pte"\n'
_DEVICE_RUN = 'python examples/executorch_reference_runner/load_model_device_resident.py \\\n  --model_path="${RUNNER_TEMP}/torchtrt-device-resident.pte" --num_runs=2\n'


def _assert_device_commands(tmp_path, workflow, failure="", use_rtx=False):
    job = workflow["jobs"]["test"]
    assert job.get("if", "success()") in (
        "success()",
        "${{ success() }}",
    ), "the device job must not be conditional"
    assert job["uses"] == "./.github/workflows/linux-test.yml"
    script = job["with"]["script"].replace(
        "${{ inputs.use-rtx && '1' || '0' }}", "1" if use_rtx else "0"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    runner = tmp_path / "runner"
    (runner / "bin").mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    companion = (
        "torch_tensorrt_executorch_rtx_runtime"
        if use_rtx
        else "torch_tensorrt_executorch_runtime"
    )
    compiler = "torch-tensorrt-rtx" if use_rtx else "torch-tensorrt"
    (artifacts / f"{companion}-fixture.whl").touch()
    helpers = tmp_path / "tests/py/utils/ci_helpers.sh"
    helpers.parent.mkdir(parents=True)
    helpers.write_text("trt_tier_executorch() { :; }\n")
    # Copy the real requirement files rather than stubs, so a wrong or missing pin fails here
    # instead of being mocked away. This script installs both the exact pin and the range.
    packaging = tmp_path / "packaging"
    packaging.mkdir(parents=True)
    for name in ("executorch_pin.txt", "executorch_range.txt"):
        shutil.copy2(ROOT / "packaging" / name, packaging / name)
    dispatcher = bin_dir / "dispatch"
    dispatcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "tool, args = Path(sys.argv[0]).name, sys.argv[1:]\n"
        "with open(os.environ['EVENTS'], 'a') as f: f.write(json.dumps([tool, *args]) + '\\n')\n"
        "if tool == 'python':\n"
        "    if args[:2] == ['-m', 'pip']: pass\n"
        "    elif args[:2] == ['-m', 'venv']:\n"
        "        p = Path(args[2]) / 'bin/python'; p.parent.mkdir(parents=True); p.symlink_to(os.environ['DISPATCH'])\n"
        "    elif args[:4] == ['-u', '-X', 'faulthandler', '-c']: pass\n"
        # The extra check reads installed metadata from a script on stdin.
        "    elif args == ['-']: sys.stdin.read()\n"
        # The step that builds the module consumer asks python where the two packages put their
        # CMake files. Answer with a directory that exists, so the configure step it feeds is
        # given something plausible rather than an empty string.
        "    elif args[0] == '-c': print(os.environ['RUNNER_TEMP'])\n"
        "    elif args[0].startswith('examples/'):\n"
        "        model = Path(next(a.split('=', 1)[1] for a in args if a.startswith('--model_path=')))\n"
        "        if Path(args[0]).name.startswith('export_'): model.write_text('exported')\n"
        "        else: assert model.read_text() == 'exported'\n"
        "        if os.environ['FAILURE'] and os.environ['FAILURE'] == Path(args[0]).name: sys.exit(17)\n"
        "    else: raise AssertionError(args)\n"
        # cmake configures and builds the module consumer. Neither call needs to do anything here:
        # what this test checks is that the step runs in the right order and propagates a failure.
        "elif tool == 'cmake':\n"
        "    if os.environ['FAILURE'] == 'cmake': sys.exit(17)\n"
        # The build call has to leave the binary the next command runs, or the step fails on a
        # missing file rather than on whatever this case is actually about.
        "    if args[0] == '--build':\n"
        "        exe = Path(args[1]) / 'executorch_module_consumer'\n"
        "        exe.parent.mkdir(parents=True, exist_ok=True)\n"
        "        exe.symlink_to(os.environ['DISPATCH'])\n"
        "elif tool == 'nproc': print('2')\n"
        "elif tool == 'executorch_module_consumer':\n"
        "    if os.environ['FAILURE'] == 'module_consumer': sys.exit(17)\n"
        "elif tool == 'bazel':\n"
        "    if args[0] == 'info': print(os.environ['RUNNER_TEMP'])\n"
        "    elif args[0] == 'query': print(os.environ['RUNNER_TEMP'] + '/executorch/CMakeLists.txt:1:1')\n"
        "    else: assert args[0] in ('build', 'test')\n"
        "elif tool == 'curl': pass\n"
        "elif tool == 'find': print(os.environ['RUNNER_TEMP'] + '/libs')\n"
        "elif tool == 'verify-executorch-reference-runner.sh':\n"
        # Its coalesced model arrives as --coalesced=<path>, so strip the flag before
        # reading. The rest are bare paths.
        "    assert all(Path(a.split('=', 1)[-1]).read_text() == 'exported' for a in args)\n"
        "else: raise AssertionError((tool, args))\n"
    )
    dispatcher.chmod(0o755)
    for tool in ("python", "bazel", "curl", "find", "cmake", "nproc"):
        (bin_dir / tool).symlink_to(dispatcher)
    (runner / "bin/bazel").symlink_to(dispatcher)
    for tool in ("mkdir", "chmod", "sort", "head", "dirname"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    reference = tmp_path / ".github/scripts/verify-executorch-reference-runner.sh"
    reference.parent.mkdir(parents=True)
    reference.symlink_to(dispatcher)
    result = _run(
        script.replace("/opt/torch-tensorrt-builds", str(artifacts)),
        tmp_path,
        {
            "PATH": str(bin_dir),
            "RUNNER_TEMP": str(runner),
            "CU_VERSION": "cu132",
            "EVENTS": str(tmp_path / "events"),
            "DISPATCH": str(dispatcher),
            "FAILURE": failure,
        },
    )
    events = [
        json.loads(line) for line in (tmp_path / "events").read_text().splitlines()
    ]
    setup = next(
        event for event in events if event[:4] == ["python", "-m", "pip", "install"]
    )
    _assert_test_wheel_dependency(setup)
    # The published extra is checked against the wheels just built: its metadata, then a resolve
    # pinned to the built version so a fallback to an older torch-tensorrt cannot pass.
    assert ["python", "-"] in events
    resolve = [e for e in events if "--dry-run" in e]
    assert len(resolve) == 1, resolve
    assert resolve[0][-1] == f"{compiler}[executorch]=={runner}", resolve
    wheel_installs = [
        e for e in events if e[:5] == ["python", "-m", "pip", "install", "--no-deps"]
    ]
    assert any(
        e[-1] == str(artifacts / f"{companion}-fixture.whl") for e in wheel_installs
    )
    native = [e for e in events if e[:2] in (["bazel", "build"], ["bazel", "test"])]
    assert len(native) == (1 if failure else 2)
    assert all(("--config=rtx" in e) == use_rtx for e in native)
    configures = [e for e in events if e[:2] == ["cmake", "-S"]]
    if not failure:
        assert len(configures) == 1
        assert (
            f"-DTORCH_TENSORRT_EXECUTORCH_USE_RTX={'ON' if use_rtx else 'OFF'}"
            in configures[0]
        )
    # The companion pins a development ExecuTorch from the nightly index or a release from the
    # test one, so the resolve needs both to meet the extra on either kind of branch.
    for channel in ("nightly", "test"):
        assert (
            f"https://download.pytorch.org/whl/{channel}/cu132" in resolve[0]
        ), resolve
    examples = [
        event[1:]
        for event in events
        if event[0] == "python" and event[1].startswith("examples/")
    ]
    assert (
        examples
        == [
            [
                "examples/torchtrt_executorch_example/export_static_shape.py",
                f"--model_path={runner}/torchtrt-python.pte",
            ],
            [
                "examples/torchtrt_executorch_example/export_kv_cache_decode.py",
                f"--model_path={runner}/torchtrt-kv-cache-decode.pte",
            ],
            [
                "examples/torchtrt_executorch_example/export_kv_cache_decode.py",
                f"--model_path={runner}/torchtrt-kv-cache-decode-zero-copy.pte",
                "--zero_copy",
            ],
            [
                "examples/torchtrt_executorch_example/export_coalesced.py",
                f"--model_path={runner}/torchtrt-coalesced.pte",
            ],
            [
                "examples/torchtrt_executorch_example/export_device_resident.py",
                f"--model_path={runner}/torchtrt-device-resident.pte",
            ],
            [
                "examples/executorch_reference_runner/load_model.py",
                f"--model_path={runner}/torchtrt-python.pte",
                "--num_runs=1",
            ],
            [
                "examples/executorch_reference_runner/load_model_device_resident.py",
                f"--model_path={runner}/torchtrt-device-resident.pte",
                "--num_runs=2",
            ],
        ][: 5 if failure == "export_device_resident.py" else 7]
    ), (
        result.stdout + result.stderr
    )
    reference_calls = [e[1:] for e in events if e[0] == reference.name]
    assert reference_calls == (
        []
        if failure == "export_device_resident.py"
        else [
            [
                str(runner / "torchtrt-python.pte"),
                f"--coalesced={runner / 'torchtrt-coalesced.pte'}",
                str(runner / "torchtrt-kv-cache-decode.pte"),
                str(runner / "torchtrt-kv-cache-decode-zero-copy.pte"),
            ]
        ]
    )
    assert result.returncode == (17 if failure else 0), result.stdout + result.stderr


@pytest.mark.parametrize(
    "failure", ["", "export_device_resident.py", "load_model_device_resident.py"]
)
@pytest.mark.parametrize("use_rtx", [False, True])
def test_device_commands_execute_and_propagate_failure(tmp_path, failure, use_rtx):
    _assert_device_commands(
        tmp_path, _workflow("executorch-test-linux.yml"), failure, use_rtx
    )


@pytest.mark.parametrize(
    "command", [_DEVICE_EXPORT, _DEVICE_RUN], ids=["export", "run"]
)
@pytest.mark.parametrize("mutation", ["commented", "disabled", "removed"])
def test_device_command_removal_is_detected(tmp_path, command, mutation):
    workflow = _workflow("executorch-test-linux.yml")
    script = workflow["jobs"]["test"]["with"]["script"]
    assert script.count(command) == 1
    replacement = {
        "commented": "".join("# " + line for line in command.splitlines(keepends=True)),
        "disabled": "if false; then\n" + command + "fi\n",
        "removed": "",
    }[mutation]
    workflow["jobs"]["test"]["with"]["script"] = script.replace(command, replacement)
    with pytest.raises(AssertionError):
        _assert_device_commands(tmp_path, workflow)


@pytest.mark.parametrize("entrypoint", ["manifest", "workflow"])
def test_missing_test_wheel_dependency_is_detected(tmp_path, monkeypatch, entrypoint):
    if entrypoint == "manifest":
        monkeypatch.syspath_prepend(str(ROOT))
        from tests.ci import runner

        setup = runner._setup_commands
        declared = setup("executorch")
        stripped = [
            ([arg for arg in argv if not arg.startswith("wheel")], cwd)
            for argv, cwd in declared
        ]
        # Removing it has to change something, or this passes on a tree that never declared it.
        assert stripped != declared, "no wheel pin to strip, so this proves nothing"
        monkeypatch.setattr(
            runner,
            "_setup_commands",
            lambda step: [
                ([arg for arg in argv if not arg.startswith("wheel")], cwd)
                for argv, cwd in setup(step)
            ],
        )
        with pytest.raises(AssertionError, match="ExecuTorch tests require wheel"):
            test_manifest_suite_provisions_wheel(monkeypatch, "cu132")
    else:
        workflow = _workflow("executorch-test-linux.yml")
        script = workflow["jobs"]["test"]["with"]["script"]
        assert script.count('"wheel>=0.40"') == 1
        workflow["jobs"]["test"]["with"]["script"] = script.replace('"wheel>=0.40"', "")
        with pytest.raises(AssertionError, match="ExecuTorch tests require wheel"):
            _assert_device_commands(tmp_path, workflow)


def test_disabled_device_job_is_detected(tmp_path):
    workflow = _workflow("executorch-test-linux.yml")
    workflow["jobs"]["test"]["if"] = "${{ false }}"
    with pytest.raises(AssertionError, match="must not be conditional"):
        _assert_device_commands(tmp_path, workflow)


@pytest.mark.unit
def test_the_delegate_lane_narrows_the_matrix_to_cuda_13_rows() -> None:
    """The lane passes --executorch-runtime, and the filter must act on it.

    Nothing else asserted this, so deleting the flag from the workflow, or the branch it gates
    in the filter, left every guard green while the lane silently tested rows whose channel
    carries no ExecuTorch.
    """
    workflow = (ROOT / ".github/workflows/executorch-test-linux.yml").read_text(
        encoding="utf-8"
    )
    # Not a text search: the flag has to reach the filter. Leaving it only inside a comment, which is
    # what commenting the whole invocation out does, passed a search of the file.
    document = yaml.safe_load(workflow)
    invocations = [
        step["run"]
        for job in document["jobs"].values()
        for step in job.get("steps", [])
        if isinstance(step, dict) and "filter-matrix.py" in (step.get("run") or "")
    ]
    assert invocations, "no step runs the matrix filter"
    live = [
        line
        for run in invocations
        for line in run.splitlines()
        if "--executorch-runtime" in line and not line.lstrip().startswith("#")
    ]
    assert live, f"the flag reaches no live command line: {invocations}"

    script = ROOT / ".github/scripts/filter-matrix.py"

    def kept(rows, *flags):
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                *flags,
                "--use-rtx",
                "false",
                "--limit-pr-builds",
                "false",
                "--matrix",
                json.dumps({"include": rows}),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return {row["desired_cuda"] for row in json.loads(result.stdout)["include"]}

    rows = [
        {"desired_cuda": cuda, "python_version": "3.11", "gpu_arch_type": "cuda"}
        for cuda in ("cu126", "cu132", "cu134", "cu135")
    ]
    assert kept(rows, "--executorch-runtime") == {"cu132", "cu134", "cu135"}
    # A row the other rules keep, so only the flag can drop it. Every row those rules keep on x86
    # and on Arm is already CUDA 13, so the assertion above held with the flag's branch deleted and
    # could not see it.
    jetpack = [
        {"desired_cuda": "cu126", "python_version": "3.10", "gpu_arch_type": "cuda"}
    ]
    assert kept(jetpack, "--jetpack", "true") == {"cu126"}
    assert kept(jetpack, "--jetpack", "true", "--executorch-runtime") == set()


@pytest.mark.unit
def test_the_removed_entry_points_still_exist_as_shims() -> None:
    """activate() and get_runtime() were public, so removing them outright breaks callers."""
    package = ROOT / "py/torch-tensorrt-executorch-runtime"
    source = (package / "torch_tensorrt_executorch_runtime/__init__.py").read_text(
        encoding="utf-8"
    )
    assert "def activate(" in source, source
    assert "def get_runtime(" in source, source
    for name in ("activate", "get_runtime", "register"):
        assert f'"{name}"' in source.split("__all__")[-1], name


@pytest.mark.parametrize(
    "raised",
    [
        RuntimeError("no bazel here"),
        OSError("toolchain gone"),
        ValueError("bad config"),
    ],
)
@pytest.mark.unit
def test_a_failed_native_build_cannot_report_success(raised) -> None:
    """During an editable install setuptools routes a customized build_py through its own
    _safely_run, which catches Exception and downgrades it to a warning pip hides, so a failed
    delegate build would leave pip printing that it installed successfully. SystemExit is not an
    Exception, so converting to it is what escapes.

    Driven rather than read: the wrapper is applied to a build that raises, and the result is passed
    through a stand-in for setuptools' catch. A version that re-raised RuntimeError unchanged, which
    is what a missing bazel raises, passed a source check while still being swallowed here.
    """
    source = (ROOT / "py/torch-tensorrt-executorch-runtime/setup.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    build_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BazelBuild"
    )
    run = next(
        node
        for node in build_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    )

    class Fake:
        def _build(self):
            raise raised

    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[run], type_ignores=[]), "<run>", "exec"), namespace)
    # setuptools' own shape: Exception becomes a warning, anything else propagates.
    try:
        namespace["run"](Fake())
    except Exception as error:  # noqa: BLE001
        pytest.fail(f"a {type(raised).__name__} would be swallowed as {error!r}")
    except SystemExit as exit_error:
        assert "ExecuTorch delegate build failed" in str(exit_error), exit_error
    else:
        pytest.fail("the wrapper let a failing build return normally")


@pytest.mark.unit
def test_the_kept_entry_points_actually_warn_and_forward(monkeypatch) -> None:
    """activate() and get_runtime() were public, so they stay as deprecated shims.

    Checking the source for "def activate(" proves only that the text is present: the bodies can be
    emptied, or their warnings removed, and the check still passes. So import the package and call
    them. Registration is skipped through the package's own escape hatch, because the native library
    is not built here, and each shim's own call to register is replaced so the forwarding is visible.
    """
    monkeypatch.setenv("TORCH_TENSORRT_SKIP_DELEGATE_REGISTRATION", "1")
    monkeypatch.syspath_prepend(str(ROOT / "py/torch-tensorrt-executorch-runtime"))
    for name in [
        n for n in sys.modules if n.startswith("torch_tensorrt_executorch_runtime")
    ]:
        monkeypatch.delitem(sys.modules, name)
    delegate = importlib.import_module("torch_tensorrt_executorch_runtime")
    # Recorded, so teardown removes this unregistered copy rather than leaving it for a later test
    # in the same process to import in place of the real package.
    for name in [
        n for n in sys.modules if n.startswith("torch_tensorrt_executorch_runtime")
    ]:
        monkeypatch.setitem(sys.modules, name, sys.modules.pop(name))

    registered = []
    monkeypatch.setattr(delegate, "register", lambda: registered.append("register"))
    for shim in ("activate", "get_runtime"):
        registered.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # The proof that forwarding happened is the registration below, not an exception. Where
            # ExecuTorch is absent the forwarding import raises, and where it is installed the call
            # succeeds, so demanding the raise would make this pass only in an environment without
            # ExecuTorch and fail in one with it. Either outcome is accepted; a shim that registers,
            # warns and forwards nowhere is still caught, because it would not register.
            try:
                getattr(delegate, shim)()
            except ImportError:
                pass
        assert registered == ["register"], f"{shim} did not register: {registered}"
        assert any(
            issubclass(w.category, DeprecationWarning) for w in caught
        ), f"{shim} raised no DeprecationWarning: {[w.category for w in caught]}"


def test_the_shim_test_leaves_no_delegate_module_behind():
    # A module left in sys.modules is what a later test in the same process would import in place
    # of the real package, so run the test above in its own pytest process and check after.
    script = (
        "import sys, pytest\n"
        "sys.modules.pop('torch_tensorrt_executorch_runtime', None)\n"
        "rc = pytest.main(['-q', '-p', 'no:cacheprovider', '--noconftest', '-o', 'addopts=', "
        f"{__file__!r} + '::test_the_kept_entry_points_actually_warn_and_forward'])\n"
        "if rc != 0:\n"
        "    sys.exit(f'the test failed with exit code {rc}')\n"
        "if 'torch_tensorrt_executorch_runtime' in sys.modules:\n"
        "    sys.exit('the test left torch_tensorrt_executorch_runtime in sys.modules')\n"
    )
    # PYTEST_ADDOPTS reaches pytest.main too, and with -n the test runs in a worker process,
    # so this process would never see the module and the check would pass with the leak back.
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.unit
@pytest.mark.parametrize("green_returns_the_wrong_numbers", [False, True])
def test_the_coalesced_program_is_run_on_a_caller_stream(
    tmp_path, green_returns_the_wrong_numbers
) -> None:
    """Nothing exercised the caller stream, which is the path the delegate is built around.

    The delegate takes the stream from the caller and a green context confines it to a slice of the
    machine. Both were reachable only by hand: every automated run used the default stream, so a
    delegate that stopped honouring the caller's stream would have kept passing.

    Searching the script for the flag is not enough. Wrapping the green-context run in `if false`
    leaves every string in place, so a text check stays green while CI stops exercising the caller
    stream. So the script's own coalesced section is executed here, against a stub runner, and the
    stub has to be handed the flag. The wrong-numbers case proves the output is still checked and
    not only the exit status, since that check is the script's own function running for real.
    """
    lines = (
        (ROOT / ".github/scripts/verify-executorch-reference-runner.sh")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    # The script's own output check and its own coalesced section, taken whole rather than
    # paraphrased. The section is the last block in the file.
    check = lines.index("assert_runner_output() {")
    harness = "\n".join(
        lines[check : lines.index("}", check) + 1]
        + lines[lines.index('if [[ -n "${coalesced_model_path}" ]]; then') :]
    )
    calls = tmp_path / "calls"
    stub = tmp_path / "runner"
    stub.write_text(
        "#!/bin/sh\n"
        'echo "$@" >> "$CALLS"\n'
        'echo "planned buffer[0] = 16384 bytes on device_type 1"\n'
        'echo "output[0] shape=[64,64]"\n'
        'if [ -n "$WRONG_GREEN" ] && echo "$@" | grep -q green_context; then\n'
        '  echo "first 3 values: 9.0000 9.0000 9.0000"\n'
        "else\n"
        '  echo "first 3 values: 0.5000 0.5000 0.5000"\n'
        "fi\n"
    )
    stub.chmod(0o755)
    model = tmp_path / "coalesced.pte"
    model.write_bytes(b"pte")
    (tmp_path / "coalesced.pte.expected").write_text("[64,64]\n0.5000\n")
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            "CALLS": str(calls),
            "WRONG_GREEN": "1" if green_returns_the_wrong_numbers else "",
            "runner_path": str(stub),
            "verify_root": str(work),
            "coalesced_model_path": str(model),
        },
        capture_output=True,
        text=True,
    )
    invocations = (
        calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    )
    green = [call for call in invocations if "--green_context_sms=" in call]
    assert green, f"the runner was never given a green context: {invocations}"
    assert (
        work / "coalesced_green_context.log"
    ).exists(), f"the green-context run produced no log: {list(work.iterdir())}"
    if green_returns_the_wrong_numbers:
        assert result.returncode != 0, result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr


def test_both_runtime_jobs_are_required_and_select_matching_artifacts():
    jobs = _workflow("ci-linux-x86_64.yml")["jobs"]
    for name, channel in (
        ("executorch-runtime-test", "standard"),
        ("executorch-rtx-runtime-test", "rtx"),
    ):
        job = jobs[name]
        assert channel in job["needs"]
        assert f"needs.{channel}.result != 'cancelled'" in job["if"]
        assert job["uses"] == "./.github/workflows/executorch-test-linux.yml"
        assert job["with"].get("use-rtx", False) == (channel == "rtx")
        assert name in jobs["gate"]["needs"]
        assert name in jobs["report"]["needs"]
    assert (
        _workflow("executorch-test-linux.yml")["jobs"]["test"]["with"]["use-rtx"]
        == "${{ inputs.use-rtx }}"
    )
