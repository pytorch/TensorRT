# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check exact build pins, compatible authoring ranges and installed-wheel provenance.

Discover requirements independently of the writer, and require known sites to remain present.
"""

import ast
import builtins
import importlib.abc
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import yaml

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[4]
# Same path, but never monkeypatched: some tests repoint REPO_ROOT at a temp tree and still
# need to read the project's own declared values.
_PROJECT_ROOT = REPO_ROOT
VERSIONS = REPO_ROOT / "dev_dep_versions.yml"

# Discovery in mixed source/prose; packaging validates the matched requirement.
_CLAUSE = r"(?:===|==|>=|<=|~=|!=|<|>)\s*[0-9][0-9A-Za-z.!+*_-]*"
_MARKER_VALUE = r"""(?:[a-z_]+|"[^"\n]*"|'[^'\n]*')"""
_MARKER_ATOM = rf"(?:\([ \t]*)*{_MARKER_VALUE}[ \t]*(?:===|==|>=|<=|~=|!=|<|>|not[ \t]+in|in)[ \t]*{_MARKER_VALUE}(?:[ \t]*\))*"
REQUIREMENT = re.compile(
    r"(?<![0-9A-Za-z._-])executorch(?:\[[A-Za-z0-9_., -]+\])?\s*"
    rf"(?:@\s*[^\s\"'`]+|{_CLAUSE}(?:\s*,\s*{_CLAUSE})*)"
    rf"(?:\s*;\s*{_MARKER_ATOM}(?:\s+(?:and|or)\s+{_MARKER_ATOM})*)?",
    re.IGNORECASE,
)


def _requirement_disagrees(actual: str, expected: str, version: str) -> str:
    """Why ``actual`` is not the pinned requirement, or an empty string if it is.

    Compares parsed specifier sets rather than matched text. Raw text equality could not see a
    clause the pattern did not capture, and treated whitespace the specification allows as drift.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    try:
        parsed = Requirement(actual)
        wanted = Requirement(expected)
    except InvalidRequirement as error:
        return f"which is not a valid requirement ({error})"
    if canonicalize_name(parsed.name) != canonicalize_name(wanted.name):
        return f"which names {parsed.name}, not {wanted.name}"
    if parsed.url:
        return "direct URLs are not supported pin sites"
    if not parsed.specifier.contains(version, prereleases=True):
        return f"whose specifier excludes the pinned {version}"
    if set(parsed.specifier) != set(wanted.specifier):
        return f"expected {expected}"
    return ""


# The bazel repository puts the commit on its own line, so this one has to run against file
# contents rather than a git grep line.
BAZEL_COMMIT = re.compile(
    r'name\s*=\s*"executorch".*?commit\s*=\s*"([0-9a-f]{40})"', re.DOTALL
)

# Anywhere else the commit appears it is named on the same line, as a shell default or prose.
NAMED_COMMIT = re.compile(
    r"(^|[^0-9A-Za-z._-])executorch[_a-z]*[^0-9a-f]*([0-9a-f]{40})", re.IGNORECASE
)

PAIRING_TEST = "test_the_pinned_commit_is_the_pinned_wheels_own_source"
# A requirement takes the install-time range only when a comment carrying this exact token sits
# above it, so a site that reproduces a user's workflow can stay installable across a patch
# release. An explicit opt-out token rather than prose: "verify the end user's workflow" is a
# sentence someone can paste above a requirement without meaning to license a range there.
USER_WORKFLOW_MARKER = "pin-check: range-ok"

# Windows installs only the main wheel, without the Linux companion or authoring extra.
NO_NIGHTLY_MARKER = "pin-check: no-nightly"

# Minimum live pin sites, independent of the writer: a removed version no longer matches
# discovery. Additional documentation matches cannot replace these required sites.
_EXPECTED_REQUIREMENT_SITES = {
    # The workflows read the version from these files rather than naming it: the exact pin, and
    # the user-facing range whose lower bound is the pin.
    "packaging/executorch_pin.txt": 1,
    "packaging/executorch_range.txt": 1,
    "MODULE.bazel": 1,
    "docker/MODULE.bazel.docker": 1,
    "docker/MODULE.bazel.ngc": 1,
    "justfile": 1,
    # Require the fenced install command; prose cannot replace it.
    "py/torch-tensorrt-executorch-runtime/README.md": 1,
    "py/torch-tensorrt-executorch-runtime/pyproject.toml": 1,
    "toolchains/ci_workspaces/MODULE.bazel.tmpl": 1,
}

# Minimum source-commit sites, including the reference runner's shell default.
_EXPECTED_COMMIT_SITES = {
    "MODULE.bazel": 1,
    "docker/MODULE.bazel.docker": 1,
    "docker/MODULE.bazel.ngc": 1,
    "toolchains/ci_workspaces/MODULE.bazel.tmpl": 1,
    "examples/executorch_reference_runner/README.md": 1,
}


def _assert_every_site_present(
    seen: "Counter[str]", expected: dict[str, int], what: str
) -> None:
    """Require every expected file to still carry at least its expected number of sites.

    A site that drops its version or commit stops matching the search rather than reporting a
    mismatch, so counting is the only way to notice it left.
    """
    short = {
        path: (count, seen.get(path, 0))
        for path, count in expected.items()
        if seen.get(path, 0) < count
    }
    unexpected = sorted(set(seen) - set(expected))
    assert not short and not unexpected, (
        f"the set of sites {what} changed.\n"
        + "".join(
            f"  {path} carries {actual} of {want} expected sites\n"
            for path, (want, actual) in sorted(short.items())
        )
        + "".join(f"  {path} is new and unaccounted for\n" for path in unexpected)
        + "A site that lost its pin does not appear in the search at all, so look for one that "
        "now names a bare reference before updating the expected counts."
    )


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0 or (
        arguments[0] == "grep" and result.returncode == 1
    ), result.stderr
    return result.stdout


def _tracked_files() -> list[str]:
    return [name for name in _git("ls-files", "-z").split("\0") if name]


def _is_source_test(name: str) -> bool:
    return (
        name.startswith("tests/")
        and Path(name).name.startswith("test_")
        and name.endswith(".py")
    )


def _versions() -> dict:
    values = yaml.safe_load(VERSIONS.read_text(encoding="utf-8"))
    assert isinstance(values, dict), "version source must be a YAML mapping"
    return values


def _has_marker_above(path: str, number: int, marker: str) -> bool:
    """Whether a comment carrying ``marker`` sits directly above line ``number``.

    Scans upward past blank and comment lines; the first line of real content stops the scan, so
    the marker cannot leak from an unrelated command far above onto this one.
    """
    lines = (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
    for line in reversed(lines[: number - 1]):
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            return False
        if marker in stripped:
            return True
    return False


def _wants_range(path: str, number: int) -> bool:
    # Only a comment carrying the token licenses a range; the first line of real content stops the
    # scan, so the opt-out cannot leak onto an unrelated requirement further down.
    return _has_marker_above(path, number, USER_WORKFLOW_MARKER)


def _release_line(version: str) -> tuple[str, str]:
    """Read the release line shared by final and nightly versions."""
    major, minor = version.split(".")[:2]
    return major, minor


def _expected(path: str, number: int, version: str) -> str:
    if not _wants_range(path, number):
        return f"executorch=={version}"

    major, minor = _release_line(version)
    return f"executorch>={version},<{major}.{int(minor) + 1}"


def _executorch_cuda_major() -> str:
    """The CUDA major the ExecuTorch integration supports.

    Read from ``dev_dep_versions.yml``, which is the repository's own declaration of the CUDA
    it targets and is independent of the guards under test. Deriving it from those guards
    instead would make every assertion below agree with whatever they currently do, so a
    guard that regressed to an older policy would still pass.
    """
    declared = yaml.safe_load(
        (_PROJECT_ROOT / "dev_dep_versions.yml").read_text(encoding="utf-8")
    )["__cuda_version__"]
    return str(declared).split(".")[0]


def _declared_cuda_channel() -> str:
    """The channel name for the CUDA this repository declares, for example ``cu134``."""
    declared = yaml.safe_load(
        (_PROJECT_ROOT / "dev_dep_versions.yml").read_text(encoding="utf-8")
    )["__cuda_version__"]
    major, _, minor = str(declared).partition(".")
    return f"cu{major}{minor}"


def _is_published_nightly_channel(channel: str) -> bool:
    return bool(re.fullmatch(rf"cu{_executorch_cuda_major()}\d+", channel))


# Tracked files with no suffix that still carry install commands. justfile writes the nightly
# ExecuTorch install for local builds, so the printed-install walk has to read it by name.
_EXTENSIONLESS_INSTALL_FILES = frozenset({"justfile"})

# The bazel repositories annotate their pinned commit with the wheel it corresponds to, in a
# comment, because bazel fetches by commit and has no requirement string to carry. Those are the
# only comment sites that count as pins, and the commit beside them is checked separately.
_ANNOTATED_COMMIT_SITES = frozenset(
    {
        "MODULE.bazel",
        "docker/MODULE.bazel.docker",
        "docker/MODULE.bazel.ngc",
        "toolchains/ci_workspaces/MODULE.bazel.tmpl",
    }
)


def _is_commented_out(path: str, text: str) -> bool:
    """Ignore comment-only requirements, except deliberate Bazel commit annotations."""
    if path in _ANNOTATED_COMMIT_SITES:
        return False
    stripped = text.strip()
    # No exemption for prose. Returning False for .md/.rst/.txt defeated the threat named above,
    # because it made a comment count as a pin in exactly the files where install commands live: a
    # README install line gutted to a bare "executorch" passed as long as a decoy "# executorch==<pin>"
    # sat beside it. A "#" inside a fenced shell block is a shell comment, the same as anywhere else.
    return stripped.startswith(("#", "//", "/*", "*"))


def _without_trailing_comment(path: str, text: str) -> str:
    """``text`` up to a trailing ``#`` or ``//`` comment, unless the site annotates its pin there."""
    if path in _ANNOTATED_COMMIT_SITES:
        return text
    for marker in ("#", "//"):
        # A URL scheme contains "//" and is not a comment. Splitting on it truncated any line
        # carrying an index URL, which hid a real pin from the search and reported the site as
        # missing rather than as wrong.
        for candidate in re.finditer(re.escape(marker), text):
            start = candidate.start()
            if marker == "//" and text[max(0, start - 1) : start] == ":":
                continue
            text = text[:start]
            break
    return text


def _pip_command_around(path: str, number: int) -> str:
    """The whole pip invocation containing line ``number``, following backslash continuations.

    A pip command in a workflow is wrapped across lines, so the index flag and the ``-r`` flag
    usually sit on different ones. Reading a single line would miss the index.
    """
    lines = (REPO_ROOT / path).read_text().splitlines()
    start = number - 1
    while start > 0 and lines[start - 1].rstrip().endswith("\\"):
        start -= 1
    end = number - 1
    while end + 1 < len(lines) and lines[end].rstrip().endswith("\\"):
        end += 1
    return "\n".join(lines[start : end + 1])


def _counts_toward_minimum(path: str, number: int) -> bool:
    """Whether a requirement at this line counts toward the per-file minimum.

    In a prose file a requirement in running text is documentation, not a live pin. Gutting the
    fenced install command to a bare ``executorch`` while a sentence below still spelled the pin
    kept the per-file count satisfied and left the command unpinned, so only a requirement inside
    a fenced code block counts for markdown. Every other file counts every live line; the
    reStructuredText sites are guarded by the install-instruction test instead.
    """
    if not path.endswith(".md"):
        return True
    fenced = False
    for current, content in enumerate(
        (REPO_ROOT / path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if current == number:
            return fenced
        if content.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
    return False


def _strip_whole_line_comments(text: str) -> str:
    """Blank out whole-line ``#`` comments, preserving line count so DOTALL spans stay aligned.

    The Bazel commit match walks from ``name = "executorch"`` to the ``commit = "..."`` line with
    DOTALL, so a commit commented out and replaced by a live ``branch = "main"`` still matched the
    commented copy and the build floated to a branch while this test stayed green.
    """
    return "\n".join(
        "" if line.lstrip().startswith("#") else line for line in text.splitlines()
    )


def _resolve_shell_assignment(text: str, variable: str, before: int) -> str | None:
    """The last literal ``VAR=...`` assignment of ``variable`` in ``text`` before offset ``before``.

    An install that channels through ``--extra-index-url "${VAR}"`` proves nothing on its own: the
    value is whatever ``VAR`` was last set to. Repointing that assignment at PyPI, or dropping its
    ``nightly/`` segment, left the install counted as channelled while it resolved nothing. Resolve
    the assignment so the channel is checked where it is actually set. Returns ``None`` when no
    assignment is found, meaning the value comes from the environment and cannot be resolved here.
    """
    assignment = re.compile(
        rf"""^\s*(?:export\s+)?{re.escape(variable)}=["']?([^"'\n]*)""", re.MULTILINE
    )
    resolved = None
    for match in assignment.finditer(text):
        if match.start() >= before:
            break
        resolved = match.group(1)
    return resolved


@pytest.mark.unit
def test_shared_workflows_export_the_row_cuda_channel() -> None:
    for filename, job_name in (
        ("build_linux.yml", "build"),
        ("linux-test.yml", "test"),
    ):
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows" / filename).read_text()
        )
        job = workflow["jobs"][job_name]
        assert job["env"].get("CU_VERSION") == "${{ matrix.desired_cuda }}", filename
        setup = next(
            s
            for s in job["steps"]
            # split off any @ref: these actions are referenced by repo
            # (pytorch/test-infra/...@main), not by a relative path.
            if s.get("uses", "").split("@")[0].endswith("/setup-binary-builds")
        )
        assert setup["with"]["cuda-version"] == "${{ env.CU_VERSION }}", filename
        assert all("CU_VERSION" not in s.get("env", {}) for s in job["steps"]), filename

    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-test-linux.yml").read_text()
    )
    assert workflow["jobs"]["test"]["uses"] == "./.github/workflows/linux-test.yml"


@pytest.mark.parametrize(
    "caller,job",
    [
        ("_test-linux.yml", "build"),
        ("release-linux-x86_64.yml", "release-wheel-artifacts"),
        ("release-linux-aarch64.yml", "release-wheel-artifacts"),
    ],
)
@pytest.mark.unit
def test_runtime_callers_use_the_shared_pinned_build(caller, job):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows" / caller).read_text())
    build = workflow["jobs"][job]
    assert build["uses"] == "./.github/workflows/build_linux.yml"
    assert build["with"]["build-executorch-runtime"] in (
        True,
        "${{ !inputs.python-only }}",
    )
    shared = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/build_linux.yml").read_text()
    )
    steps = {s.get("name"): s for s in shared["jobs"]["build"]["steps"]}
    step = steps["Build the ExecuTorch runtime wheel"]
    naming = steps["Name the ExecuTorch runtime companion"]
    assert naming["if"].startswith("${{ inputs.build-executorch-runtime")
    assert step["if"] == "${{ env.TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION != '' }}"
    # The version arrives through the requirement file, so the pin moves without touching this
    # workflow. Everything else about the install is still asserted here.
    assert "-r packaging/executorch_pin.txt" in step["run"]
    assert "${CONDA_RUN} python -m pip install pyyaml" in step["run"]
    assert "nightly/${CU_VERSION}" in step["run"]
    assert "release-executorch-runtime-wheel-artifacts" not in workflow["jobs"]
    assert not (REPO_ROOT / ".github/workflows/executorch-build-linux.yml").exists()


@pytest.mark.unit
def test_every_requirement_matches_the_pin() -> None:
    version = _versions()["__executorch_version__"]

    wrong = []
    found = 0
    seen: Counter[str] = Counter()
    for line in _git("grep", "-nIi", "executorch").splitlines():
        path, number, text = line.split(":", 2)
        if path == VERSIONS.name or _is_source_test(path) or path.startswith("docs/"):
            continue
        if _is_commented_out(path, text):
            # A comment is not a pin. Counting raw matches meant a site could be gutted to a bare
            # "executorch" while the exact pin lived on in a comment in the same file, keeping the
            # per-file minimum satisfied.
            continue
        expected = _expected(path, int(number), version)
        # A trailing comment is not a pin either. Skipping whole-line comments was not enough: a
        # live install gutted to a bare "executorch" with a decoy "# executorch==<pin>" after it on
        # the same line kept the per-file count satisfied and left the install unpinned. The
        # annotated commit sites write their pin as a whole-line comment, which is handled above,
        # so nothing legitimate is lost here.
        counts = _counts_toward_minimum(path, int(number))
        for actual in REQUIREMENT.findall(_without_trailing_comment(path, text)):
            found += 1
            if counts:
                seen[path] += 1
            reason = _requirement_disagrees(actual, expected, version)
            if reason:
                wrong.append(f"{path}:{number} has {actual}, {reason}")

    assert found, "no ExecuTorch requirement found, so this test is not looking"
    _assert_every_site_present(seen, _EXPECTED_REQUIREMENT_SITES, "pinning ExecuTorch")
    assert not wrong, "\n  ".join(["", *wrong])


def _setup_py_requirement(version: str) -> str:
    # Isolate requirement derivation from setup's dependency discovery and command dispatch.
    derived = {"_executorch_major", "_executorch_minor", "EXECUTORCH_REQUIREMENT"}
    statements = [
        node
        for node in ast.parse((REPO_ROOT / "setup.py").read_text()).body
        if isinstance(node, ast.Assign)
        and derived
        & {
            name.id
            for target in node.targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name)
        }
    ]
    assert statements, "setup.py no longer derives EXECUTORCH_REQUIREMENT"

    namespace: dict = {"__executorch_version__": version}
    exec(compile(ast.Module(statements, []), "setup.py", "exec"), namespace)
    return namespace["EXECUTORCH_REQUIREMENT"]


def _runner_requirement(root: Path) -> str:
    # A subprocess rather than an import, so pointing the runner at another tree cannot
    # leave a reloaded module behind for whatever runs next.
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.ci.runner import _executorch_requirement; "
            "print(_executorch_requirement())",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "TRT_REPO_ROOT": str(root)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.mark.unit
def test_derived_requirements_match_the_pin(monkeypatch) -> None:
    # setup.py and tests/ci/runner.py build their requirement from the pin, so the search
    # above cannot see them. Check the strings they produce instead.
    #
    # They want different shapes. setup.py declares what users may install, so it is a range
    # over the release line. runner.py installs the wheel CI tests the delegate against, and
    # the delegate is compiled from the commit the pin names, so it has to be exact: the
    # nightly channel gains a member every day and a range there silently unpairs the two.
    version = _versions()["__executorch_version__"]
    major, minor = _release_line(version)

    # The integration supports Linux and Windows x86-64; Windows ARM64 is excluded.
    assert _setup_py_requirement(version) == (
        f"executorch>={version},<{major}.{int(minor) + 1}; (platform_system == 'Linux' or (platform_system == 'Windows' and platform_machine == 'AMD64'))"
    )
    assert _runner_requirement(REPO_ROOT) == f"executorch=={version}"

    # The setup invocation must actually install the exact requirement.
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    from ci.runner import _executorch_requirement, _setup_commands

    monkeypatch.delenv("CU_VERSION", raising=False)
    argv = [arg for command, _cwd in _setup_commands("executorch") for arg in command]
    assert argv.count(_executorch_requirement()) == 1, (
        "the executorch setup step does not install the pinned ExecuTorch exactly once: "
        f"{argv}"
    )

    # Read metadata as source to avoid invoking the top-level build.
    setup_tree = ast.parse((REPO_ROOT / "setup.py").read_text(encoding="utf-8"))
    extras = next(
        node.value
        for node in ast.walk(setup_tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "EXTRAS_REQUIRE" for t in node.targets)
    )
    # Require the two documented extras, without constraining unrelated extras.
    published = {"executorch", "all"}
    present = {key.value for key in extras.keys if isinstance(key, ast.Constant)}
    assert published <= present, (
        f"setup.py must publish the {sorted(published)} extras, but EXTRAS_REQUIRE has "
        f"{sorted(present)}. Every documented install command names one of them."
    )
    for key, value in zip(extras.keys, extras.values):
        if getattr(key, "value", None) not in published:
            continue
        named = [
            element.id
            for element in getattr(value, "elts", [])
            if isinstance(element, ast.Name)
        ]
        assert named == ["EXECUTORCH_REQUIREMENT"], (
            f"extra {getattr(key, 'value', key)!r} should name only EXECUTORCH_REQUIREMENT, "
            f"found {named}. Source builds follow the source pin; a published build adds "
            "its companion after this literal."
        )

    # The doc build reads the pin through shell substitution, outside the literal scan.
    workflow = (REPO_ROOT / ".github/workflows/docgen.yml").read_text(encoding="utf-8")
    # A commented-out install is not an active pin site.
    embedded = re.search(
        r'^[ \t]*"executorch==\$\((python3 -c \'[^\']+\')\)"',
        workflow,
        re.MULTILINE,
    )
    assert embedded, (
        ".github/workflows/docgen.yml no longer pins ExecuTorch alongside the extra on a live "
        "line. Without the exact pin, the nightly index resolves "
        "through the range and takes whichever dev build is newest that day."
    )
    # Compare syntax trees without executing workflow-provided code.
    command = shlex.split(embedded.group(1))
    expected = 'import yaml; print(yaml.safe_load(open("dev_dep_versions.yml"))["__executorch_version__"])'
    assert command[:2] == ["python3", "-c"] and len(command) == 3
    assert ast.dump(ast.parse(command[2])) == ast.dump(ast.parse(expected)), command


def _companion_version(build_version: str, cuda: str, release_wheel: bool) -> str:
    """Run the one rule both build workflows use to version the companion."""
    script = runpy.run_path(str(REPO_ROOT / "packaging/executorch_runtime_version.py"))
    return script["companion_version"](build_version, cuda, release_wheel)


def _executorch_cuda_versions() -> list[str]:
    """CUDA versions the pinned ExecuTorch has builds for, such as 13.2 for cu132."""
    script = runpy.run_path(str(REPO_ROOT / "packaging/executorch_runtime_version.py"))
    return [f"{cuda[2:4]}.{cuda[4:]}" for cuda in script["EXECUTORCH_CUDA_VERSIONS"]]


def _published_extras(
    monkeypatch,
    companion,
    release: bool = True,
    channel: str | None = "nightly",
    executorch_version: str | None = None,
    rtx: bool = False,
    cuda: str = "cu132",
) -> dict:
    """Run setup.py's companion requirement block with what the workflow named.

    ``executorch_version`` stands in for the repository's ExecuTorch pin.
    """
    tree = ast.parse((REPO_ROOT / "setup.py").read_text(encoding="utf-8"))
    blocks = [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.If))
        and {"EXECUTORCH_RUNTIME_VERSION", "EXECUTORCH_CHANNEL", "gpu_arch_version"}
        & {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    ]
    assert len(blocks) == 6, "setup.py's companion requirement blocks changed shape"
    monkeypatch.chdir(REPO_ROOT)
    for variable, value in (
        ("CU_VERSION", cuda),
        ("TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION", companion),
        ("TORCH_TENSORRT_EXECUTORCH_RUNTIME_CHANNEL", channel),
    ):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    requirement = _setup_py_requirement(_versions()["__executorch_version__"])
    namespace: dict = {
        "os": os,
        "run_path": runpy.run_path,
        "__executorch_version__": executorch_version
        or _versions()["__executorch_version__"],
        "RELEASE": release,
        "USE_TRT_RTX": rtx,
        "EXECUTORCH_REQUIREMENT": requirement,
        "EXTRAS_REQUIRE": {"executorch": [requirement], "all": [requirement]},
    }
    exec(compile(ast.Module(blocks, []), "setup.py", "exec"), namespace)
    return namespace["EXTRAS_REQUIRE"]


def _companion_requirements(extras: dict) -> list:
    return [
        Requirement(r)
        for name in ("executorch", "all")
        for r in extras[name]
        if Requirement(r).name
        in {
            "torch-tensorrt-executorch-runtime",
            "torch-tensorrt-executorch-rtx-runtime",
        }
    ]


_DEVELOPMENT_PIN = "1.6.0.dev20261009"
_RELEASE_PIN = "1.6.0"


@pytest.mark.unit
@pytest.mark.parametrize("rtx", [False, True], ids=["standard", "rtx"])
@pytest.mark.parametrize(
    "build_version, cuda, release_wheel, channel, pin, required",
    [
        # Nightly wheels pinning a development build: the nightly index carries all three.
        ("2.16.0.dev20261019+cu132", "cu132", False, "nightly", _DEVELOPMENT_PIN, True),
        ("2.16.0.dev20261019+cu134", "cu134", False, "nightly", _DEVELOPMENT_PIN, True),
        # A release candidate pinning an ExecuTorch release: the test index carries all three.
        ("2.16.0+cu132", "cu132", False, "test", _RELEASE_PIN, True),
        ("2.16.0+cu134", "cu134", False, "test", _RELEASE_PIN, True),
        # The pinned ExecuTorch is not on the wheel's index, so the companion cannot install.
        ("2.16.0+cu132", "cu132", False, "test", _DEVELOPMENT_PIN, False),
        ("2.16.0.dev20261019+cu132", "cu132", False, "nightly", _RELEASE_PIN, False),
        # The pinned ExecuTorch has no build for the row, so no companion is named.
        ("2.16.0+cu135", "cu135", False, "test", _RELEASE_PIN, False),
        ("2.16.0+cu136", "cu136", False, "test", _RELEASE_PIN, False),
        # PyPI carries an ExecuTorch release, as the CUDA build for PyTorch's PyPI CUDA version.
        ("2.16.0+cu132", "cu132", True, "pypi", _RELEASE_PIN, True),
        ("2.16.0+cu132", "cu132", True, "pypi", _DEVELOPMENT_PIN, False),
        # A Windows PyPI wheel records no channel: PyPI's Windows ExecuTorch is the CPU build.
        ("2.16.0+cu132", "cu132", True, None, _RELEASE_PIN, False),
    ],
)
def test_published_extras_require_the_companion_built_beside_them(
    monkeypatch, build_version, cuda, release_wheel, channel, pin, required, rtx
):
    """A wheel requires exactly the companion its own job built, CUDA label included, where it can.

    It can where the wheel's own index also carries the ExecuTorch build the companion pins. pip
    answers an extra it cannot meet by quietly installing another torch-tensorrt, so everywhere
    else the extra must not name the companion. Without the label a cu134 wheel accepts a cu132
    companion, so upgrading from the cu132 index to the cu134 one keeps the old companion and the
    ExecuTorch and CUDA runtime it pins.
    """
    main = (REPO_ROOT / "version.txt").read_text().strip().removesuffix("a0")
    build_version = build_version.replace("2.16.0", main)
    companion = _companion_version(build_version, cuda, release_wheel)
    marker = Requirement(
        _setup_py_requirement(_versions()["__executorch_version__"])
    ).marker
    extras = _published_extras(
        monkeypatch, companion, True, channel, pin, rtx=rtx, cuda=cuda
    )
    # Without an ExecuTorch build for the row, pip would take one that is not for it.
    assert bool(extras) == bool(companion), extras
    requirements = _companion_requirements(extras) if extras else []
    # RTX's project must be owned and published before extras can name it.
    assert len(requirements) == (2 if required and not rtx else 0), requirements
    if channel == "pypi":
        # The release checklist keeps the Windows companion off PyPI.
        marker = 'platform_system == "Linux"'
    for requirement in requirements:
        assert str(requirement.specifier) == f"=={companion}"
        assert str(requirement.marker) == str(marker)
        # PyPI holds one companion, so only a labelled one has another CUDA build to refuse.
        if release_wheel:
            continue
        other = "cu134" if cuda == "cu132" else "cu132"
        assert not requirement.specifier.contains(
            companion.replace(cuda, other), prereleases=True
        ), f"{requirement} accepts the {other} companion"


@pytest.mark.unit
@pytest.mark.parametrize(
    "build_version, cuda, release_wheel, expected",
    [
        ("2.16.0.dev20261019+cu132", "cu132", False, ".dev20261019+cu132"),
        ("2.16.0.dev20261019+cu134", "cu134", False, ".dev20261019+cu134"),
        ("2.16.0+cu132", "cu132", False, "+cu132"),
        ("2.16.0+cu132", "cu132", True, ""),
        # The pinned ExecuTorch has no build for this row, so it gets no companion.
        ("2.16.0+cu135", "cu135", False, None),
        ("2.16.0+cu135", "cu135", True, None),
    ],
)
def test_the_companion_takes_the_wheel_s_suffix_and_label(
    build_version, cuda, release_wheel, expected
):
    """The companion keeps its own base version and takes the wheel's suffix and CUDA label."""
    main = (REPO_ROOT / "version.txt").read_text().strip().removesuffix("a0")
    base = (
        (REPO_ROOT / "py/torch-tensorrt-executorch-runtime/version.txt")
        .read_text()
        .strip()
    )
    companion = _companion_version(
        build_version.replace("2.16.0", main), cuda, release_wheel
    )
    assert companion == ("" if expected is None else f"{base}{expected}")


@pytest.mark.unit
def test_source_builds_do_not_require_a_companion(monkeypatch):
    """The lock and editable installs follow the source pins on every row, without a companion."""
    # With this channel and pin, a cu132 release build does require one.
    for cuda in ("cu132", "cu135"):
        extras = _published_extras(
            monkeypatch, f"0.3.0+{cuda}", False, "test", _RELEASE_PIN, cuda=cuda
        )
        assert not _companion_requirements(extras), cuda
    # A release build whose job builds no companion (RTX, Python-only) names none either.
    extras = _published_extras(monkeypatch, None, True, "test", _RELEASE_PIN)
    assert not _companion_requirements(extras)


@pytest.mark.unit
def test_an_unexpected_build_version_is_refused():
    with pytest.raises(ValueError, match="Unexpected torch-tensorrt build version"):
        _companion_version("9.9.9.dev20261019+cu132", "cu132", False)


_NAMING_GATES = {
    "build_linux.yml": "${{ inputs.build-executorch-runtime }}",
    # Windows builds no companion for ARM64, cross-compiled, Python-only, RTX or tarball jobs.
    "build_windows.yml": (
        "${{ inputs.build-executorch-runtime && inputs.architecture == 'x64' && "
        "!inputs.cross-compile && !inputs.python-only && !inputs.use-rtx && "
        "!inputs.is-release-tarball }}"
    ),
}


_BUILD_GATES = {
    "build_linux.yml": "${{ env.TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION != '' }}",
    # Windows release companions also build against ExecuTorch's PyTorch CUDA channel.
    "build_windows.yml": "${{ env.TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION != '' }}",
}


@pytest.mark.unit
@pytest.mark.parametrize(
    "workflow, main_build",
    [
        ("build_linux.yml", "Build the wheel (setup-py)"),
        ("build_windows.yml", "Build the wheel (setup-py) X64"),
    ],
)
def test_the_companion_and_the_requirement_on_it_share_one_version(
    tmp_path, workflow, main_build
):
    """Each build workflow names the companion once, before the main wheel is built.

    The main wheel's requirement and the companion build both read that one variable, so they
    cannot name different versions, and only a job that names a companion builds one. The step
    is run, not read, so a disabled export fails here.
    """
    steps = yaml.safe_load((REPO_ROOT / ".github/workflows" / workflow).read_text())[
        "jobs"
    ]["build"]["steps"]
    names = [s.get("name") for s in steps]
    naming = steps[names.index("Name the ExecuTorch runtime companion")]
    build = steps[names.index("Build the ExecuTorch runtime wheel")]
    assert names.index("Name the ExecuTorch runtime companion") < names.index(
        main_build
    )
    assert names.index(main_build) < names.index("Build the ExecuTorch runtime wheel")
    # The gate decides whether the companion is named and built; setup.py decides whether the
    # extra then requires it.
    assert naming["if"] == _NAMING_GATES[workflow]
    main = (REPO_ROOT / "version.txt").read_text().strip().removesuffix("a0")
    for release_wheel, channel, build_version, cuda in (
        (False, "nightly", f"{main}.dev20261019+cu132", "cu132"),
        (False, "test", f"{main}+cu132", "cu132"),
        (True, "test", main, "cu132"),
        (True, "test", main, "cu135"),
    ):
        recorded = _run_naming_step(
            tmp_path / f"{release_wheel}-{channel}-{cuda}",
            naming["run"],
            release_wheel,
            {"BUILD_VERSION": build_version, "CU_VERSION": cuda, "CHANNEL": channel},
        )
        version = _companion_version(build_version, cuda, release_wheel)
        assert bool(version) == (cuda != "cu135"), version
        expected = {"TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION": version}
        # A release wheel goes to PyPI, whatever PyTorch channel the run is on. PyPI's Windows
        # ExecuTorch is the CPU build, so a Windows release wheel records no channel.
        if not release_wheel:
            expected["TORCH_TENSORRT_EXECUTORCH_RUNTIME_CHANNEL"] = channel
        elif workflow == "build_linux.yml":
            expected["TORCH_TENSORRT_EXECUTORCH_RUNTIME_CHANNEL"] = "pypi"
        assert recorded == expected, (workflow, release_wheel, channel)
    assert build["if"] == _BUILD_GATES[workflow]
    assert "export TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION" not in build["run"]
    assert "version.txt" not in build["run"]


def _run_naming_step(root: Path, script: str, release_wheel: bool, env: dict) -> dict:
    """Run a workflow's naming step in bash and return what it wrote to GITHUB_ENV."""
    packaging = root / "packaging"
    packaging.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "packaging/executorch_runtime_version.py", packaging)
    shutil.copy2(REPO_ROOT / "version.txt", root)
    runtime = root / "py/torch-tensorrt-executorch-runtime"
    runtime.mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "py/torch-tensorrt-executorch-runtime/version.txt", runtime
    )
    (root / "build-env").write_text("export CONDA_RUN=''\n")
    (root / "bin").mkdir()
    (root / "bin/python").symlink_to(sys.executable)
    result = subprocess.run(
        [
            shutil.which("bash"),
            "-c",
            script.replace(
                "${{ inputs.is-release-wheel }}", str(release_wheel).lower()
            ),
        ],
        cwd=root,
        env={
            "PATH": f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "BUILD_ENV_FILE": str(root / "build-env"),
            "GITHUB_ENV": str(root / "github-env"),
            **env,
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("::warning::" in result.stdout) == (env["CU_VERSION"] == "cu135"), result
    return dict(
        line.split("=", 1) for line in (root / "github-env").read_text().splitlines()
    )


_RUNTIME_SETUP_PY = "py/torch-tensorrt-executorch-runtime/setup.py"


@pytest.mark.unit
def test_the_runtime_wheel_pins_the_executorch_build_it_linked(monkeypatch) -> None:
    """The label naming the CUDA build is part of the pin, not noise to strip.

    The delegate links one specific ExecuTorch build. A requirement carrying only the public version
    is satisfied by a processor-only build, or another CUDA build of the same date, so the pin would
    look exact while permitting the pairings it exists to refuse.

    Evaluated without invoking a native build.
    """
    import importlib.metadata
    import runpy
    import types

    import setuptools

    pin = _versions()["__executorch_version__"]
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(cuda="13.2")
    torch.__version__ = "2.15.0.dev20200103+cu132"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv(
        "TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION", "0.1.0.dev20200103+cu132"
    )
    installed = {
        "executorch": f"{pin}+cu132",
        "torch-tensorrt": torch.__version__,
        "tensorrt-cu13": "11.2.1",
        "nvidia-cuda-runtime": "13.2.0",
    }
    original_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: installed[name] if name in installed else original_version(name),
    )
    metadata = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: metadata.update(kwargs))
    runpy.run_path(str(REPO_ROOT / _RUNTIME_SETUP_PY))
    requirements = [
        r for r in metadata["install_requires"] if r.startswith("executorch")
    ]
    assert requirements == [f"executorch=={pin}+cu132"], requirements


def _declared_cuda_versions(name: str) -> set[str]:
    """Read a CUDA version list the matrix filter declares, so a new row does not need editing here."""
    for node in ast.parse(
        (REPO_ROOT / ".github/scripts/filter-matrix.py").read_text(encoding="utf-8")
    ).body:
        target = getattr(node, "target", None) or next(
            iter(getattr(node, "targets", [])), None
        )
        if isinstance(target, ast.Name) and target.id == name:
            return {element.value for element in node.value.elts}
    raise AssertionError(f"filter-matrix.py declares no {name}")


@pytest.mark.unit
def test_matrix_keeps_every_cuda_13_row_the_pin_supports():
    """The Arm matrix must offer the same CUDA 13 rows as x86, since the pin supports both."""
    x86 = _declared_cuda_versions("x86_cuda_versions")
    arm = _declared_cuda_versions("arm_cuda_versions")
    assert arm == {cuda for cuda in x86 if not cuda.startswith("cu12")}


@pytest.mark.unit
@pytest.mark.parametrize("channel", ["cu126", "cu130", "cu132", "cu134", "cpu", "rocm"])
@pytest.mark.parametrize("variable", [False, True])
def test_install_channel_guard_rejects_unsupported_nightly_recipes(
    tmp_path, monkeypatch, channel, variable
):
    url = f"https://download.pytorch.org/whl/nightly/{channel}"
    assignment = f'INDEX="{url}"\n' if variable else ""
    index = '"${INDEX}"' if variable else url
    recipe = tmp_path / "README.md"
    recipe.write_text(
        f"```bash\n{assignment}"
        'python -m pip install --pre "torch-tensorrt[executorch]" '
        f"--extra-index-url {index}\n```\n"
    )
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    if _is_published_nightly_channel(channel):
        test_every_printed_install_instruction_names_the_nightly_channel()
    else:
        with pytest.raises(AssertionError, match=f"nightly/{channel}"):
            test_every_printed_install_instruction_names_the_nightly_channel()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "command", "error"),
    [
        ("docsrc/install.rst", 'pip install "torch-tensorrt[executorch]"', None),
        (
            "README.md",
            'pip install "torch-tensorrt[executorch]"',
            "names no nightly channel",
        ),
        (
            "docsrc/install.rst",
            'pip install --pre "torch-tensorrt[executorch]"',
            "names no nightly channel",
        ),
        (
            "docsrc/install.rst",
            'pip install "torch-tensorrt[executorch]" '
            "--index-url https://download.pytorch.org/whl/nightly/cu132",
            "without --pre",
        ),
    ],
)
def test_only_user_docs_may_print_the_release_install(
    tmp_path, monkeypatch, path, command, error
):
    recipe = tmp_path / path
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text(f".. code-block:: bash\n\n    {command}\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", path], check=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    if error is None:
        test_every_printed_install_instruction_names_the_nightly_channel()
    else:
        with pytest.raises(AssertionError, match=error):
            test_every_printed_install_instruction_names_the_nightly_channel()


@pytest.mark.unit
@pytest.mark.parametrize("variable", [False, True])
def test_install_channel_check_detects_removed_suffix_fix(
    tmp_path, monkeypatch, variable
):
    import inspect

    guard = test_every_printed_install_instruction_names_the_nightly_channel
    source = inspect.getsource(guard)
    fixed = r"nightly(?:/([A-Za-z0-9._-]+))?"
    assert source.count(fixed) == 2
    changed = source.replace(fixed, r"nightly(?:/(cu\d+))?")
    namespace = {**globals(), "REPO_ROOT": tmp_path}
    exec(compile(changed, __file__, "exec"), namespace)
    monkeypatch.setitem(globals(), guard.__name__, namespace[guard.__name__])
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_install_channel_guard_rejects_unsupported_nightly_recipes(
            tmp_path, monkeypatch, "cpu", variable
        )


@pytest.mark.unit
def test_the_runner_follows_the_row_s_cuda_version(monkeypatch) -> None:
    """The runner follows each row; cu130 is only the local default, not the cu132 PR row."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    from ci import runner

    def channels_for(cu_version: str | None) -> list[str]:
        if cu_version is None:
            monkeypatch.delenv("CU_VERSION", raising=False)
        else:
            monkeypatch.setenv("CU_VERSION", cu_version)
        commands = runner._setup_commands("executorch")
        return [
            argument.removeprefix("https://download.pytorch.org/whl/")
            for command, _ in commands
            for argument in command
            if "download.pytorch.org" in argument
        ]

    # A development pin is only on the nightly channel and a release only on the test one.
    assert channels_for("cu132") == ["nightly/cu132", "test/cu132"]
    assert channels_for("cu130") == ["nightly/cu130", "test/cu130"]
    # The repository's own declared CUDA row has to be installable, or CI installs ExecuTorch
    # from a channel that does not match the torch the job was built with.
    declared = _declared_cuda_channel()
    assert channels_for(declared) == [f"nightly/{declared}", f"test/{declared}"]
    # The label keeps pip from taking PyPI's build for another CUDA on a row without its own.
    for row in (declared, "cu135"):
        monkeypatch.setenv("CU_VERSION", row)
        argv = runner._setup_commands("executorch")[0][0]
        assert f"{runner._executorch_requirement()}+{row}" in argv, argv
    # Rows outside CUDA 13 get no PyTorch index. The suite runs only on rows the pinned ExecuTorch
    # has builds for, so reaching one of these means the matrix sent it somewhere the delegate
    # cannot work. run_suite stops there, because PyPI's build of a release is for another CUDA.
    assert channels_for("cu126") == []
    assert channels_for("cu118") == []
    assert channels_for(None) == []
    assert channels_for("") == []


@pytest.mark.unit
def test_the_executorch_setup_step_builds_without_pyyaml_installed(monkeypatch) -> None:
    """The step installs pyyaml, so building its argv must not need pyyaml.

    Reading the pin with yaml made the command that fixes a missing PyYAML impossible to build,
    which fails the run with a traceback before the install it needs can happen.
    """
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    from ci import runner

    class _Blocked(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "yaml" or name.startswith("yaml."):
                raise ModuleNotFoundError("No module named 'yaml'")
            return None

    for module in [name for name in sys.modules if name.split(".")[0] == "yaml"]:
        monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_Blocked(), *sys.meta_path])

    commands = runner._setup_commands("executorch")
    arguments = [argument for command, _ in commands for argument in command]
    assert "pyyaml" in arguments, arguments
    assert any(a.startswith("executorch==") for a in arguments), arguments


@pytest.mark.unit
def test_required_setup_steps_fail_their_suite(monkeypatch) -> None:
    """Failed ExecuTorch and CUDA-tile installs must fail the suite.

    Their tests gate on optional dependencies, so a failed install would report success with the
    thing under test absent. The other steps fail visibly on their own, so a flaky download there
    should not fail a suite that would otherwise report honestly.
    """
    source = (REPO_ROOT / "tests/ci/runner.py").read_text(encoding="utf-8")
    body = source[source.index('    for step in v["setup"]:') :]
    body = body[: body.index('\n    print(f"==>')]
    assert 'if step in {"executorch", "cuda-tile", "cutedsl"}:' in body, body
    assert body.count("return rc") == 1, body
    assert "::warning::setup step" in body, body


@pytest.mark.unit
def test_the_supported_cuda_major_is_declared_once_per_place_that_needs_it():
    """Every declaration of the supported CUDA major must agree with the repository's own.

    Several sites spell it, and none can import the others: the runner and the pin updater both
    execute as plain scripts, and the shared build gate is YAML. Sites that arrive later in the
    stack are checked only where they exist. This is what stops those copies from drifting apart.
    """
    sources = {
        "py/torch_tensorrt/_utils.py": r'^EXECUTORCH_CUDA_MAJOR = "(\d+)"',
        "tests/ci/runner.py": r'^EXECUTORCH_CUDA_MAJOR = "(\d+)"',
        ".github/scripts/filter-matrix.py": r'^EXECUTORCH_CUDA_MAJOR: str = "(\d+)"',
    }
    found = {}
    for name, pattern in sources.items():
        text = (_PROJECT_ROOT / name).read_text(encoding="utf-8")
        match = re.search(pattern, text, re.MULTILINE)
        assert match, f"{name} declares no EXECUTORCH_CUDA_MAJOR"
        found[name] = match.group(1)

    # The companion's setup.py is the one site that still spells the major inline, because it
    # raises at build time and cannot import the matrix filter. A site present on disk that
    # matches no known spelling fails rather than being skipped, since a pattern that quietly
    # matches nothing verifies nothing.
    def _setup_py_major(text: str) -> str | None:
        # The parent lists a branch per supported CUDA and rejects the rest, so the declared
        # major is the highest branch it accepts. The child narrows to one and compares directly.
        if match := re.search(r'split\("\."\)\[0\] != "(\d+)"', text):
            return match.group(1)
        branches = re.findall(
            r'startswith\("(\d+)\."\):\s*\n\s*return "tensorrt-cu\1', text
        )
        return max(branches, key=int) if branches else None

    inline = {"py/torch-tensorrt-executorch-runtime/setup.py": _setup_py_major}
    for name, read_major in inline.items():
        path = _PROJECT_ROOT / name
        if not path.is_file():
            continue
        major = read_major(path.read_text(encoding="utf-8"))
        assert major, f"{name} declares the CUDA major in an unrecognised form"
        found[name] = major
    assert set(found.values()) == {_executorch_cuda_major()}, found


@pytest.mark.unit
@pytest.mark.parametrize(
    "channel", ["cpu", "13.2", "cu126", "cu128", "cu14", "CU132", " cu132"]
)
def test_runner_omits_the_index_for_channels_executorch_does_not_publish(
    monkeypatch, channel
):
    """Anything that is not a CUDA 13 channel gets no index at all.

    run_suite then installs nothing. A malformed value gets the same treatment: it names no
    channel, so there is no channel to add.
    """
    from tests.ci import runner

    monkeypatch.setenv("CU_VERSION", channel)
    commands = runner._setup_commands("executorch")
    arguments = [argument for command, _ in commands for argument in command]
    assert not [a for a in arguments if "download.pytorch.org" in a], arguments
    assert "pyyaml" in arguments, arguments


@pytest.mark.unit
def test_runner_channel_check_detects_removed_validator(monkeypatch):
    import inspect

    from tests.ci import runner

    source = inspect.getsource(runner._setup_commands)
    guard = 'if re.fullmatch(rf"cu{EXECUTORCH_CUDA_MAJOR}\\d+", cuda)'
    changed = source.replace(guard, "if True")
    assert changed != source, f"guard {guard!r} is gone, so this control checks nothing"
    namespace = vars(runner).copy()
    exec(compile(changed, runner.__file__, "exec"), namespace)
    monkeypatch.setattr(runner, "_setup_commands", namespace["_setup_commands"])
    # Without the guard a CUDA 12 row gets a cu126 index, which carries no ExecuTorch build.
    with pytest.raises(AssertionError):
        test_runner_omits_the_index_for_channels_executorch_does_not_publish(
            monkeypatch, "cu126"
        )


_INSTALLED_VERSION = "2.16.0.dev20261019+cu132"


def _utils_namespace(
    fake_cuda: str | None,
    platform: str = "linux",
    machine: str = "x86_64",
    recorded: dict | None = None,
    rtx: bool = False,
) -> dict:
    """Execute the real helpers without importing their torch and TensorRT dependencies.

    ``recorded`` stands in for what the build wrote into _version.py.
    """
    source = (REPO_ROOT / "py/torch_tensorrt/_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {
        "_build_record",
        "_cuda_without_executorch",
        "_executorch_index_options",
        "_executorch_uses_rtx",
        "_executorch_companion_distribution",
        "executorch_install_channel",
        "executorch_install_command",
        "executorch_runtime_install_command",
        "is_platform_supported_for_executorch",
    }
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {f.name for f in functions} == wanted, (
        f"py/torch_tensorrt/_utils.py must define {sorted(wanted)}; "
        f"found {sorted(f.name for f in functions)}"
    )
    # Every build records the ExecuTorch channel; nightly is what a development pin records. A
    # field given as None is left out, as in a version file written before it existed.
    record = {
        "__version__": _INSTALLED_VERSION,
        "__executorch_channel__": "nightly",
        **(recorded or {}),
    }
    record = {name: value for name, value in record.items() if value is not None}

    class _Version:
        cuda = fake_cuda

    # Carry the module's own constants: the helpers reference EXECUTORCH_CUDA_MAJOR, and
    # restating its value here would defeat the point of reading it from one place.
    constants = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and isinstance(node.value, (ast.Constant, ast.Tuple))
    }
    namespace: dict[str, object] = {
        "torch": type("torch", (), {"version": _Version}),
        # Match the platform and architecture consulted by the support helper.
        "sys": types.SimpleNamespace(
            platform=platform,
            modules={
                "torch_tensorrt._features": types.SimpleNamespace(
                    ENABLED_FEATURES=types.SimpleNamespace(tensorrt_rtx=rtx)
                )
            },
        ),
        "platform": types.SimpleNamespace(
            system=lambda: {"linux": "Linux", "win32": "Windows", "darwin": "Darwin"}[
                platform
            ],
            machine=lambda: machine,
        ),
        **constants,
    }
    # The real _build_record imports torch_tensorrt._version. Answer that import with a module
    # holding only the recorded fields, so a missing field exercises the helper's own default.
    version_module = types.SimpleNamespace(**record)

    def _import(name, *args, **kwargs):
        if name == "torch_tensorrt":
            return types.SimpleNamespace(_version=version_module)
        return builtins.__import__(name, *args, **kwargs)

    namespace["__builtins__"] = {**vars(builtins), "__import__": _import}
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, "<utils-extract>", "exec"), namespace)
    return namespace


def _load_utils_channel_helpers(
    fake_cuda: str | None, platform: str = "linux", machine: str = "x86_64"
):
    namespace = _utils_namespace(fake_cuda, platform, machine)
    return (
        namespace["executorch_install_channel"],
        namespace["executorch_install_command"],
    )


@pytest.mark.unit
def test_the_executorch_install_message_names_the_torch_channel() -> None:
    """Install advice follows the supported CUDA channel and does not request an upgrade."""
    channel, command = _load_utils_channel_helpers("13.2")
    assert channel() == "cu132"
    message = command()
    assert "download.pytorch.org/whl/nightly/cu132" in message, message
    # Permit prereleases without requesting replacement of an already suitable installation.
    assert "--pre" in message, message
    assert "--upgrade" not in message, message

    channel_134, command_134 = _load_utils_channel_helpers("13.4")
    assert channel_134() == "cu134"
    assert "nightly/cu134" in command_134()

    # Check each installation error independently, not just one helper call per file.
    for path in (
        "py/torch_tensorrt/_compile.py",
        "py/torch_tensorrt/executorch/__init__.py",
    ):
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
        tree = ast.parse(text)
        sites = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            rendered = ast.unparse(node)
            if (
                "download.pytorch.org" not in rendered
                and "install" not in rendered.lower()
            ):
                continue
            if "executorch" not in rendered.lower():
                continue
            calls_helper = any(
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "executorch_install_command"
                for inner in ast.walk(node)
            )
            if not calls_helper:
                # Only complain when the site actually spells an index URL itself. A raise that
                # names no channel at all is a different message, not a hardcoded one.
                assert "download.pytorch.org" not in rendered, (
                    f"{path} raises an ExecuTorch install message that spells its own index URL "
                    "instead of calling executorch_install_command(), so the channel it prints "
                    "cannot follow the running torch:\n"
                    f"{rendered}"
                )
                continue
            sites += 1
        assert sites, (
            f"{path} has no ExecuTorch install message built with executorch_install_command(); "
            "either a site was removed or this scan no longer recognises it"
        )


@pytest.mark.unit
@pytest.mark.parametrize("executorch", ["nightly", "test"])
def test_the_executorch_install_message_keeps_the_installed_wheel(executorch):
    """The extra is requested for the installed version, from the index with its ExecuTorch.

    Without the version pip may answer the extra with a different torch-tensorrt from that
    index, for example a nightly in place of a release candidate.
    """
    message = _utils_namespace("13.2", recorded={"__executorch_channel__": executorch})[
        "executorch_install_command"
    ]()
    assert message == (
        f'pip install --pre "torch_tensorrt[executorch]=={_INSTALLED_VERSION}" '
        f"--extra-index-url https://download.pytorch.org/whl/{executorch}/cu132"
    )


@pytest.mark.unit
def test_the_extra_advice_follows_the_wheel_s_cuda_channel():
    """The extra may require the delegate built for the wheel's CUDA channel, not torch's."""
    message = _utils_namespace(
        "13.4",
        recorded={
            "__executorch_runtime_version__": "0.3.0.dev20261019+cu132",
            "__executorch_runtime_channel__": "nightly",
        },
    )["executorch_install_command"]()
    assert message.endswith(
        "--extra-index-url https://download.pytorch.org/whl/nightly/cu132"
    ), message


@pytest.mark.unit
@pytest.mark.parametrize("channel", ["", "pypi"])
def test_the_executorch_install_message_names_the_recorded_delegate(channel):
    """A PyPI wheel pinning a development ExecuTorch leaves the delegate out of its extra.

    So the extra alone takes the newest ExecuTorch. Naming the recorded delegate keeps the exact
    ExecuTorch build it pins. A Linux PyPI wheel records pypi, a Windows one no channel.
    """
    message = _utils_namespace(
        "13.2",
        recorded={
            "__executorch_runtime_version__": "0.3.0",
            "__executorch_runtime_channel__": channel,
        },
    )["executorch_install_command"]()
    assert message == (
        f'pip install --pre "torch_tensorrt[executorch]=={_INSTALLED_VERSION}" '
        '"torch-tensorrt-executorch-runtime==0.3.0" '
        + _indexes("cu132", "nightly/cu132")
    )


@pytest.mark.unit
def test_an_older_version_file_still_names_the_nightly_index():
    """A source build's version file from before the ExecuTorch record came from a development pin.

    Without a default the advice names a malformed index URL.
    """
    message = _utils_namespace("13.2", recorded={"__executorch_channel__": None})[
        "executorch_install_command"
    ]()
    assert message.endswith(
        "--extra-index-url https://download.pytorch.org/whl/nightly/cu132"
    ), message


def _load_runtime_install_command(
    recorded, channel="", executorch="nightly", cuda="13.2"
):
    """Run the real helper against a build that recorded the given companion and channels."""
    record = {
        "__executorch_runtime_channel__": channel,
        "__executorch_channel__": executorch,
    }
    if recorded is not None:
        record["__executorch_runtime_version__"] = recorded
    namespace = _utils_namespace(cuda, recorded=record)
    return namespace["executorch_runtime_install_command"]()


def _indexes(*names: str) -> str:
    return " ".join(
        f"--extra-index-url https://download.pytorch.org/whl/{name}" for name in names
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "recorded, channel, executorch, indexes",
    [
        # A nightly delegate and the development ExecuTorch it pins share the nightly index.
        ("0.3.0.dev20261019+cu132", "nightly", "nightly", _indexes("nightly/cu132")),
        # A release candidate's version looks final, but only the test index carries it. A
        # development ExecuTorch it pins is only on the nightly index; a release, on the test one.
        # The delegate's own label picks the CUDA row.
        ("0.3.0+cu134", "test", "nightly", _indexes("test/cu134", "nightly/cu134")),
        ("0.3.0+cu134", "test", "test", _indexes("test/cu134")),
        # A PyPI release records no label, and on Windows no channel. PyPI holds one build for one
        # CUDA version, while the stable index keeps this release's delegate, and the ExecuTorch
        # release it pins, for every CUDA version ExecuTorch has a build for.
        ("0.3.0", "", "nightly", _indexes("cu132", "nightly/cu132")),
        ("0.3.0", "", "test", _indexes("cu132")),
    ],
)
def test_a_missing_delegate_names_the_exact_companion(
    recorded, channel, executorch, indexes
):
    """The advice names the companion this wheel was built with and the indexes carrying it."""
    assert _load_runtime_install_command(recorded, channel, executorch) == (
        f'pip install "torch-tensorrt-executorch-runtime=={recorded}" {indexes}'
    )


@pytest.mark.unit
@pytest.mark.parametrize("recorded", ["", None])
def test_a_build_without_a_companion_says_it_has_none(recorded):
    """RTX, Python-only, JetPack and source builds, and a version file from before the field."""
    message = _load_runtime_install_command(recorded)
    assert "has no matching delegate" in message, message
    assert "pip install" not in message, message
    # Read from the list, so a newly supported CUDA version cannot leave this text behind.
    versions = " and ".join(_executorch_cuda_versions())
    assert f"CUDA {versions} wheels for Linux (x86-64 and aarch64)" in message, message
    assert "py/torch-tensorrt-executorch-runtime/README.md" in message, message


@pytest.mark.unit
@pytest.mark.parametrize("other", [None, "torch", "wheel"])
@pytest.mark.parametrize(
    "row", ["cu133", *sorted(_declared_cuda_versions("x86_cuda_versions"))]
)
def test_a_wheel_for_a_cuda_version_without_executorch_says_so(row, other):
    """Such a wheel has nothing to install, so both hints name the wheels to use instead.

    So do they when only the wheel or only PyTorch is for that version, and so does the guide.
    A source build can also be for a version without release wheels, such as CUDA 13.3.
    """
    cuda, supported = f"{row[2:4]}.{row[4:]}", _executorch_cuda_versions()
    torch_cuda, wheel = ("13.2" if other == n else cuda for n in ("torch", "wheel"))
    recorded = {"__cuda_version__": wheel}
    namespace = _utils_namespace(torch_cuda, recorded=recorded)
    assert list(namespace["EXECUTORCH_CUDA_VERSIONS"]) == supported
    helpers = ("executorch_install_command", "executorch_runtime_install_command")
    hints = [namespace[helper]() for helper in helpers]
    guide = REPO_ROOT / "docsrc/user_guide/runtime_performance/executorch.rst"
    guides = [] if row == "cu133" else [guide.read_text(encoding="utf-8")]
    for text in hints + guides:
        assert (f"no CUDA {cuda} build" in text) == (cuda not in supported), text
        if cuda not in supported:
            assert f"Use the CUDA {' or '.join(supported)} wheels" in text, text
    assert cuda in supported or "pip install" not in " ".join(hints), hints
    readme = REPO_ROOT / "py/torch-tensorrt-executorch-runtime/README.md"
    assert f"version, {' or '.join(supported)}:" in readme.read_text(encoding="utf-8")


@pytest.mark.unit
def test_the_build_records_the_companion_it_requires(tmp_path) -> None:
    """The version file carries the companion and both channels, for the errors above."""
    tree = ast.parse((REPO_ROOT / "setup.py").read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "gen_version_file"
    )
    (tmp_path / "torch_tensorrt").mkdir()
    namespace = {
        "os": os,
        "IS_WINDOWS": True,
        "dir_path": str(tmp_path),
        "__version__": "2.16.0.dev20261019+cu132",
        "__cuda_version__": "13.2",
        "__tensorrt_version__": "11.4.0",
        "__tensorrt_rtx_version__": "1.7.1",
        "__tensorrt_llm_version__": "0.17.0",
        "EXECUTORCH_RUNTIME_VERSION": "0.3.0+cu132",
        # A release candidate pinning a development build: the two channels differ.
        "EXECUTORCH_RUNTIME_CHANNEL": "test",
        "EXECUTORCH_CHANNEL": "nightly",
    }
    exec(compile(ast.Module([function], []), "setup.py", "exec"), namespace)
    namespace["gen_version_file"]()
    recorded = runpy.run_path(str(tmp_path / "torch_tensorrt/_version.py"))
    assert recorded["__executorch_runtime_version__"] == "0.3.0+cu132"
    assert recorded["__executorch_runtime_channel__"] == "test"
    assert recorded["__executorch_channel__"] == "nightly"


@pytest.mark.parametrize("cuda", ["13.0", "13.2", None])
@pytest.mark.parametrize("entrypoint", ["lazy", "save", "_save_as_executorch"])
@pytest.mark.unit
def test_import_errors_preserve_context_and_install_guidance(
    monkeypatch, cuda, entrypoint
):
    import __future__

    import importlib.util

    _, command = _load_utils_channel_helpers(cuda)
    utils = types.ModuleType("torch_tensorrt._utils")
    utils.executorch_install_command = command
    package = types.ModuleType("torch_tensorrt")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (
            None if name == "executorch.exir" else original_find_spec(name, *a)
        ),
    )
    path = REPO_ROOT / "py/torch_tensorrt/executorch/__init__.py"
    spec = importlib.util.spec_from_file_location("torch_tensorrt.executorch", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    source = REPO_ROOT / "py/torch_tensorrt/_compile.py"
    functions = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"save", "_save_as_executorch", "_has_executorch_exir"}
    ]
    namespace = {
        "importlib": importlib,
        "executorch_install_command": command,
        "CudaGraphsTorchTensorRTModule": type("CudaGraphsStub", (), {}),
        "TorchTensorRTModule": type("TorchTensorRTModuleStub", (), {}),
        "_parse_module_type": lambda value: None,
        "ENABLED_FEATURES": types.SimpleNamespace(torch_tensorrt_runtime=True),
        # save() reads this table at module scope, and only the functions are compiled
        # here, so it has to be supplied. Taken from the source rather than repeated,
        # or a new option would leave this test asserting against a stale set.
        "_EXECUTORCH_SAVE_OPTIONS": next(
            ast.literal_eval(node.value)
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", None) == "_EXECUTORCH_SAVE_OPTIONS"
        ),
    }
    exec(
        compile(
            ast.Module(functions, []),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    with pytest.raises(ImportError) as error:
        if entrypoint == "lazy":
            module.TensorRTBackend
        elif entrypoint == "save":
            namespace[entrypoint](object(), "unused.pte", output_format="executorch")
        else:
            namespace[entrypoint](object(), "unused.pte")
    context = {
        "lazy": "Cannot access torch_tensorrt.executorch.TensorRTBackend",
        "save": "Saving with output_format='executorch' requires executorch.exir",
        "_save_as_executorch": "Could not import the ExecuTorch export integration",
    }
    message = str(error.value)
    assert context[entrypoint] in message
    assert "This CUDA integration supports Linux" in message
    assert message.endswith("Setup: " + command())


@pytest.mark.unit
def test_derived_requirements_roll_the_minor_over(tmp_path: Path) -> None:
    # The upper bound is a version, not a decimal: 1.9 has to become 1.10, not 1.1.
    version = "1.9.0"
    (tmp_path / "dev_dep_versions.yml").write_text(
        f'__executorch_version__: "{version}"\n'
    )

    assert (
        _setup_py_requirement(version)
        == f"executorch>={version},<1.10; (platform_system == 'Linux' or (platform_system == 'Windows' and platform_machine == 'AMD64'))"
    )
    # No upper bound to roll over, but it must still track the pin it is given.
    assert _runner_requirement(tmp_path) == f"executorch=={version}"


@pytest.mark.unit
def test_the_pinned_commit_is_the_pinned_wheels_own_source() -> None:
    """The two pins must name one ExecuTorch, not two that happen to be close.

    ``__executorch_version__`` selects the wheel the delegate is built to sit alongside, and
    ``__executorch_commit__`` selects the tree it compiles from. Nothing about the two strings
    forces them to agree, and a mismatch is invisible: both pins look plausible, the build
    succeeds, and the delegate is compiled from one ExecuTorch while running against another.
    Every published wheel records the commit it was built from, so the pairing is checkable
    rather than a convention.

    Skipped rather than failed whenever the installed wheel is not the one the pin names, not
    installed at all, a different member of a floating range, or built without git provenance.
    None of those say anything about whether the two pins agree, and this file stays readable
    offline.
    """
    versions = _versions()
    expected_commit = versions["__executorch_commit__"]
    expected_version = versions["__executorch_version__"]

    try:
        from executorch.version import __version__ as installed_version
        from executorch.version import git_version as installed_commit
    except ImportError:
        pytest.skip("executorch is not installed, so the pinned wheel cannot be read")

    if installed_commit is None:
        # ExecuTorch records this as Optional[str] and writes None when it is built outside a
        # git checkout. Such a wheel carries no provenance to compare, which is not the pins
        # disagreeing.
        pytest.skip(
            f"the installed ExecuTorch {installed_version} records no source commit, "
            "so the pairing cannot be checked against it"
        )

    # The wheel carries a local version label naming its CUDA build (`+cu132`), which the pin
    # deliberately omits so one pin serves every CUDA row. Compare the part they share.
    if installed_version.split("+")[0] != expected_version:
        # No evidence either way rather than a mismatch to report: only the wheel the pin names
        # carries the commit the pin should agree with. Every CI install path that builds or
        # tests the delegate requests the pin exactly -- the one deliberate range is the
        # end-user install rehearsal in executorch-test-linux.yml -- so arriving here usually
        # means the environment was built some other way, and that wheel's commit says nothing
        # about whether the two pins agree.
        pytest.skip(
            f"the installed ExecuTorch is {installed_version}, not the pinned "
            f"{expected_version}, so its commit says nothing about whether the pins agree"
        )

    assert installed_commit == expected_commit, (
        f"ExecuTorch {installed_version} was built from {installed_commit}, but "
        f"__executorch_commit__ pins {expected_commit}. The delegate would compile against "
        "one ExecuTorch and link another."
    )


@pytest.mark.unit
def test_every_source_commit_matches_the_pin() -> None:
    commit = _versions()["__executorch_commit__"]

    wrong = []
    found = 0
    seen: Counter[str] = Counter()
    for path in _git("grep", "-lI", "-E", 'name = "executorch"').split():
        source = _strip_whole_line_comments((REPO_ROOT / path).read_text())
        for match in BAZEL_COMMIT.finditer(source):
            found += 1
            seen[path] += 1
            if match.group(1) != commit:
                wrong.append(f"{path} compiles {match.group(1)}")

    for line in _git("grep", "-nI", "-iE", NAMED_COMMIT.pattern).splitlines():
        path, number, text = line.split(":", 2)
        if path == VERSIONS.name:
            continue
        # A commit in a comment is not a pin. Grepping raw lines let EXECUTORCH_REF float to a
        # branch with the real SHA left behind in a "# ..." comment on the same file, which kept
        # this scan green. The Bazel walk above already strips comments; do the same here.
        if _is_commented_out(path, text):
            continue
        for _, actual in NAMED_COMMIT.findall(_without_trailing_comment(path, text)):
            found += 1
            seen[path] += 1
            if actual != commit:
                wrong.append(f"{path}:{number} uses {actual}")

    assert found, "no ExecuTorch source commit found, so this test is not looking"
    _assert_every_site_present(seen, _EXPECTED_COMMIT_SITES, "naming the source commit")
    assert not wrong, f"pin says {commit}:\n  " + "\n  ".join(wrong)


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["MY_", "OTHER_", "my.", "my-"])
@pytest.mark.parametrize("pinned", [False, True])
def test_source_pin_guard_ignores_other_names(tmp_path, monkeypatch, prefix, pinned):
    commit = "a" * 40
    actual = commit if pinned else "main"
    decoy = "b" * 40 if pinned else commit
    (tmp_path / "runner.sh").write_text(
        f"export EXECUTORCH_REF={actual}\n{prefix}EXECUTORCH_REF={decoy}\n"
    )
    (tmp_path / "baseline.sh").write_text(f"EXECUTORCH_REF={commit}\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    monkeypatch.setitem(
        globals(), "_versions", lambda: {"__executorch_commit__": commit}
    )
    monkeypatch.setitem(
        globals(), "_EXPECTED_COMMIT_SITES", {"runner.sh": 1, "baseline.sh": 1}
    )
    if pinned:
        test_every_source_commit_matches_the_pin()
    else:
        with pytest.raises(AssertionError, match="runner.sh carries 0 of 1"):
            test_every_source_commit_matches_the_pin()


@pytest.mark.unit
@pytest.mark.parametrize("pinned", [False, True])
def test_source_pin_check_detects_removed_name_boundary(tmp_path, monkeypatch, pinned):
    pattern = NAMED_COMMIT.pattern.replace("(^|[^0-9A-Za-z._-])", "()")
    assert pattern != NAMED_COMMIT.pattern
    monkeypatch.setitem(globals(), "NAMED_COMMIT", re.compile(pattern, re.IGNORECASE))
    with pytest.raises(AssertionError if pinned else pytest.fail.Exception):
        test_source_pin_guard_ignores_other_names(tmp_path, monkeypatch, "MY_", pinned)


@pytest.mark.unit
@pytest.mark.parametrize("setup_rc", [0, 7])
def test_a_failed_setup_step_stops_the_suite(monkeypatch, tmp_path, setup_rc):
    """A failed setup must stop before import-skipped tests can report a false pass."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    from ci import runner

    monkeypatch.setenv("CU_VERSION", "cu134")
    monkeypatch.setenv("RUNNER_TEST_RESULTS_DIR", str(tmp_path))
    calls: list[list[str]] = []

    class Completed:
        def __init__(self, argv):
            # The setup step is the pip install; anything else is pytest, which must not run
            # at all once setup has failed.
            self.returncode = setup_rc if "pip" in argv else 0

    def record(argv, **kwargs):
        calls.append(argv)
        return Completed(argv)

    monkeypatch.setattr(runner.subprocess, "run", record)
    suite = next(s for s in runner.SUITES if s.name == "executorch")
    rc = runner.run_suite(suite, "standard")

    assert rc == setup_rc, f"run_suite returned {rc}, expected {setup_rc}"
    ran_pytest = any("pytest" in " ".join(argv) for argv in calls)
    assert ran_pytest is (setup_rc == 0), (
        "pytest ran even though a setup step failed"
        if ran_pytest
        else "pytest never ran even though every setup step succeeded"
    )


def _assert_development_lock_matches_pin(lock: dict, version: str) -> None:
    """Resolve the authoring range without depending on a published companion.

    CI installs the companion from the matching source-build artifact. The development
    lock may resolve a later ExecuTorch within the authoring range; native builds use
    the exact pin from packaging/executorch_pin.txt instead.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    parsed = Version(version)
    expected = SpecifierSet(f">={version},<{parsed.major}.{parsed.minor + 1}")
    constrained = [
        entry
        for entry in lock.get("manifest", {}).get("constraints", [])
        if entry["name"] == "executorch"
    ]
    assert constrained == [], (
        f"the lock constrains the ExecuTorch version: {constrained}. "
        "The project extra must resolve its authoring range."
    )

    resolved = [p for p in lock.get("package", []) if p["name"] == "executorch"]
    assert resolved, "the lock records no ExecuTorch at all"
    assert all(
        expected.contains(p["version"], prereleases=True) for p in resolved
    ), f"the lock resolves ExecuTorch outside {expected}: {resolved}"

    companions = [
        p
        for p in lock.get("package", [])
        if p["name"] == "torch-tensorrt-executorch-runtime"
    ]
    assert not companions, "the lock must not resolve a published native companion"

    roots = [p for p in lock["package"] if p["name"] == "torch-tensorrt"]
    assert len(roots) == 1, "the lock does not record this project exactly once"
    recorded = [
        r
        for r in roots[0].get("metadata", {}).get("requires-dist", [])
        if r["name"] == "executorch"
    ]
    assert (
        len(recorded) == 2
    ), f"expected ExecuTorch requirements for both extras: {recorded}"
    assert all(
        SpecifierSet(r.get("specifier", "")) == expected for r in recorded
    ), f"the project records a stale ExecuTorch range: {recorded}; expected {expected}"

    # uv normalizes marker ordering. Compare their behavior on supported and
    # unsupported platforms rather than requiring one spelling of the expression.
    def marker_behavior(marker: str) -> tuple[bool, ...]:
        parsed_marker = Requirement(f"executorch; {marker}").marker
        return tuple(
            parsed_marker.evaluate(
                {"sys_platform": platform, "platform_machine": machine, "extra": extra}
            )
            for platform, machine in (
                ("linux", "x86_64"),
                ("linux", "aarch64"),
                ("win32", "AMD64"),
                ("win32", "ARM64"),
                ("darwin", "x86_64"),
            )
            for extra in ("executorch", "all", "")
        )

    assert {marker_behavior(r["marker"]) for r in recorded} == {
        marker_behavior(
            f'(sys_platform == "linux" or (sys_platform == "win32" and '
            f'platform_machine == "AMD64")) and extra == "{extra}"'
        )
        for extra in ("executorch", "all")
    }, f"the ExecuTorch extras must support Linux and Windows x86-64: {recorded}"
    assert not any(
        r["name"] == "torch-tensorrt-executorch-runtime"
        for r in roots[0].get("metadata", {}).get("requires-dist", [])
    ), "the project must not require a published native companion"


def test_the_lockfile_executorch_matches_the_pin():
    import tomllib

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    _assert_development_lock_matches_pin(lock, _versions()["__executorch_version__"])


@pytest.mark.unit
@pytest.mark.parametrize("local", ["+cu132", "+cu134"])
@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "later",
        "constraint",
        "resolved",
        "missing",
        "range",
        "marker",
        "linux_only",
        "older",
        "minor",
        "companion",
        "companion_requirement",
    ],
)
def test_development_lock_guard_rejects_drift(local, mutation):
    from packaging.version import Version

    version = _versions()["__executorch_version__"]
    parsed = Version(version)
    upper = f"{parsed.major}.{parsed.minor + 1}"
    package = {"name": "executorch", "version": version + local}
    recorded = [
        {
            "name": "executorch",
            "specifier": f">={version},<{upper}",
            "marker": (
                "(sys_platform == 'linux' or (sys_platform == 'win32' and "
                f"platform_machine == 'AMD64')) and extra == '{extra}'"
            ),
        }
        for extra in ("executorch", "all")
    ]
    root = {"name": "torch-tensorrt", "metadata": {"requires-dist": recorded}}
    lock = {"manifest": {"constraints": []}, "package": [package, root]}
    if mutation == "constraint":
        lock["manifest"]["constraints"] = [
            {"name": "executorch", "specifier": f"=={version}"}
        ]
    elif mutation == "resolved":
        lock["package"].remove(package)
    elif mutation == "missing":
        recorded.pop()
    elif mutation == "range":
        recorded[0]["specifier"] = f">={version}"
    elif mutation == "marker":
        recorded[0]["marker"] = "extra == 'all'"
    elif mutation == "linux_only":
        recorded[0]["marker"] = "sys_platform == 'linux' and extra == 'executorch'"
    elif mutation == "later":
        package["version"] = (
            f"{parsed.major}.{parsed.minor}.{parsed.micro + 1}.dev1" + local
        )
    elif mutation == "older":
        package["version"] = f"{parsed.major - 1}.0.0" + local
    elif mutation == "minor":
        package["version"] = f"{upper}.0.dev1" + local
    elif mutation == "companion":
        lock["package"].append({"name": "torch-tensorrt-executorch-runtime"})
    elif mutation == "companion_requirement":
        recorded.append({"name": "torch-tensorrt-executorch-runtime"})
    if mutation in (None, "later"):
        _assert_development_lock_matches_pin(lock, version)
    else:
        with pytest.raises(AssertionError):
            _assert_development_lock_matches_pin(lock, version)


_INSTALL_INVOCATION = re.compile(
    r"(?:python[0-9.]*\s+-m\s+pip|uv\s+pip|\bpip)\s+(?:install|wheel)\b"
)


def _blank_comments_preserving_length(block: str) -> str:
    """``block`` with comment text replaced by spaces, keeping every offset and newline in place.

    Used only to locate pip keywords without a ``# pip install ...`` in a comment starting a false
    invocation. Length is preserved so an offset into the original block indexes the same character
    here. Whole-line ``#`` comments blank entirely; a trailing `` #`` comment blanks from the hash,
    but a ``#cu130`` URL fragment (no preceding space) is left intact.
    """
    out = []
    for physical in block.splitlines(keepends=True):
        newline = "\n" if physical.endswith("\n") else ""
        body = physical[:-1] if newline else physical
        if body.lstrip().startswith("#"):
            body = " " * len(body)
        else:
            hash_at = re.search(r"(?:^|\s)#", body)
            if hash_at:
                cut = hash_at.start()
                body = body[:cut] + " " * (len(body) - cut)
        out.append(body + newline)
    return "".join(out)


def _install_invocation_window(block: str, match_offset: int) -> str:
    """Find the shell command owning a match, respecting quotes and continuations."""
    scan = _blank_comments_preserving_length(block)
    starts = [
        m.start()
        for m in _INSTALL_INVOCATION.finditer(scan)
        if m.start() <= match_offset
    ]
    if not starts:
        return ""
    begin = starts[-1]
    quote = None
    escaped = False
    finish = len(scan)
    for index in range(begin, len(scan)):
        char = scan[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "\n;|&":
            finish = index
            break
    return scan[begin:finish] if begin <= match_offset < finish else ""


@pytest.mark.unit
def test_every_printed_install_instruction_names_the_nightly_channel():
    """Supported shell install examples must name the pinned runtime's nightly channel.

    Release installs in the user docs (docsrc/) are exempt: they describe what ships.
    Inspect each command's arguments, including continued lines, in tracked source files.
    This is not a general shell or embedded-language parser.
    """
    tracked = _tracked_files()

    # Named/local extras, built wheels and direct ExecuTorch installs resolve the same pin.
    extra = re.compile(
        r"""torch[-_]tensorrt\[[^]]*executorch[^]]*\]"""
        r"""|(?<![\w./-])\.\[[^]]*executorch[^]]*\]"""
        r"""|torch_tensorrt(?:_executorch_runtime-)?\*\.whl"""
        r"""|(?<![\w./-])executorch(?:_[a-z]+)?\s*(?:==|>=)"""
        r"""|(?<![\w./\[-])executorch(?![\w./\[=<>_-])"""
    )
    missing = []
    for name in tracked:
        base = name.rsplit("/", 1)[-1]
        # Select by suffix, plus a few extensionless files that carry install commands. The
        # justfile in particular writes a real "uv pip install ... executorch==<pin>" with its
        # nightly index; filtering on suffix alone never read it, so both the index and the pin
        # could be dropped from it with this test green.
        if not base or not (
            name.endswith((".py", ".sh", ".md", ".yml", ".yaml", ".rst", ".txt"))
            or base in _EXTENSIONLESS_INSTALL_FILES
        ):
            continue
        # This file states the rule; it is not itself an instruction.
        if _is_source_test(name) or name == "py/torch_tensorrt/_utils.py":
            # Generated advice is exercised by the install-helper tests.
            continue
        # docs/ is Sphinx output committed to the tree. Its sources live in docsrc/, which is
        # where a correction has to go, so flagging the generated copy sends the fix to a file
        # the next docs build overwrites.
        if name.startswith("docs/"):
            continue
        path = REPO_ROOT / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in extra.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            # Bound the window at the surrounding blank-line-separated block first, then narrow to
            # the single pip invocation that owns the match. The block alone was too wide: a
            # contiguous YAML job or a shell if/else is one block, so a --extra-index-url, --pre or
            # channel from a neighbouring command satisfied an install that carried none itself.
            block_start = text.rfind("\n\n", 0, match.start()) + 1
            block_end = text.find("\n\n", match.end())
            block = text[block_start : block_end if block_end != -1 else len(text)]
            block = _install_invocation_window(block, match.start() - block_start)
            if not block:
                continue
            try:
                argv = shlex.split(block.replace("\\\n", ""), comments=True)
            except ValueError as error:
                missing.append(f"{name}:{line} cannot parse install command: {error}")
                continue
            # The explicit exemption is valid only for the Windows main-wheel install.
            if _has_marker_above(name, line, NO_NIGHTLY_MARKER):
                continue
            is_direct_install = bool(
                re.fullmatch(r"executorch(?:_[a-z]+)?\s*(?:==|>=)", match.group(0))
            )
            # A bare "executorch==" only counts as an instruction inside a pip command. Anywhere
            # else it is a dependency declaration or prose, guarded by other tests.
            if is_direct_install:
                if not re.search(r"\bpip\s+(?:install|wheel)\b", block):
                    continue
                # The version after the operator has to be a literal. "executorch==${OLD}" or
                # "executorch==$(...)" clears the pip-context gate yet pins nothing: pip installs
                # whatever the expansion yields, which floats off the pin. The one legitimate
                # non-literal is docgen's, which reads __executorch_version__ out of
                # dev_dep_versions.yml; a separate test proves that command equals the pin.
                after = text[match.end() : match.end() + 80].lstrip()
                if not after[:1].isdigit() and not after.startswith(
                    "$(python3 -c 'import yaml;"
                ):
                    missing.append(
                        f"{name}:{line} installs executorch at a non-literal version, which pins "
                        "nothing: pip resolves whatever the expansion yields off the nightly index"
                    )
                    continue
            is_bare_name = match.group(0) == "executorch"
            if is_bare_name:
                # A bare distribution name is an install only inside a pip command; the same word
                # in a path, an import, or prose is not.
                if not re.search(r"\bpip\s+(?:install|wheel)\b", block):
                    continue
                # The word also appears in prose that shares a block with a real
                # "torch_tensorrt[executorch]" install, so require the bare token to sit on the pip
                # command line itself before treating it as the install target. A bare target there
                # pins nothing even with --pre and the channel: pip resolves the newest nightly, not
                # this pin. Nothing in the tree installs executorch bare, so it is always a defect.
                if "executorch" in argv:
                    missing.append(
                        f"{name}:{line} installs executorch by bare name, which pins nothing: pip "
                        "resolves the newest nightly rather than the pinned version"
                    )
                continue
            is_built_wheel = bool(
                re.fullmatch(
                    r"torch_tensorrt(?:_executorch_runtime-)?\*\.whl", match.group(0)
                )
            )
            # This glob names a local file, so it pulls the nightly ExecuTorch dependency only in a
            # "pip install" that resolves dependencies. Naming the file elsewhere (an "ls", a
            # heredoc, "pip wheel", or a "--no-deps" install) fetches no ExecuTorch, so no channel
            # applies.
            if is_built_wheel and (
                not re.search(r"\bpip\s+install\b", block)
                or re.search(r"(?:^|\s)--no-deps(?:\s|$)", block)
            ):
                continue
            indexes = [
                argv[i + 1]
                for i, arg in enumerate(argv[:-1])
                if arg in {"--extra-index-url", "--index-url"}
            ]
            index_text = " ".join(indexes)
            channel = re.search(
                r"download\.pytorch\.org/whl/nightly(?:/([A-Za-z0-9._-]+))?", index_text
            )
            # CI passes the channel through a variable rather than a literal URL. Capture the
            # variable name so its assignment can be resolved: accepting the reference on sight let
            # the assignment be repointed at PyPI, or stripped of its nightly segment, with the
            # install still counted as channelled.
            variable_index = re.search(
                r"--(?:extra-index-url|index-url)\s+\"?\$\{?([A-Za-z_][A-Za-z0-9_]*)",
                block,
            )
            if not channel and variable_index:
                # An index variable must resolve to a preceding literal assignment.
                assignment = _resolve_shell_assignment(
                    text, variable_index.group(1), match.start()
                )
                if assignment is None:
                    missing.append(
                        f"{name}:{line} channels through ${{{variable_index.group(1)}}}, which has "
                        "no assignment in the tree and is not a known CI index input"
                    )
                    continue
                channel = re.search(
                    r"download\.pytorch\.org/whl/nightly(?:/([A-Za-z0-9._-]+))?",
                    assignment,
                )
                if not channel:
                    missing.append(
                        f"{name}:{line} installs from ${{{variable_index.group(1)}}}, set to "
                        f"{assignment!r}, which is not the nightly channel"
                    )
                    continue
            if not channel:
                # The user docs describe the release, which installs from PyPI or a stable CUDA
                # channel without --pre. A nightly instruction there is still checked in full.
                if name.startswith("docsrc/") and not re.search(
                    r"(?:^|\s)--pre(?:\s|$)", block
                ):
                    continue
                missing.append(f"{name}:{line} names no nightly channel")
                continue
            # Literal channels must be supported; variable row exports are checked separately.
            suffix = channel.group(1)
            if suffix and not _is_published_nightly_channel(suffix):
                missing.append(
                    f"{name}:{line} installs from nightly/{suffix}, which is not a supported "
                    f"TensorRT nightly channel; expected a CUDA "
                    f"{_executorch_cuda_major()} channel such as "
                    f"cu{_executorch_cuda_major()}0"
                )
            # An unversioned named distribution needs permission to select a nightly.
            # Older released extras can declare a different ExecuTorch requirement.
            named_distribution = re.fullmatch(
                r"torch[-_]tensorrt\[[^]]*executorch[^]]*\]", match.group(0)
            )
            if named_distribution and not re.search(r"(?:^|\s)--pre(?:\s|$)", block):
                missing.append(
                    f"{name}:{line} installs {match.group(0)} without --pre, so pip resolves the "
                    "stable release rather than allowing the intended nightly prerelease"
                )

    assert (
        not missing
    ), f"these ExecuTorch install instructions do not satisfy the pinned nightly contract: {missing}"


@pytest.mark.unit
def test_the_no_nightly_marker_only_exempts_main_wheel_installs():
    """Only main-wheel-only installs may omit this integration's nightly index."""
    tracked = _tracked_files()

    misplaced = []
    missing = []
    for name in tracked:
        if not name or _is_source_test(name):
            continue
        path = REPO_ROOT / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if NO_NIGHTLY_MARKER not in text:
            continue
        lines = text.splitlines()
        if name == ".github/scripts/install-torch-tensorrt.sh":
            for index, content in enumerate(lines):
                if "pip install ${wheels}" not in content:
                    continue
                context = "\n".join(lines[max(0, index - 3) : index])
                if NO_NIGHTLY_MARKER not in context:
                    missing.append(
                        f"{name}:{index + 1} installs main wheels without the marker"
                    )
        for index, content in enumerate(lines):
            if NO_NIGHTLY_MARKER not in content:
                continue
            # The exemption is only honest when the install below it cannot pull the companion in,
            # since the companion is what needs the ExecuTorch channel. An unanchored
            # torch_tensorrt* glob also matches torch_tensorrt_executorch_runtime, so requiring the
            # hyphen ties the exemption to installing the main wheel alone rather than to a platform
            # that merely happens to do so.
            install = next(
                (
                    lines[j]
                    for j in range(index + 1, min(index + 5, len(lines)))
                    if "pip install" in lines[j]
                ),
                "",
            )
            # Either the install names an explicitly filtered list, or it globs with the hyphen
            # anchor. What it may not do is pass a bare torch_tensorrt* glob, which also matches
            # the companion, and the companion is what needs the channel.
            unfiltered = "torch_tensorrt*" in install
            if unfiltered and "${wheels}" not in install:
                misplaced.append(
                    f"{name}:{index + 1} carries {NO_NIGHTLY_MARKER!r} above an install that can "
                    f"match the companion wheel, which does need the channel: {install.strip()!r}"
                )

    assert not misplaced, (
        "the no-nightly exemption is only valid above a main-wheel-only install: "
        f"{misplaced}"
    )
    assert (
        not missing
    ), f"main-wheel-only installs missing no-nightly markers: {missing}"


@pytest.mark.unit
def test_the_pin_check_runs_in_ci():
    """This file has to be invoked by something, or its assertions never execute.

    Two suites deselect it by name so it does not need an installed ExecuTorch on a GPU runner,
    which leaves the CPU checks job as the only path that runs it. Deleting that step is invisible
    otherwise: every test here still passes locally while nothing runs them in CI.
    """
    # A sibling job's dependency installation cannot prepare this job.
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/linter.yml").read_text(encoding="utf-8")
    )
    # PyYAML's YAML 1.1 loader reads an unquoted "on" key as True.
    triggers = workflow.get("on", workflow.get(True))
    trigger_names = set(triggers) if isinstance(triggers, (dict, list)) else {triggers}
    assert "pull_request" in trigger_names, (
        f"linter.yml triggers on {sorted(map(str, trigger_names))}, not pull_request, so the pin "
        "check never runs when a pull request changes the pin"
    )
    # A paths filter on the trigger would keep the workflow from firing on a pin change outside
    # those paths, leaving every assertion below green while nothing ran.
    pull_request = triggers.get("pull_request") if isinstance(triggers, dict) else None
    if isinstance(pull_request, dict):
        for path_filter in ("paths", "paths-ignore"):
            assert path_filter not in pull_request, (
                f"linter.yml narrows the pull_request trigger with {path_filter}, so a change to "
                "the pin outside those paths would not run this check"
            )
    import tomllib

    groups = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())[
        "dependency-groups"
    ]
    installed = {canonicalize_name(Requirement(dep).name) for dep in groups["lint"]}
    assert {"pytest", "pyyaml", "packaging", "setuptools", "wheel"} <= installed
    install_code = (
        "import tomllib, subprocess; "
        "deps = tomllib.load(open('pyproject.toml', 'rb'))['dependency-groups']['lint']; "
        "subprocess.run(['uv', 'pip', 'install', '--system'] + deps, check=True)"
    )
    live_conditions = {"always()", "success()", "success() || failure()"}
    for module in ("test_executorch_pin.py", "test_update_executorch_pin.py"):
        owning = [
            (name, job, step)
            for name, job in workflow["jobs"].items()
            for step in job.get("steps", [])
            if module in step.get("run", "")
        ]
        assert (
            len(owning) == 1
        ), f"expected one CI invocation of {module}, got {len(owning)}"
        name, job, step = owning[0]
        for owner in (job, step):
            assert str(owner.get("if", "success()")) in live_conditions, (
                name,
                owner.get("if"),
            )
            assert not owner.get("continue-on-error"), name
        assert step.get("shell", "bash") in {"bash", "sh"}
        commands = [
            shlex.split(line, comments=True)
            for line in step["run"].replace("\\\n", "").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        assert len(commands) == 2 and commands[0] == [
            "cd",
            "$GITHUB_WORKSPACE",
        ], commands
        argv = commands[1]
        assert argv[:4] == [
            "python3",
            "-m",
            "pytest",
            f"tests/py/dynamo/executorch/{module}",
        ], argv
        options = argv[4:]
        assert "--noconftest" in options and "addopts=" in options, argv
        while options:
            option, *options = options
            if option in {"-q", "-v", "--no-header", "--noconftest"}:
                continue
            assert option in {"-p", "-o"} and options, argv
            value, *options = options
            assert value == {"-p": "no:cacheprovider", "-o": "addopts="}[option], argv

        earlier = job["steps"][: job["steps"].index(step)]
        dependencies_ready = False
        for previous in earlier:
            if str(previous.get("if", "success()")) not in live_conditions:
                continue
            for line in previous.get("run", "").splitlines():
                if not re.match(r"\s*python3\s+-c\s", line):
                    continue
                args = shlex.split(line, comments=True)
                if args[:2] == ["python3", "-c"] and len(args) == 3:
                    dependencies_ready |= ast.dump(ast.parse(args[2])) == ast.dump(
                        ast.parse(install_code)
                    )
        assert (
            dependencies_ready
        ), f"{name} does not install the lint group before {module}"


@pytest.mark.unit
def test_the_pairing_check_survives_the_gpu_lane_deselection() -> None:
    """The one test here that needs a real ExecuTorch must not be deselected with the rest.

    Every other test in this file is a source-consistency check, so the executorch tier deselects
    the whole module by name to avoid paying for them twice. ``-k`` matches the module name in the
    test id, so a bare ``not test_executorch_pin`` drops the pairing check too, and that check
    only means anything where ExecuTorch is installed, which is nowhere the lint job runs.

    Two routes reach this tier: the nightly manifest suite in ``tests/ci/suites.py``, and
    ``executorch-test-linux.yml``, which installs the pinned wheel and runs on pull requests once
    the runtime build succeeds. Both go through one of the two keyword expressions checked here.
    """
    from tests.ci.suites import by_name

    suite = by_name("executorch")
    captured = (
        subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; _trt_py() { printf "%s\\0" "$@"; }; _trt_xml() { echo ignored.xml; }; trt_tier_executorch',
                "capture",
                str(REPO_ROOT / "tests/py/utils/ci_helpers.sh"),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "TRT_REPO_ROOT": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.rstrip("\0")
        .split("\0")
    )
    assert captured[:2] == ["-m", "pytest"] and "executorch/" in captured, captured
    assert captured.count("-k") == 1, captured
    keywords = [suite.keyword, captured[captured.index("-k") + 1]]
    from _pytest.mark.expression import Expression

    nodes = {
        f"test_executorch_pin.py::{PAIRING_TEST}": True,
        "test_executorch_pin.py::test_every_requirement_matches_the_pin": False,
        "test_update_executorch_pin.py::test_write_pins_updates_real_sites_and_is_idempotent": False,
        "test_api.py::test_export": True,
    }
    for keyword in keywords:
        expression = Expression.compile(keyword)
        actual = {
            node: expression.evaluate(
                lambda token, node=node: token.lower() in node.lower()
            )
            for node in nodes
        }
        assert actual == nodes, (keyword, actual)

    # Both invocation routes must reach the suite, not merely define the right filter.
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-test-linux.yml").read_text(
            encoding="utf-8"
        )
    )
    scripts = [
        step.get("with", {}).get("script", "")
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
    ] + [job.get("with", {}).get("script", "") for job in workflow["jobs"].values()]
    # The call must not discard its own exit status. "trt_tier_executorch || true", a trailing
    # ";", "&" or a pipe each let the tier fail while the lane stays green, so reject any status
    # operator after the call on its line.
    tier_calls = [
        match
        for script in scripts
        for match in re.finditer(
            r"^\s*trt_tier_executorch\b([^\n]*)", script, re.MULTILINE
        )
    ]
    assert tier_calls, (
        "executorch-test-linux.yml no longer calls trt_tier_executorch, so the pairing check "
        "never runs on the GPU lane even though its -k expression would select it"
    )
    assert any(not re.search(r"[|;&]", call.group(1)) for call in tier_calls), (
        "every trt_tier_executorch call in executorch-test-linux.yml discards its exit status "
        "with a pipe, ';', '&' or '|| true', so a pairing failure cannot fail the lane"
    )

    # The manifest route: the executorch suite must exist and target a lane a runner requests.
    # A typo in its lane tuple silently drops it from every matrix, which the suite-name check
    # above cannot see.
    import importlib

    suites = importlib.import_module("tests.ci.suites")
    executorch_suite = next((s for s in suites.SUITES if s.name == "executorch"), None)
    assert executorch_suite is not None, (
        "tests/ci/suites.py no longer defines an 'executorch' suite, so the manifest route to the "
        "pairing check is gone"
    )
    assert "nightly" in executorch_suite.lanes, (
        f"the executorch suite runs on lanes {executorch_suite.lanes!r}, none of which is the "
        "nightly lane the GPU tier requests, so the pairing check runs nowhere"
    )


@pytest.mark.unit
def test_the_range_install_runs_in_a_fresh_venv():
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-test-linux.yml").read_text()
    )
    script = workflow["jobs"]["test"]["with"]["script"]
    before, after = script.split("# pin-check: range-ok", 1)
    creation = [
        shlex.split(line, comments=True)
        for line in before.splitlines()
        if re.match(r"\s*python\s+-m\s+venv\b", line)
    ]
    venv = "${RUNNER_TEMP}/range-check-venv"
    assert ["python", "-m", "venv", venv] in creation
    install = next(line for line in after.splitlines() if line.strip())
    argv = shlex.split(install, comments=True)
    assert argv[:5] == [venv + "/bin/python", "-m", "pip", "install", "--no-deps"], argv
    assert "-r" in argv and "packaging/executorch_range.txt" in argv, argv


@pytest.mark.unit
def test_the_bump_pull_request_selects_the_lane_that_runs_the_delegate_suite():
    """The daily bump must exercise ExecuTorch, not just the pin guards.

    The end-to-end suite is nightly-lane only, and an unlabelled pull request resolves to the
    fast lane, so without the label the bump would report green having never loaded the
    delegate. The lane names are read from the decision workflow rather than assumed.
    """
    updater = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-pin-update.yml").read_text(
            encoding="utf-8"
        )
    )
    step = next(
        s
        for job in updater["jobs"].values()
        for s in job.get("steps", [])
        if "create-pull-request" in str(s.get("uses", ""))
    )
    labels = {
        line.strip() for line in step["with"]["labels"].splitlines() if line.strip()
    }

    decide = (REPO_ROOT / ".github/workflows/_decide.yml").read_text(encoding="utf-8")
    nightly_label = re.search(r"HAS_NIGHTLY_LABEL.*?'([^']+)'", decide).group(1)
    assert (
        nightly_label in labels
    ), f"the bump pull request must carry {nightly_label!r}, or the delegate suite is skipped"

    from tests.ci.suites import by_name

    suite = by_name("executorch")
    assert "nightly" in suite.lanes, suite.lanes


@pytest.mark.unit
def test_the_pin_update_workflow_does_not_interpolate_untrusted_values_into_shell():
    # github.ref and inputs.track are attacker-influenceable text. Interpolated with ${{ }} into a
    # run: block they are shell source, so a crafted ref runs code in a job that holds a
    # write-scoped token. They must arrive through env and be read as "$REF" / "$TRACK" instead.
    path = REPO_ROOT / ".github/workflows/executorch-pin-update.yml"
    text = path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    untrusted = ("github.ref", "inputs.track", "steps.track.outputs.track")

    offenders = []
    for job in workflow.get("jobs", {}).values():
        for step in job.get("steps", []):
            run = step.get("run")
            if not run:
                continue
            for expr in untrusted:
                if "${{" in run and expr in run:
                    offenders.append((step.get("name", "?"), expr))
    assert not offenders, (
        "these steps interpolate an untrusted value into a run: script instead of reading it from "
        f"env: {offenders}"
    )

    # And the guard still reads the values, just safely: through env, as shell variables.
    assert "REF: ${{ github.ref }}" in text and "TRACK: ${{ inputs.track }}" in text, (
        "the trigger values are no longer passed through env, so the ref guard cannot read them "
        "safely"
    )


@pytest.mark.parametrize(
    "module", ["test_executorch_pin.py", "test_update_executorch_pin.py"]
)
@pytest.mark.parametrize(
    "mutation",
    [
        "--help",
        "|| :",
        "| cat",
        "--collect-only",
        "-k never",
        "; true",
        "> /dev/null",
        "delete",
    ],
)
@pytest.mark.unit
def test_review_ci_guard_rejects_disabled_checks(monkeypatch, mutation, module):
    path = REPO_ROOT / ".github/workflows/linter.yml"
    workflow = yaml.safe_load(path.read_text())
    steps = workflow["jobs"]["executorch-cpu-checks"]["steps"]
    step = next(s for s in steps if module in s.get("run", ""))
    if mutation == "delete":
        steps.remove(step)
    else:
        step["run"] = step["run"].rstrip() + " " + mutation + "\n"
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            yaml.safe_dump(workflow) if p == path else original(p, *a, **kw)
        ),
    )
    with pytest.raises(AssertionError):
        test_the_pin_check_runs_in_ci()


@pytest.mark.parametrize(
    "body",
    [
        "python -m pip install --pre \\\n  executorch \\\n  --extra-index-url https://download.pytorch.org/whl/nightly/cu130",
        'python -m pip install --pre "torch-tensorrt[executorch]"\necho https://download.pytorch.org/whl/nightly/cu130',
        'python -m pip install --pre "torch-tensorrt[executorch]" # https://download.pytorch.org/whl/nightly/cu130',
        'python -m pip install --pre "torch-tensorrt[executorch]"; echo https://download.pytorch.org/whl/nightly/cu130',
    ],
)
@pytest.mark.unit
def test_review_install_guard_rejects_unrelated_tokens(tmp_path, monkeypatch, body):
    (tmp_path / "README.md").write_text("```bash\n" + body + "\n```\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    with pytest.raises(AssertionError):
        test_every_printed_install_instruction_names_the_nightly_channel()


@pytest.mark.parametrize("workflow_name", ["build_linux.yml", "linux-test.yml"])
@pytest.mark.unit
def test_review_cuda_export_is_required(monkeypatch, workflow_name):
    path = REPO_ROOT / ".github/workflows" / workflow_name
    original = Path.read_text
    text = path.read_text().replace(
        "CU_VERSION: ${{ matrix.desired_cuda }}", "REMOVED_CUDA: unused"
    )
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: text if p == path else original(p, *a, **kw),
    )
    with pytest.raises(AssertionError):
        test_shared_workflows_export_the_row_cuda_channel()


@pytest.mark.unit
def test_the_range_install_must_name_the_fresh_venv(monkeypatch):
    path = REPO_ROOT / ".github/workflows/executorch-test-linux.yml"
    text = path.read_text().replace(
        '"${RUNNER_TEMP}/range-check-venv/bin/python" -m pip install',
        "python -m pip install",
    )
    assert text != path.read_text(), "the decoy changed nothing, so this proves nothing"
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: text if p == path else original(p, *a, **kw),
    )
    with pytest.raises(AssertionError):
        test_the_range_install_runs_in_a_fresh_venv()


@pytest.mark.parametrize(
    "actual",
    [
        "ExecuTorch==1.5.0.dev1",
        "executorch[coreml] == 1.5.0.dev1",
        'executorch==1.5.0.dev1; python_version >= "3.10"',
        'executorch[coreml]==1.5.0.dev1; (sys_platform == "linux" or python_version >= "3.10")',
    ],
)
@pytest.mark.unit
def test_review_requirement_scanner_preserves_valid_shapes(actual):
    matches = REQUIREMENT.findall(actual)
    assert matches == [actual]
    assert not _requirement_disagrees(
        matches[0], "executorch==1.5.0.dev1", "1.5.0.dev1"
    )


@pytest.mark.parametrize(
    "actual",
    [
        "my-executorch==1.5.0.dev1",
        "not_executorch==1.5.0.dev1",
        "not.executorch==1.5.0.dev1",
    ],
)
@pytest.mark.unit
def test_review_requirement_scanner_ignores_other_distributions(actual):
    assert not REQUIREMENT.findall(actual)


@pytest.mark.parametrize(
    "line",
    [
        "__executorch_version__: '1.5.0.dev1'",
        "__executorch_version__: 1.5.0.dev1",
        '__executorch_version__ : "1.5.0.dev1" # pin',
    ],
)
@pytest.mark.unit
def test_review_yaml_readers_agree(tmp_path, monkeypatch, line):
    source = tmp_path / "dev_dep_versions.yml"
    source.write_text(line + "\n")
    monkeypatch.setattr(sys.modules[__name__], "VERSIONS", source)
    assert _versions()["__executorch_version__"] == "1.5.0.dev1"
    assert _runner_requirement(tmp_path) == "executorch==1.5.0.dev1"


@pytest.mark.parametrize(
    "field,value",
    [
        ("tier", "l9"),
        ("lanes", ("nightl",)),
        ("variants", ("bad",)),
        ("platforms", ("darwin",)),
    ],
)
@pytest.mark.unit
def test_review_suite_rejects_unknown_values(field, value):
    from tests.ci.suites import Suite

    args = dict(name="probe", tier="l2", lanes=("nightly",))
    args[field] = value
    with pytest.raises(ValueError, match=field):
        Suite(**args)


@pytest.mark.unit
@pytest.mark.parametrize("cuda", [None, "", "cpu", "cu126"])
def test_the_executorch_suite_stops_without_a_cuda_13_version(
    monkeypatch, tmp_path, capsys, cuda
):
    """Otherwise a local run could test PyPI's ExecuTorch, which is for another CUDA version.

    The suite fails without an exception, so a lane still runs its other suites.
    """
    from tests.ci import runner

    monkeypatch.delenv("CU_VERSION", raising=False)
    if cuda is not None:
        monkeypatch.setenv("CU_VERSION", cuda)
    monkeypatch.setenv("RUNNER_TEST_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(runner.subprocess, "run", lambda *_, **__: pytest.fail("ran"))
    assert runner.run_suite(runner.by_name("executorch"), "standard") == 1
    assert "needs CU_VERSION" in capsys.readouterr().out


@pytest.mark.parametrize("cuda", [None, "", "12.6", "12.8", "14.0", "13", "13.x"])
@pytest.mark.unit
def test_unsupported_install_channels_give_guidance(cuda):
    channel, command = _load_utils_channel_helpers(cuda)
    assert channel() is None
    message = command()
    supported = " or ".join(_executorch_cuda_versions())
    assert "Linux" in message and f"CUDA {supported} build" in message
    assert "pip install" not in message and "https://" not in message


@pytest.mark.unit
def test_the_declared_cuda_row_resolves_to_its_own_channel():
    """The CUDA this repository declares maps to its own channel.

    Parametrised on the declared row rather than on invented minors. PyTorch publishes a CUDA
    minor before ExecuTorch fills the matching channel, so asserting that an arbitrary minor
    yields an install command would require printing a recipe that returns HTTP 403.
    """
    declared = _declared_cuda_channel()
    major = _executorch_cuda_major()
    minor = declared.removeprefix(f"cu{major}")
    channel, command = _load_utils_channel_helpers(f"{major}.{minor}")
    assert channel() == declared
    assert f"nightly/{declared}" in command()


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("install_rc", [0, 7])
@pytest.mark.unit
def test_final_wheel_install_controls_the_appended_script(platform, install_rc):
    script = (REPO_ROOT / ".github/scripts/install-torch-tensorrt.sh").read_text()
    stubs = r"""
uname() { echo x86_64; }
python() {
    if [[ "$*" == *"sys.platform"* ]]; then
        echo "$TEST_PLATFORM"
    elif [[ "$*" == *"sysconfig"* ]]; then
        echo /fake/site-packages
    elif [[ "$*" == *"torch_tensorrt"*".whl"* ]]; then
        echo final-wheel-install
        return "$TEST_INSTALL_RC"
    fi
}
"""
    result = subprocess.run(
        ["bash"],
        input=stubs + script + "\necho appended-caller-ran\n",
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "TEST_PLATFORM": platform,
            "TEST_INSTALL_RC": str(install_rc),
            "CHANNEL": "nightly",
            "CU_VERSION": "cu130",
            "RUNNER_ARTIFACT_DIR": "/fake/artifacts",
        },
    )
    assert "final-wheel-install" in result.stdout, result.stderr
    assert result.returncode == (1 if install_rc else 0), result.stderr
    assert ("appended-caller-ran" in result.stdout) is (install_rc == 0)


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.unit
def test_installer_check_detects_lost_exit_guard(monkeypatch, platform):
    path = REPO_ROOT / ".github/scripts/install-torch-tensorrt.sh"
    original = Path.read_text
    text = path.read_text().replace(" || exit 1", "")
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: text if p == path else original(p, *a, **kw),
    )
    with pytest.raises(AssertionError):
        test_final_wheel_install_controls_the_appended_script(platform, 7)


@pytest.mark.parametrize("side_effect", [False, True])
@pytest.mark.unit
def test_docgen_pin_reader_accepts_only_the_allowed_ast(monkeypatch, side_effect):
    path = REPO_ROOT / ".github/workflows/docgen.yml"
    original = Path.read_text
    text = path.read_text()
    embedded = re.search(r"python3 -c '([^']+)'", text)
    assert embedded
    old = embedded.group(1)
    code = (
        old.replace(";", ";  ").replace("print(", "print( ")
        if not side_effect
        else old + '; print("unexpected")'
    )
    text = text.replace(old, code)
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: text if p == path else original(p, *a, **kw),
    )
    if side_effect:
        with pytest.raises(AssertionError):
            test_derived_requirements_match_the_pin(monkeypatch)
    else:
        test_derived_requirements_match_the_pin(monkeypatch)


@pytest.mark.parametrize("route", ["manifest", "shell"])
@pytest.mark.parametrize("removed", ["updater", "pairing"])
@pytest.mark.unit
def test_gpu_filter_checks_detect_lost_selection(monkeypatch, tmp_path, route, removed):
    from dataclasses import replace

    from tests.ci import suites

    def mutate(keyword):
        if removed == "updater":
            return keyword.replace(" and not test_update_executorch_pin", "")
        return keyword.replace(f" or {PAIRING_TEST}", "")

    if route == "manifest":
        suite = suites.by_name("executorch")
        original_by_name = suites.by_name
        monkeypatch.setattr(
            suites,
            "by_name",
            lambda name: (
                replace(suite, keyword=mutate(suite.keyword))
                if name == "executorch"
                else original_by_name(name)
            ),
        )
    else:
        helper = REPO_ROOT / "tests/py/utils/ci_helpers.sh"
        changed = tmp_path / "ci_helpers.sh"
        changed.write_text(mutate(helper.read_text()))
        original_run = subprocess.run

        def run(argv, **kwargs):
            return original_run(
                [str(changed) if arg == str(helper) else arg for arg in argv], **kwargs
            )

        monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError):
        test_the_pairing_check_survives_the_gpu_lane_deselection()


@pytest.mark.parametrize(
    "mutation", ["remove-install", "disable-install", "remove-pyyaml"]
)
@pytest.mark.unit
def test_ci_guard_requires_dependencies_in_the_owning_job(monkeypatch, mutation):
    workflow_path = REPO_ROOT / ".github/workflows/linter.yml"
    metadata_path = REPO_ROOT / "pyproject.toml"
    workflow = yaml.safe_load(workflow_path.read_text())
    metadata = metadata_path.read_text()
    steps = workflow["jobs"]["executorch-cpu-checks"]["steps"]
    step = next(
        step for step in steps if "['dependency-groups']['lint']" in step.get("run", "")
    )
    if mutation == "remove-install":
        steps.remove(step)
    elif mutation == "disable-install":
        step["if"] = "false"
    else:
        metadata = metadata.replace('    "pyyaml>=6.0",', "")
    original = Path.read_text
    contents = {workflow_path: yaml.safe_dump(workflow), metadata_path: metadata}
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: contents[p] if p in contents else original(p, *a, **kw),
    )
    with pytest.raises(AssertionError):
        test_the_pin_check_runs_in_ci()


@pytest.mark.parametrize("remove_pin", [False, True])
@pytest.mark.unit
def test_requirement_discovery_ignores_fixtures_but_not_missing_sites(
    tmp_path, monkeypatch, remove_pin
):
    pin = "1.5.0.dev1"
    (tmp_path / "justfile").write_text(
        "pip install executorch" + ("" if remove_pin else "==" + pin) + "\n"
    )
    fixture = tmp_path / "tests/test_fixture.py"
    fixture.parent.mkdir()
    fixture.write_text('requirement = "executorch==0.0.1"\n')
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        sys.modules[__name__], "_versions", lambda: {"__executorch_version__": pin}
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_EXPECTED_REQUIREMENT_SITES", {"justfile": 1}
    )
    if remove_pin:
        with pytest.raises(AssertionError):
            test_every_requirement_matches_the_pin()
    else:
        test_every_requirement_matches_the_pin()


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.unit
def test_update_workflow_requires_manual_downgrade_authority(tmp_path, allow):
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-pin-update.yml").read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    declaration = triggers["workflow_dispatch"]["inputs"]["allow_downgrade"]
    assert declaration["type"] == "boolean" and declaration["default"] is False
    steps = workflow["jobs"]["update-pin"]["steps"]
    step = next(step for step in steps if step.get("id") == "update")
    assert (
        step["env"]["ALLOW_DOWNGRADE"]
        == "${{ github.event_name == 'workflow_dispatch' && inputs.allow_downgrade }}"
    )
    stubs = (
        'python() { printf "%s\\n" "$@"; }; git() { return 0; }; uv() { return 0; };\n'
    )
    result = subprocess.run(
        ["bash"],
        input=stubs + step["run"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            # Nightly, because the stable track always passes the flag: a cut release branch
            # inherits a nightly pin that every stable release sorts below, so its first re-pin
            # is a nominal downgrade by construction. The input is what this case is about.
            "TRACK": "nightly",
            "ALLOW_DOWNGRADE": str(allow).lower(),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
        check=True,
    )
    assert ("--allow-downgrade" in result.stdout.splitlines()) is allow
    assert result.stdout.splitlines()[1:3] == ["--track", "nightly"]
    branch = next(
        step for step in steps if "create-pull-request@" in step.get("uses", "")
    )["with"]["branch"]
    assert (
        branch
        == "executorch-pin-update/${{ github.ref_name }}/${{ steps.track.outputs.track }}"
    )
    branches = {
        branch.replace("${{ github.ref_name }}", base).replace(
            "${{ steps.track.outputs.track }}", "stable"
        )
        for base in ("release/2.14", "release-2.14")
    }
    assert len(branches) == 2


@pytest.mark.unit
def test_development_lock_does_not_constrain_executorch():
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    requirements = [
        Requirement(value) for value in config["tool"]["uv"]["constraint-dependencies"]
    ]
    named = [r.name for r in requirements if r.name == "executorch"]
    assert named == [], (
        f"a constraint names the ExecuTorch version a second time: {named}. The companion "
        "carries that version, and a constraint here cannot agree with it on the day the "
        "pin moves."
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "filename,job,step_id",
    [
        ("executorch-pin-update.yml", "update-pin", "update"),
        ("uv-update.yml", "sync-uv-lock", "check-changes"),
    ],
)
@pytest.mark.parametrize("lock_rc", [0, 7])
@pytest.mark.parametrize("changed", [False, True])
def test_lock_workflows_refresh_before_reporting_changes(
    tmp_path, filename, job, step_id, lock_rc, changed
):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows" / filename).read_text())
    step = next(s for s in workflow["jobs"][job]["steps"] if s.get("id") == step_id)
    stubs = r"""
python() { echo update-pin; }
uv() { printf 'lock:%s:%s\n' "$PYTHON_ONLY" "$*"; return "$LOCK_RC"; }
git() { if [ "$1" = diff ]; then echo inspect-changes; return "$DIFF_RC"; fi; }
"""
    result = subprocess.run(
        ["bash"],
        input=stubs + step["run"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "TRACK": "nightly",
            "ALLOW_DOWNGRADE": "false",
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            "LOCK_RC": str(lock_rc),
            "DIFF_RC": str(int(changed)),
        },
    )
    assert "lock:1:lock --refresh --prerelease=allow" in result.stdout, (
        result.stdout + result.stderr
    )
    assert (result.returncode == 0) is (lock_rc == 0)
    assert ("inspect-changes" in result.stdout) is (lock_rc == 0)
    output = tmp_path / "output"
    assert output.exists() is (changed and lock_rc == 0)
    if output.exists():
        flag = "changed=true" if job == "update-pin" else "has_changes=true"
        assert flag in output.read_text().splitlines()


@pytest.mark.unit
@pytest.mark.parametrize(
    "filename,job,step_id",
    [
        ("executorch-pin-update.yml", "update-pin", "update"),
        ("uv-update.yml", "sync-uv-lock", "check-changes"),
    ],
)
@pytest.mark.parametrize("removed", ["refresh", "metadata-mode", "failure-stop"])
def test_lock_workflow_checks_detect_removed_fix(
    tmp_path, monkeypatch, filename, job, step_id, removed
):
    path = REPO_ROOT / ".github/workflows" / filename
    workflow = yaml.safe_load(path.read_text())
    step = next(s for s in workflow["jobs"][job]["steps"] if s.get("id") == step_id)
    old = step["run"]
    if removed == "refresh":
        step["run"] = old.replace("--refresh", "")
    elif removed == "metadata-mode":
        step["run"] = old.replace("PYTHON_ONLY=1", "PYTHON_ONLY=0")
    else:
        step["run"] = old.replace("set -euo pipefail", "set -uo pipefail").replace(
            "exit 1", "true"
        )
    assert step["run"] != old
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            yaml.safe_dump(workflow) if p == path else original(p, *a, **kw)
        ),
    )
    with pytest.raises(AssertionError):
        test_lock_workflows_refresh_before_reporting_changes(
            tmp_path,
            filename,
            job,
            step_id,
            7 if removed == "failure-stop" else 0,
            False,
        )


@pytest.mark.unit
@pytest.mark.parametrize("lock_rc", [0, 1])
def test_pull_request_lock_check_reads_the_committed_lock(tmp_path, lock_rc):
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/uv-lock-check.yml").read_text()
    )
    step = next(
        s for s in workflow["jobs"]["check-uv-lock"]["steps"] if s.get("id") == "check"
    )
    stubs = r"""
uv() { printf 'lock:%s:%s\n' "$PYTHON_ONLY" "$*"; return "$LOCK_RC"; }
"""
    result = subprocess.run(
        ["bash"],
        input=stubs + step["run"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "LOCK_RC": str(lock_rc)},
    )
    # --check and not --refresh: the point of this job is to read the lock as committed,
    # which is the one thing the two writing jobs cannot do.
    assert "lock:1:lock --check --prerelease=allow" in result.stdout, (
        result.stdout + result.stderr
    )
    assert (result.returncode == 0) is (lock_rc == 0)


@pytest.mark.unit
@pytest.mark.parametrize("removed", ["check", "metadata-mode", "failure-stop"])
def test_pull_request_lock_check_detects_removed_fix(tmp_path, monkeypatch, removed):
    path = REPO_ROOT / ".github/workflows/uv-lock-check.yml"
    workflow = yaml.safe_load(path.read_text())
    step = next(
        s for s in workflow["jobs"]["check-uv-lock"]["steps"] if s.get("id") == "check"
    )
    old = step["run"]
    if removed == "check":
        step["run"] = old.replace("--check", "")
    elif removed == "metadata-mode":
        step["run"] = old.replace("PYTHON_ONLY=1", "PYTHON_ONLY=0")
    else:
        step["run"] = old.replace("set -euo pipefail", "set -uo pipefail").replace(
            "exit 1", "true"
        )
    assert step["run"] != old
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: (
            yaml.safe_dump(workflow) if p == path else original(p, *a, **kw)
        ),
    )
    with pytest.raises(AssertionError):
        test_pull_request_lock_check_reads_the_committed_lock(
            tmp_path, 1 if removed == "failure-stop" else 0
        )


@pytest.mark.unit
def test_lock_inputs_agree_between_the_hook_and_the_pull_request_check():
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/uv-lock-check.yml").read_text()
    )
    # PyYAML reads the `on:` key as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    paths = set(triggers["pull_request"]["paths"])
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    hook = next(
        h for repo in config["repos"] for h in repo["hooks"] if h["id"] == "uv-lock"
    )
    pattern = re.compile(hook["files"])
    # One set of inputs. A file that makes the hook rewrite the lock but does not start
    # the pull request check is a lock that lands unverified, which is how this began.
    assert {p for p in paths if not pattern.match(p)} == set(), (
        f"the pull request check watches {sorted(paths)}, which the hook's files pattern "
        f"{hook['files']} does not cover"
    )
    assert "uv.lock" in paths and "setup.py" in paths


@pytest.mark.unit
def test_uv_cache_tracks_pin_metadata():
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    keys = config["tool"]["uv"].get("cache-keys", [])
    files = {key["file"] for key in keys if "file" in key}
    assert {"pyproject.toml", "setup.py", "setup.cfg", "dev_dep_versions.yml"} <= files


@pytest.mark.unit
def test_uv_cache_guard_detects_missing_pin_key(monkeypatch):
    path = REPO_ROOT / "pyproject.toml"
    text = path.read_text().replace('{ file = "dev_dep_versions.yml" },', "")
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda p, *a, **kw: text if p == path else original(p, *a, **kw),
    )
    with pytest.raises(AssertionError):
        test_uv_cache_tracks_pin_metadata()


@pytest.mark.parametrize(
    "field,value",
    [
        ("tier", "l9"),
        ("lanes", ("nightl",)),
        ("variants", ("bad",)),
        ("platforms", ("darwin",)),
    ],
)
@pytest.mark.unit
def test_suite_validation_check_detects_removed_validator(monkeypatch, field, value):
    from tests.ci.suites import Suite

    monkeypatch.setattr(Suite, "__post_init__", lambda self: None)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_review_suite_rejects_unknown_values(field, value)


@pytest.mark.parametrize(
    "event,ref,track,expected,tagged",
    [
        ("schedule", "refs/heads/main", "", "nightly", "false"),
        # An open release branch follows ExecuTorch's own releases until it is tagged.
        # A schedule reaches only the default branch, so a release branch is dispatch-only.
        ("schedule", "refs/heads/release/2.14", "", "", "false"),
        # Once the release is tagged its pin is history and must not move.
        ("schedule", "refs/heads/release/2.14", "", "", "true"),
        # The shipped-release guard now sits where it can actually fire.
        ("workflow_dispatch", "refs/heads/release/2.14", "stable", None, "true"),
        # Anything other than an explicit false counts as tagged, so a typo closes the guard.
        ("workflow_dispatch", "refs/heads/release/2.14", "stable", None, "yes"),
        ("workflow_dispatch", "refs/heads/release/2.14", "stable", None, "1"),
        ("workflow_dispatch", "refs/heads/release/2.14", "stable", "stable", "false"),
        # A branch that only looks like a release must not be treated as one.
        (
            "schedule",
            "refs/heads/release/1.4-full-wheel-torch-dependency",
            "",
            "",
            "false",
        ),
        ("schedule", "refs/heads/some-feature", "", "", "false"),
        ("workflow_dispatch", "refs/heads/main", "nightly", "nightly", "false"),
        ("workflow_dispatch", "refs/heads/release/2.14", "stable", "stable", "false"),
        ("workflow_dispatch", "refs/heads/release/2.14", "nightly", None, "false"),
    ],
)
@pytest.mark.unit
def test_update_workflow_picks_the_track_each_branch_may_use(
    tmp_path, event, ref, track, expected, tagged
):
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-pin-update.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["update-pin"]["steps"]
        if step.get("id") == "track"
    )
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash"],
        input=step["run"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "EVENT": event,
            "REF": ref,
            "TRACK": track,
            "RELEASE_TAGGED": tagged,
            "GITHUB_OUTPUT": str(output),
        },
    )
    if expected is None:
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert output.read_text() == f"track={expected}\n"


@pytest.mark.unit
def test_the_stable_track_may_repin_below_an_inherited_nightly() -> None:
    """A cut release branch inherits main's nightly pin, which every stable release sorts below.

    Refusing that as a downgrade made the release arm fail on its first run, under
    ``set -euo pipefail``, unless an operator knew to tick a box. Main keeps the guard, because a
    downgrade there really is suspicious.
    """
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/executorch-pin-update.yml").read_text(
            encoding="utf-8"
        )
    )
    step = next(
        step
        for job in workflow["jobs"].values()
        if isinstance(job, dict)
        for step in job.get("steps", [])
        if "update_executorch_pin.py" in step.get("run", "")
    )
    assert '"$TRACK" = "stable"' in step["run"], step["run"]
    assert "--allow-downgrade" in step["run"], step["run"]


@pytest.mark.parametrize("platform,machine", [("win32", "ARM64"), ("darwin", "x86_64")])
@pytest.mark.unit
def test_the_install_message_does_not_hand_a_no_op_command_to_other_platforms(
    platform: str,
    machine: str,
) -> None:
    """Unsupported platforms must receive guidance rather than a no-op install command."""
    _, command = _load_utils_channel_helpers("13.2", platform=platform, machine=machine)
    message = command()
    assert "pip install" not in message, message
    assert "Linux" in message, message


@pytest.mark.parametrize("machine", ["AMD64", "x86_64"])
@pytest.mark.unit
def test_the_install_message_supports_windows_x64(machine: str) -> None:
    _, command = _load_utils_channel_helpers("13.2", platform="win32", machine=machine)
    assert 'pip install --pre "torch_tensorrt[executorch]==' in command()
    assert "nightly/cu132" in command()
    assert "nightly/cpu" not in command()


@pytest.mark.parametrize("agree", [True, False])
@pytest.mark.unit
def test_the_pairing_check_fails_when_the_two_pins_disagree(
    agree: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pairing check is the only guard on the two pins naming one ExecuTorch.

    It skips whenever the pinned wheel is not installed, which is every pull request lane, so
    without this it could stop working and nothing would say so. A stand-in wheel is injected
    reporting the pinned version and either the pinned commit or a different one, which is the
    only difference the check exists to notice.
    """
    versions = _versions()
    pinned_commit = versions["__executorch_commit__"]
    module = types.ModuleType("executorch.version")
    module.__version__ = versions["__executorch_version__"] + "+cu134"
    module.git_version = pinned_commit if agree else "f" * 40
    package = types.ModuleType("executorch")
    package.version = module
    monkeypatch.setitem(sys.modules, "executorch", package)
    monkeypatch.setitem(sys.modules, "executorch.version", module)
    if agree:
        test_the_pinned_commit_is_the_pinned_wheels_own_source()
    else:
        with pytest.raises(AssertionError):
            test_the_pinned_commit_is_the_pinned_wheels_own_source()


@pytest.mark.unit
@pytest.mark.parametrize("branch", ["windows", "linux"])
def test_the_install_script_leaves_the_companion_out(tmp_path, branch):
    """Removing both exclusions left every pin test green, so nothing protected this.

    Installing the companion from this script is what forced a nightly index onto release jobs. The
    selection works by excluding the companion rather than by matching the main wheel, because the
    main wheel's name varies by variant and a prefix guess leaves the pattern unexpanded for pip to
    read literally. That is exactly what a test reading the script for the words cannot check.
    """
    source = (REPO_ROOT / ".github/scripts/install-torch-tensorrt.sh").read_text(
        encoding="utf-8"
    )
    # Take the case block straight from the script, so the test cannot drift from what runs.
    cases = re.findall(r"case \"\$\{wheel\}\" in.*?esac", source, re.S)
    assert len(cases) == 2, len(cases)
    case = cases[0 if branch == "windows" else 1]
    directory = tmp_path / "artifacts"
    directory.mkdir()
    for name in (
        "torch_tensorrt-2.15.0.dev1+cu134-cp310-cp310-linux_x86_64.whl",
        "torch_tensorrt_rtx-2.15.0.dev1+cu134-cp310-cp310-linux_x86_64.whl",
        "torch_tensorrt_executorch_runtime-0.2.0.dev1+cu134-py3-none-linux_x86_64.whl",
    ):
        (directory / name).write_bytes(b"")
    script = (
        'wheels=""\n'
        f"for wheel in {directory}/torch_tensorrt*.whl; do\n"
        f"{case}\n"
        '    wheels="${wheels} ${wheel}"\n'
        "done\n"
        "echo ${wheels}\n"
    )
    result = subprocess.run(["sh", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    selected = [Path(name).name for name in result.stdout.split()]
    assert not any("executorch_runtime" in name for name in selected), selected
    # Both of the others, including the variant a prefix match would have missed.
    assert len(selected) == 2, selected


@pytest.mark.unit
def test_the_readme_pin_install_names_both_executorch_channels():
    """The README's build-time install names the exact pin, so it needs the index the pin lives on.

    A development build is only on the nightly index, and a labelled release is on the test index.
    Without the test index, a release pin resolves to PyPI's build, whose metadata has no label, and
    the delegate build stops for the labelled version the README builds.
    """
    path = "py/torch-tensorrt-executorch-runtime/README.md"
    pin = f'"executorch=={_versions()["__executorch_version__"]}"'
    lines = (REPO_ROOT / path).read_text().splitlines()
    numbers = [n for n, line in enumerate(lines, 1) if pin in line]
    assert numbers, f"{path} no longer installs {pin}, so this test is not looking"
    for number in numbers:
        command = _pip_command_around(path, number)
        for channel in ("nightly", "test"):
            assert (
                f"download.pytorch.org/whl/{channel}/${{CU_VERSION}}" in command
            ), f"{path}:{number} installs the pin without the {channel} channel"


@pytest.mark.unit
def test_every_requirement_file_install_names_both_executorch_channels():
    """A ``-r`` install carries no requirement literal, so the channel scan cannot see it.

    That scan walks requirement literals inside pip commands, which is how it checks the index.
    Passing the pin through a file removes the literal from the command, so without this a
    channel could be dropped or pointed at another index and every other guard here would still
    pass. ExecuTorch's labelled CUDA wheels exist only on PyTorch's indexes: a development build on
    the nightly one, a release on the test one. An install missing the channel of the current pin
    resolves to a build without that label, and one missing the other breaks when the pin moves.
    """
    wrong = []
    for line in _git("grep", "-nI", "-e", "-r packaging/executorch_").splitlines():
        path, number, text = line.split(":", 2)
        if _is_source_test(path):
            continue
        command = _pip_command_around(path, int(number))
        for channel in ("nightly", "test"):
            if not re.search(
                rf"download\.pytorch\.org/whl/{channel}/\$\{{CU_VERSION\}}", command
            ):
                wrong.append(
                    f"{path}:{number} installs a pinned requirement file without the "
                    f"{channel} channel"
                )
    assert not wrong, wrong
    assert _git(
        "grep", "-lI", "-e", "-r packaging/executorch_"
    ).strip(), "no requirement-file install found, so this test is not looking"


@pytest.mark.unit
@pytest.mark.parametrize(
    "version, channel",
    [
        (None, None),
        ("", ""),
        ("0.3.0", "pypi"),
        ("0.3.0", ""),
        ("0.3.0+cu134", "test"),
        ("0.3.0.dev20261126+cu134", "nightly"),
    ],
)
@pytest.mark.parametrize(
    "platform, machine",
    [("linux", "x86_64"), ("linux", "aarch64"), ("windows", "AMD64")],
)
@pytest.mark.parametrize("cuda", ["13.4", "13.3"])
def test_rtx_install_guidance_requires_a_source_build(
    version, channel, platform, machine, cuda
):
    namespace = _utils_namespace(
        cuda,
        platform=platform,
        machine=machine,
        rtx=True,
        recorded={
            "__executorch_runtime_version__": version,
            "__executorch_runtime_channel__": channel,
        },
    )
    for helper in ("executorch_runtime_install_command", "executorch_install_command"):
        message = namespace[helper]()
        assert "Build it from source" in message
        assert "TORCH_TENSORRT_EXECUTORCH_USE_RTX=1" in message
        versions = " or ".join(_executorch_cuda_versions())
        assert f"the CUDA {versions} wheels" in message
        assert "py/torch-tensorrt-executorch-runtime/README.md" in message
        assert "pip install" not in message
        assert "torch-tensorrt-executorch-rtx-runtime is not published" in message


@pytest.mark.unit
def test_rtx_published_extras_omit_unpublished_companion(monkeypatch):
    extras = _published_extras(
        monkeypatch, "0.3.0+cu134", True, "test", _RELEASE_PIN, rtx=True
    )
    for requirements in extras.values():
        assert len(requirements) == 1
        assert Requirement(requirements[0]).name == "executorch"
