# Release Process

Here is the process we use for creating new releases of Torch-TensorRT

## Criteria for Release

While Torch-TensorRT is in alpha, patch versions are bumped sequentially on breaking changes in the compiler.

In beta Torch-TensorRT will get a minor version bump on breaking changes, or upgrade to the next version of PyTorch, patch version will be incremented based on significant bug fixes, or siginficant new functionality in the compiler.

Once Torch-TensorRT hits version 1.0.0, major versions are bumped on breaking API changes, breaking changes or significant new functionality in the compiler
will result in a minor version bump and significant bug fixes will result in a patch version change.

## Steps to Packaging a Release

1. Freeze master
    - One release criteria has been hit, master should be frozen as we go through the release process
        - All open PRs should be merged or closed before freeze (unless changes are explicitly non applicable for the current release)
2. Release Testing
    - Required, Python API and Optional Tests should pass on both x86_64 and aarch64
    - All checked in applications (cpp and python) should compile and work
3. Generate new index of converters and evalutators
    - `bazel run //tools/supportedops -- <PATH TO Torch-TensorRT>/docsrc/indices/supported_ops.rst`
4. Version bump PR
    - There should be a PR which will be the PR that bumps the actual version of the library, this PR should contain the following
        - Bump version in `py/setup.py`
        - Make sure dependency versions are updated in `py/requirements.txt`, `pyproject.toml` dependency groups, and `py/setup.py`
        - Bump version in `cpp/include/macros.h`
        - Add new link to doc versions in `docsrc/conf.py`
        - Generate frozen docs for new version
            - Set `docsrc/conf.py` version to new version (temporarily, return back to master after)
            - `make html VERSION=<NEW_VERSION>`
            - Reset `docsrc/conf.py` version
            - `make html`
        - Generate changelog
            - `conventional-changelog -p angular -s -i CHANGELOG.md -t <last version tag> -a`

5. Run performance tests:
    - Models:
        - Torchbench BERT
            - `[2, 128], [2, 128]`
        - EfficientNet B0
            - `[3, 224, 224]`
            - `[3, 1920, 1080]` (P2)
        - ViT
            - `[3, 224, 224]`
            - `[3, 1920, 1080]` (P2)
        - ResNet50 (v1.5 ?)
            - `[3, 224, 224]`
            - `[3, 1920, 1080]` (P2)
    - Batch Sizes: 1, 4, 8, 16, 32
    - Frameworks: PyTorch, Torch-TensorRT, ONNX + TRT
        - If any models do not convert to ONNX / TRT, that is fine. Mark them as failing / no result
    - Devices:
        - A100 (P0)
        - A30 / A30 MIG (P1) (same batches as T4
        - T4 (P1) (Add batch sizes 64, 128, 256, 512, 1024 if so)
        - Jetson also nice to have (P4)
    - Please submit one PBR for A100, and one PBR for T4 + A30


6. Once PR is merged tag commit and start creating release on GitHub
    - Paste in Milestone information and Changelog information into release notes
    - Generate libtorchtrt.tar.gz for the following platforms:
        - x86_64 cxx11-abi
        - TODO: Add cxx11-abi build for aarch64 when a manylinux container for aarch64 exists
    - Generate Python packages for supported Python versions for x86_64
        - TODO: Build a manylinux container for aarch64
        - `docker run -it -v$(pwd)/..:/workspace/Torch-TensorRT build_torch_tensorrt_wheel /bin/bash /workspace/Torch-TensorRT/py/build_whl.sh` generates all wheels
            - To build container `docker build -t build_torch_tensorrt_wheel .`

7. Publish ExecuTorch and the ExecuTorch delegate before torch-tensorrt
    - Before building the release wheels, move the ExecuTorch pin to an ExecuTorch release that has CUDA wheels, in every pin site that `.github/scripts/update_executorch_pin.py` lists (`dev_dep_versions.yml`, `MODULE.bazel`, `packaging/executorch_pin.txt` and the rest). Then set `EXECUTORCH_CUDA_VERSIONS` in `packaging/executorch_runtime_version.py` and its copy in `py/torch_tensorrt/_utils.py` to the CUDA versions that release has builds for. If wheels of the delegate's version are already on an index, raise it in `py/torch-tensorrt-executorch-runtime/version.txt`: those wheels require the old ExecuTorch, and PyPI does not take the same file name twice. ExecuTorch 1.7.0 requires PyTorch 2.16.0 exactly, so a PyTorch 2.16.1 needs a matching ExecuTorch release first. While the pin is a development build, a release wheel's `executorch` extra leaves out `torch-tensorrt-executorch-runtime`.
    - When a release pins an ExecuTorch release, its `executorch` extra requires `torch-tensorrt-executorch-runtime` for the CUDA versions in `EXECUTORCH_CUDA_VERSIONS`. The TensorRT-RTX wheels and the Windows wheel for PyPI do not require it. If pip cannot find that package, an install without a version does not fail. It quietly takes another torch-tensorrt, for example an older one with that version's delegate.
    - Before you promote anything, check on the test index that no wheel of the new version still names the old ExecuTorch pin in its `executorch` extra. To see the extra, add `.metadata` after `.whl` in the link of the wheel. Check the standard and the TensorRT-RTX wheels, for Linux x86-64, Linux aarch64 and Windows, and for each CUDA version. A wheel from an older release candidate stays on the index until a newer one replaces it, and it keeps its old `executorch` extra. For example, an old TensorRT-RTX wheel for CUDA 13.5 lets pip install an ExecuTorch that is not built for CUDA 13.5.
    - Stable index: in pytorch/test-infra, set `TORCH_TENSORRT_EXECUTORCH_RUNTIME_VERSION` in `release/release_versions.sh` with the other release versions. Then promote `executorch`, then `torch_tensorrt_executorch_runtime`, then `torch_tensorrt`.
    - PyPI: the release workflows build every wheel for cu132, cu134 and cu135, except that cu135 has no delegate. Release wheels carry no CUDA label, so these wheels share file names and only one set can go to PyPI. Upload the cu132 set, because PyTorch's and ExecuTorch's Linux wheels on PyPI are CUDA 13.2 builds. The file names do not show the set, so look inside the wheels before the upload: `__cuda_version__` in `_version.py` of torch-tensorrt must be `13.2`, and the Linux delegate must require a 13.2 version of `nvidia-cuda-runtime`. First check that `executorch` is on PyPI and that its Linux wheels are its CUDA 13.2 build. Then upload the cu132 Linux `torch-tensorrt-executorch-runtime` wheels, then the cu132 `torch-tensorrt` wheels. Do not upload the Windows delegate: PyPI's Windows ExecuTorch is the CPU build, which the delegate cannot load.
    - Then check on Linux, in a fresh environment, that `pip install --dry-run "torch_tensorrt[executorch]==<new version>"` lists `torch-tensorrt-executorch-runtime`. PyPI must be the only index for this command, so check that the pip settings name no other one: `==<new version>` also accepts a wheel with a CUDA label from another index. Without the version, this also passes when pip falls back to an older torch-tensorrt. Repeat the command for the stable CUDA 13.2 and 13.4 indexes, with the CUDA label in the version, for example `pip install --dry-run "torch_tensorrt[executorch]==<new version>+cu134" --extra-index-url https://download.pytorch.org/whl/cu134`. If the delegate is missing there, this check fails. A user's install without a version does not fail: uv quietly takes an older torch-tensorrt, and pip quietly takes PyPI's wheel, which is for CUDA 13.2. The command checks only the kind of machine that runs it, so also look at the files of `torch-tensorrt-executorch-runtime` on each index. PyPI and the two CUDA indexes need the Linux aarch64 wheel. The two CUDA indexes also need the Windows wheel.
