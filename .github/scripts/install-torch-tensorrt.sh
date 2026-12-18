# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

set -ex

TORCH=$(grep "^torch>" ${PWD}/py/requirements.txt)
INDEX_URL=https://download.pytorch.org/whl/${CHANNEL}/${CU_VERSION}
PLATFORM=$(python -c "import sys; print(sys.platform)")

if [[ $(uname -m) == "aarch64" ]]; then
    # install cuda for aarch64
    source .github/scripts/install-cuda-aarch64.sh
    install_cuda_aarch64
fi

# Install all the dependencies required for Torch-TensorRT
# ModelOpt currently lags the Torch nightly API. Keep it opt-in while preserving
# TorchAO suite coverage, and propagate both settings to the tests.
# TODO: Once ModelOpt supports PyTorch 2.16, change the default below from 0 to 1
# to re-enable it in CI. To opt in sooner, set INSTALL_MODELOPT_QUANTIZATION=1
# in the environment before running this script.
export INSTALL_MODELOPT_QUANTIZATION="${INSTALL_MODELOPT_QUANTIZATION:-0}"
export INSTALL_TORCHAO_QUANTIZATION="${INSTALL_TORCHAO_QUANTIZATION:-1}"
QUANTIZATION_ARGS=()
if [[ "${INSTALL_MODELOPT_QUANTIZATION}" == "1" ]]; then
    QUANTIZATION_ARGS+=(--group modelopt_quantization)
fi
if [[ "${INSTALL_TORCHAO_QUANTIZATION}" == "1" ]]; then
    QUANTIZATION_ARGS+=(--group torchao_quantization)
fi
python -m pip install --upgrade "pip>=25.1"
python -m pip install \
    --pre \
    --extra-index-url https://pypi.nvidia.com \
    --extra-index-url https://download.pytorch.org/whl/${CHANNEL}/${CU_VERSION} \
    --group test \
    --group test-ext \
    "${QUANTIZATION_ARGS[@]}"
TORCHVISION=$(python - <<'PY'
import tomllib

with open("pyproject.toml", "rb") as f:
    deps = tomllib.load(f)["dependency-groups"]["test-ext"]

for dep in deps:
    if dep.startswith("torchvision"):
        print(dep)
        break
else:
    raise SystemExit("torchvision was not found in dependency group test-ext")
PY
)
# test dependencies might install a different version of torch or torchvision
# eg. timm will install the latest torchvision, however we want to use the torchvision from nightly
# reinstall torch torchvision to make sure we have the correct version
python -m pip uninstall -y torch torchvision
python -m pip install --force-reinstall --pre ${TORCHVISION} --index-url ${INDEX_URL} --extra-index-url https://pypi.org/simple
python -m pip install --force-reinstall --pre ${TORCH} --index-url ${INDEX_URL} --extra-index-url https://pypi.org/simple

# The cu135 test index has no MSLK >=1.0.0 wheels, which otherwise prevents
# TorchAO-enabled suites from installing their dependencies before tests run:
# https://github.com/pytorch/TensorRT/actions/runs/50382379593/job/155447424996
# Install separately from the selected channel on supported CUDA variants.
# --no-deps preserves the PyTorch version selected above. Tests requiring MSLK
# already skip when it is unavailable; other TorchAO coverage can still run.
# TODO: Once cu135 MSLK wheels are available, remove this block and restore
# MSLK to the torchao_quantization dependency group in pyproject.toml.
if [[ ${INSTALL_TORCHAO_QUANTIZATION} == 1 && ${PLATFORM} == linux &&
    (${CHANNEL} == nightly || ${CU_VERSION} == cu132 || ${CU_VERSION} == cu134) ]]; then
    python -m pip install --pre --no-deps "mslk>=1.0.0" --index-url "${INDEX_URL}"
fi

# Prepend the venv's NVIDIA CUDA runtime libs to LD_LIBRARY_PATH.
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
case "${CU_VERSION}" in
cu13*) CUDA_RUNTIME_LIB_DIR="${SITE_PACKAGES}/nvidia/cu13/lib" ;;
*) CUDA_RUNTIME_LIB_DIR="" ;;
esac
if [[ -n "${CUDA_RUNTIME_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${CUDA_RUNTIME_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# Install Torch-TensorRT
if [[ ${PLATFORM} == win32 ]]; then
    # Same exclusion as the Linux branch below, and for the same reason: the wheel's name varies by
    # variant, so anchoring on a prefix leaves the pattern unexpanded and pip reads it literally.
    wheels=""
    for wheel in "${RUNNER_ARTIFACT_DIR}"/torch_tensorrt*.whl; do
        case "${wheel}" in
            *executorch*runtime*) continue ;;
        esac
        wheels="${wheels} ${wheel}"
    done
    # pin-check: no-nightly -- Windows installs only the main wheel, without the Linux companion.
    python -m pip install ${wheels} || exit 1

    # The runner image copies its own cuDNN into the CUDA toolkit, and torch also loads DLLs from
    # there. When torch moves to a newer cuDNN than the image has, the older copy gets loaded and
    # torch rejects it. Replace it with the cuDNN that pip installed for torch.
    CUDNN_DLL_DIR="${SITE_PACKAGES}/nvidia/cudnn/bin"
    if [[ -n "${CUDA_HOME:-}" && -d "${CUDNN_DLL_DIR}" ]]; then
        cp -f "${CUDNN_DLL_DIR}"/cudnn*.dll "${CUDA_HOME}/bin/" || exit 1
    fi
else
    # Every built wheel except the companion. Installing the companion here is what forced a
    # nightly index onto release jobs; the ExecuTorch workflow installs it instead, naming the
    # channel it wants. Selecting by exclusion rather than by prefix, because the main wheel's name
    # varies by variant and a prefix guess leaves the glob unexpanded and pip reading it literally.
    wheels=""
    for wheel in /opt/torch-tensorrt-builds/torch_tensorrt*.whl; do
        case "${wheel}" in
            *executorch*runtime*) continue ;;
        esac
        wheels="${wheels} ${wheel}"
    done
    # Exit explicitly: the caller appends its test script and this file does not use set -e.
    # pin-check: no-nightly -- the main wheel alone, which needs no ExecuTorch channel.
    python -m pip install ${wheels} --use-deprecated=legacy-resolver || exit 1
fi

echo -e "Running test script";
