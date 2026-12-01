#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

set -ex

# Install dependencies
python3 -m pip install pyyaml packaging

if [[ $(uname -m) == "aarch64" ]]; then
  IS_AARCH64=true
  BAZEL_PLATFORM=arm64
  os_name=$(cat /etc/os-release | grep -w "ID" | cut -d= -f2)
  if [[ ${os_name} == "ubuntu" ]]; then
      IS_JETPACK=true
      apt-get update
      apt-get install -y ninja-build gettext curl libopenblas-dev zip unzip libfmt-dev libopenblas-dev
  else
      IS_SBSA=true
      yum install -y ninja-build gettext zip unzip
      yum install -y fmt-devel
  fi
else
  BAZEL_PLATFORM="amd64"
  yum install -y fmt-devel
fi


if [[ ${IS_AARCH64} == true ]]; then
    # gettext normally supplies envsubst; install its provider explicitly if needed.
    if ! command -v envsubst >/dev/null 2>&1; then
        yum install -y /usr/bin/envsubst
        hash -r
    fi
    # Also reject a broken executable before starting the CUDA/toolchain setup.
    envsubst --version
    # install cuda for SBSA
    if [[ ${IS_SBSA} == true ]]; then
        rm -rf /opt/openssl # Not sure whats up with the openssl mismatch
        source .github/scripts/install-cuda-aarch64.sh
        install_cuda_aarch64
    fi
fi

curl -L https://github.com/bazelbuild/bazelisk/releases/download/v1.26.0/bazelisk-linux-${BAZEL_PLATFORM} \
    -o bazelisk-linux-${BAZEL_PLATFORM} \
    && mv bazelisk-linux-${BAZEL_PLATFORM} /usr/bin/bazel \
    && chmod +x /usr/bin/bazel


pip uninstall -y torch torchvision

if [[ ${IS_JETPACK} == true ]]; then
    # install torch 2.8 for jp6.2
    source .github/scripts/install-cuda-dss.sh
    install_cuda_dss_aarch64
    pip install torch==2.8.0 --index-url=https://pypi.jetson-ai-lab.io/jp6/cu126/
else
    TORCH=$(grep "^torch>" py/requirements.txt)
    INDEX_URL=https://download.pytorch.org/whl/${CHANNEL}/${CU_VERSION}

    # Install all the dependencies required for Torch-TensorRT
    pip install --force-reinstall --pre ${TORCH} --index-url ${INDEX_URL} --extra-index-url https://pypi.org/simple
fi

export TORCH_BUILD_NUMBER=$(python -c "import torch, urllib.parse as ul; print(ul.quote_plus(torch.__version__))")
export TORCH_INSTALL_PATH=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")

if [[ -z "${TORCH_INSTALL_PATH}" ]]; then
    echo "ERROR: TORCH_INSTALL_PATH is empty — could not locate torch installation."
    echo "Ensure the active Python environment has torch installed, or set TORCH_PATH explicitly."
    exit 1
fi

if [[ ! -d "${TORCH_INSTALL_PATH}/include/c10" ]]; then
    echo "ERROR: torch at '${TORCH_INSTALL_PATH}' is missing include/c10/ C++ headers."
    echo "Install a full PyTorch wheel (pip install torch) that includes dev headers."
    exit 1
fi

# TensorRT archives have different CUDA compatibility ceilings. CI provides
# CU_VERSION in the PyTorch wheel format (for example, cu134).
case "${CU_VERSION}" in
    cu12*)
        export TENSORRT_CUDA_VERSION_UPPER_BOUND="12.9"
        export TENSORRT_RTX_CUDA_VERSION_UPPER_BOUND="12.9"
        ;;
    cu13*)
        export TENSORRT_CUDA_VERSION_UPPER_BOUND="13.4"
        export TENSORRT_RTX_CUDA_VERSION_UPPER_BOUND="13.4"
        ;;
    *)
        echo "ERROR: Unsupported CUDA version '${CU_VERSION}' for TensorRT archive selection."
        exit 1
        ;;
esac

cat toolchains/ci_workspaces/MODULE.bazel.tmpl | envsubst > MODULE.bazel

if [[ ${TENSORRT_VERSION} != "" ]]; then
    sed -i -e "s/strip_prefix = \"TensorRT-.*\"/strip_prefix = \"${TENSORRT_STRIP_PREFIX}\"/g" MODULE.bazel
    sed -i -e "s#\"https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/.*\"#\"${TENSORRT_URLS}\"#g" MODULE.bazel
fi

cat MODULE.bazel
export CI_BUILD=1
