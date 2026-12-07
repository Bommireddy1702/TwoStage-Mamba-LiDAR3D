#!/usr/bin/env bash
# Create the isolated GPU environment on a Linux NVIDIA machine and build the PINNED LION ops.
# Never modifies an existing/unrecognised environment. Mirrors external/LION/docs/INSTALL.md:
# PyTorch 2.1.0 + CUDA 11.8, spconv-cu118, causal-conv1d 1.2.0.post2, `setup.py develop` for
# LION/pcdet, and the vendored Mamba build (pcdet/ops/mamba). TORCH_CUDA_ARCH_LIST comes from the
# detected GPU, never a hard-coded value.
#   usage: scripts/setup_gpu_env.sh            (creates <repo>/.venv-gpu)
set -euo pipefail
# Keep ~/.local packages out of this historical CUDA stack and every pip/build child.
export PYTHONNOUSERSITE=1
# Official binding avoids the legacy Numba ctypes cuCtxGetDevice crash on driver580+.
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
die() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == "Linux" ]] || die "GPU setup requires Linux"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (NVIDIA driver missing)"
conda_bin="${CONDA_EXE:-$(command -v conda || true)}"
[[ -n "$conda_bin" ]] || die "Conda is required (set CONDA_EXE if it is not on PATH)"
git -C "$repo_root/external/LION" rev-parse HEAD | grep -q '^f7cbdf97e805de3d6beff5f1995e45926680ad4f$' \
    || die "external/LION is not at the pinned commit; run: git submodule update --init"

env_prefix="${GPU_ENV_PREFIX:-$repo_root/.venv-gpu}"
marker="$env_prefix/.lion-m1plus-gpu"
if [[ -e "$env_prefix" ]]; then
    [[ -f "$marker" ]] || die "Refusing to modify an existing, unrecognised environment: $env_prefix"
else
    CONDA_PKGS_DIRS="$repo_root/.cache/conda" "$conda_bin" create --yes --prefix "$env_prefix" \
        --override-channels --channel conda-forge python=3.10 pip=24.0
    touch "$marker"
fi
PY="$env_prefix/bin/python"
export PATH="$env_prefix/bin:$PATH"
# Persist isolation for subsequent `conda activate` shells as well.
"$conda_bin" env config vars set --prefix "$env_prefix" PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1

# CUDA 11.8 toolkit inside the env so extensions compile against the same CUDA as torch cu118.
if [[ ! -x "$env_prefix/bin/nvcc" ]]; then
    CONDA_PKGS_DIRS="$repo_root/.cache/conda" "$conda_bin" install --yes --prefix "$env_prefix" \
        --channel "nvidia/label/cuda-11.8.0" cuda-toolkit
fi
# Numba0.56 expects CUDA_HOME/lib64; NVIDIA's Conda toolkit installs runtime libraries in lib.
if [[ ! -e "$env_prefix/lib64" && ! -L "$env_prefix/lib64" && -d "$env_prefix/lib" ]]; then
    ln -s lib "$env_prefix/lib64"
fi
export CUDA_HOME="$env_prefix"

export PIP_CONSTRAINT="$repo_root/configs/gpu_constraints.txt"
"$PY" -m pip install pip==24.0 setuptools==68.2.2 wheel==0.41.3 numpy==1.23.5
"$PY" -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
cap="$("$PY" -c 'import torch; c = torch.cuda.get_device_capability(); print(f"{c[0]}.{c[1]}")')"
case "$cap" in
    7.*|8.*|9.0) ;;
    *) die "GPU compute capability $cap is not supported by CUDA 11.8 / PyTorch 2.1 (pinned LION stack)";;
esac
export TORCH_CUDA_ARCH_LIST="$cap"
echo "Detected compute capability $cap -> TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

"$PY" -m pip install numpy==1.23.5 numba==0.56.4 llvmlite==0.39.1 spconv-cu118==2.3.6 \
    easydict==1.13 PyYAML==6.0.1 scikit-image==0.19.3 scipy==1.9.1 tqdm==4.66.2 tensorboardX==2.6.2.2 \
    tensorboard==2.11.2 SharedArray==3.0.0 einops==0.7.0 timm==0.9.16 transformers==4.38.2 kornia==0.5.8 \
    ninja==1.11.1.1 packaging==24.0 pytest==8.0.2 Pillow==10.2.0 matplotlib==3.7.5 protobuf==3.20.3 \
    av2==0.2.1 pandas==1.5.3 pyarrow==12.0.1 opencv-python==4.8.1.78 nox==2023.4.22 virtualenv==20.24.7 cuda-python==11.8.3
"$PY" -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
"$PY" -m pip install causal-conv1d==1.2.0.post2 --no-build-isolation

# Pinned LION / pcdet CUDA ops (build artefacts are git-ignored; tracked sources stay untouched).
(cd "$repo_root/external/LION" && "$PY" setup.py develop)
# Vendored Mamba selective-scan (LION's copy; G2 parity tests compare against these exact files).
(cd "$repo_root/external/LION/pcdet/ops/mamba" && MAMBA_FORCE_BUILD=TRUE "$PY" setup.py install)

git -C "$repo_root/external/LION" diff --quiet HEAD || die "Build modified tracked LION files"
cd "$repo_root"
"$PY" -c 'import spconv.pytorch, torch_scatter, mamba_ssm, causal_conv1d, pcdet; from pcdet.datasets import KittiDataset; from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils; from pcdet.ops.pointnet2.pointnet2_stack import voxel_query_utils; print("imports OK")'
"$PY" -m pip check
"$PY" -m lion_m1plus.envcheck.check --mode cuda
printf '\nGPU environment ready. Activate with: conda activate "%s"\n' "$env_prefix"
