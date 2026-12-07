#!/usr/bin/env bash
# Create/reuse this project's isolated CPU environment. Never installs CUDA ops.
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-cpu}"
if [[ $# -gt 1 ]]; then
    echo "Usage: scripts/setup_env.sh [cpu|--check-cuda]" >&2
    exit 2
fi
if [[ "$mode" == "--check-cuda" ]]; then
    cd "$repo_root"
    exec "${PYTHON:-python3}" -m lion_m1plus.envcheck.check --mode cuda
fi
if [[ "$mode" != "cpu" ]]; then
    echo "Usage: scripts/setup_env.sh [cpu|--check-cuda]" >&2
    exit 2
fi
conda_bin="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_bin" ]]; then
    echo "Conda is required to create a separate Python 3.10 environment." >&2
    exit 1
fi
env_prefix="$repo_root/.venv-cpu"
marker="$env_prefix/.lion-m1plus-cpu"
if [[ -e "$env_prefix" ]]; then
    if [[ ! -f "$marker" || ! -x "$env_prefix/bin/python" ]]; then
        echo "Refusing to modify an existing, unrecognized environment: $env_prefix" >&2
        exit 1
    fi
else
    # Keep downloaded packages in the project cache, not an existing environment.
    CONDA_PKGS_DIRS="$repo_root/.cache/conda" "$conda_bin" create --yes \
        --prefix "$env_prefix" --override-channels --channel conda-forge \
        python=3.10 pip=24.0
    touch "$marker"
fi
"$env_prefix/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Expected Python 3.10"'
# Pin the installer too: old torch ARM wheels have inconsistent internal tags
# rejected by pip26 despite native ARM binaries. Keep original wheel untouched.
"$env_prefix/bin/python" -m pip install pip==24.0
if [[ "$(uname -s)" == "Linux" ]]; then
    # A CPU environment must not accidentally download the CUDA torch wheel.
    "$env_prefix/bin/python" -m pip install torch==2.1.0 \
        --index-url https://download.pytorch.org/whl/cpu
fi
"$env_prefix/bin/python" -m pip install -r "$repo_root/requirements-cpu.txt"
cd "$repo_root"
"$env_prefix/bin/python" -m pip check
"$env_prefix/bin/python" -m lion_m1plus.envcheck.check --mode cpu
printf '\nActivate with: conda activate "%s"\n' "$env_prefix"
