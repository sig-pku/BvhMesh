#!/usr/bin/env bash
set -euo pipefail

# One-click environment setup for BVHMesh.
# Usage:
#   bash setup.sh                  # create conda env `bvhmesh` (CUDA 12.8) and install all deps
#   bash setup.sh --cuda 12.4      # target CUDA 12.4 (or 12.8 / 13.0)
#   bash setup.sh --no-new-env     # install into the currently active Python environment

ENV_NAME="bvhmesh"
NEW_ENV=true
CUDA_TARGET="12.8"

usage() {
  cat <<'EOF'
Usage: bash setup.sh [OPTIONS]

Default (no flags): creates a Python 3.10 conda environment (`bvhmesh`) and
installs PyTorch (CUDA 12.8), Python requirements, utils3d, flash-attn, and
nvdiffrast.

Options:
  -h, --help              Show this help message and exit
  --env-name <name>       Conda environment name (default: bvhmesh)
  --no-new-env            Install into the currently active Python environment
  --cuda <12.4|12.8|13.0> CUDA target for PyTorch wheels (default: 12.8)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --env-name) ENV_NAME="$2"; shift 2 ;;
    --no-new-env) NEW_ENV=false; shift ;;
    --cuda) CUDA_TARGET="$2"; shift 2 ;;
    *) echo "[SETUP] Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$NEW_ENV" == true ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "[SETUP] conda not found in PATH. Install Miniconda/Anaconda or pass --no-new-env." >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[SETUP] Conda environment '$ENV_NAME' already exists; activating it."
  else
    conda create -n "$ENV_NAME" python=3.10 -y
  fi
  conda activate "$ENV_NAME"

  case "$CUDA_TARGET" in
    12.4)
      pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
      ;;
    12.8)
      pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
      ;;
    13.0)
      pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
      ;;
    *)
      echo "[SETUP] Unsupported --cuda value: $CUDA_TARGET (expected 12.4, 12.8, or 13.0)" >&2
      exit 1
      ;;
  esac
fi

PYTORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
PLATFORM=$(python -c "import torch; print('cuda' if torch.cuda.is_available() and torch.version.cuda else 'cpu')")
CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda or 'none')")
echo "[SYSTEM] Python: $(python --version), PyTorch: $PYTORCH_VERSION, Platform: $PLATFORM (CUDA $CUDA_VERSION)"

pip install -r "$SCRIPT_DIR/requirements.txt"
pip install "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

if [[ "$PLATFORM" == "cuda" ]]; then
  pip install flash-attn --no-build-isolation
  pip install "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation
else
  echo "[SETUP] Skipping flash-attn and nvdiffrast on non-CUDA platform."
fi

echo "[SETUP] Done. Activate with: conda activate $ENV_NAME"
