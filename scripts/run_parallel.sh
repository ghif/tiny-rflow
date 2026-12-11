#!/usr/bin/env bash
set -euo pipefail

# Launch Colab TPU training in the background (syncing artefacts locally)
# while running local Apple Silicon (MPS) training in the foreground.
#
# Usage:
#   bash scripts/run_parallel.sh [extra args passed to train.py on Colab]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

echo "Starting Colab TPU training in background..."
bash scripts/run_colab_tpu.sh --bg "$@"

echo ""
echo "Starting local MPS training in foreground (torch-env)..."
conda run --no-capture-output -n torch-env python scripts/train.py --config configs/svhn_mps.yaml
