#!/usr/bin/env bash
set -euo pipefail

# Run Conditional Rectified Flow training and NFE comparison sampling for
# SVHN and MNIST directly on a Google Cloud TPU VM (TorchTPU / torch_tpu).
#
# Usage:
#   bash scripts/run_cloud_tpu.sh [--bg] [extra train.py args, e.g. --epochs 10 --max-steps 50]
#
# Environment variables:
#   PYTHON_BIN     Python executable (default: python3)
#   DATASETS       Space-separated datasets to run (default: "svhn mnist")
#   DATA_DIR       Dataset cache directory (default: ./data)
#   SKIP_INSTALL   1 to skip pip dependency installation (default: 0)
#   RUN_SAMPLE     1 to run sample.py after training each dataset (default: 1)

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASETS="${DATASETS:-svhn mnist}"
DATA_DIR="${DATA_DIR:-./data}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
RUN_SAMPLE="${RUN_SAMPLE:-1}"
LOG_DIR="./logs"
LOG_FILE="${LOG_DIR}/cloud_tpu.log"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [[ "${1:-}" == "--bg" ]]; then
  shift
  mkdir -p "${LOG_DIR}"
  nohup bash "${BASH_SOURCE[0]}" "$@" >"${LOG_FILE}" 2>&1 &
  BG_PID=$!
  echo "Launched Cloud TPU VM job in background:"
  echo "  pid:      ${BG_PID}"
  echo "  datasets: ${DATASETS}"
  echo "  log:      ${LOG_FILE}"
  exit 0
fi

if [[ "${SKIP_INSTALL}" != "1" ]]; then
  echo "[1/4] Checking dependencies..."
  "${PYTHON_BIN}" -m pip install -q -r requirements.txt
  if ! "${PYTHON_BIN}" -c "import torch_tpu" >/dev/null 2>&1; then
    echo "Installing torch_tpu..."
    "${PYTHON_BIN}" -m pip install -q torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
  fi
else
  echo "[1/4] Skipping dependency installation (SKIP_INSTALL=1)."
fi

echo "[2/4] Verifying TorchTPU device..."
"${PYTHON_BIN}" -c "import torch; from rflow.device import get_device; dev = get_device('tpu'); x = torch.empty(1, device=dev); print(f'TPU ready: {dev} ({x.device})')"

echo "[3/4] Preparing datasets (${DATASETS}) in ${DATA_DIR}..."
for ds in ${DATASETS}; do
  "${PYTHON_BIN}" -u scripts/prepare_data.py --dataset "${ds}" --data-dir "${DATA_DIR}" --splits train test
done

echo "[4/4] Running training and NFE sampling..."
for ds in ${DATASETS}; do
  config="configs/${ds}_tpu.yaml"
  out_dir="./outputs/${ds}_tpu"
  ds_upper="$(printf '%s' "${ds}" | tr '[:lower:]' '[:upper:]')"

  if [[ ! -f "${config}" ]]; then
    echo "ERROR: Config not found: ${config}" >&2
    exit 1
  fi

  echo "=== Training ${ds_upper} (${config}) ==="
  "${PYTHON_BIN}" -u scripts/train.py \
    --config "${config}" \
    --data-dir "${DATA_DIR}" \
    --out-dir "${out_dir}" \
    "$@"

  if [[ "${RUN_SAMPLE}" == "1" ]]; then
    ckpt="${out_dir}/ckpt_1rf.pt"
    if [[ ! -f "${ckpt}" ]]; then
      echo "ERROR: Expected checkpoint not found: ${ckpt}" >&2
      exit 1
    fi
    echo "=== Generating NFE comparison grid for ${ds_upper} ==="
    "${PYTHON_BIN}" -u scripts/sample.py \
      --checkpoint "${ckpt}" \
      --out "${out_dir}/nfe_comparison.png" \
      --device tpu \
      --dtype bf16 \
      --compile
  fi
done

echo "All Cloud TPU VM runs complete."
