#!/usr/bin/env bash
set -euo pipefail

# Run Conditional Rectified Flow SVHN training on Google Colab TPU via `colab` CLI,
# syncing all artefacts (checkpoints, samples, CSVs, plots, logs) back to local disk.
#
# Usage:
#   bash scripts/run_colab_tpu.sh [--bg] [extra train.py args, e.g. --epochs 10]
#
# Environment variables:
#   COLAB_SESSION   Session name (default: rflow-tpu)
#   COLAB_TPU       TPU type: v5e1 | v6e1 (default: v5e1)
#   COLAB_GPU       If set (e.g. L4, T4, A100), provision GPU instead of TPU
#   COLAB_CONFIG    Config YAML path relative to repo root (default: configs/svhn_tpu.yaml)
#   LOCAL_OUT       Local artefact directory (default: ./outputs/<COLAB_SESSION>)
#   SYNC_INTERVAL   Seconds between artefact syncs (default: 60)
#   STOP_ON_FINISH  1 to stop Colab session after final sync, 0 to keep (default: 1)

SESSION="${COLAB_SESSION:-rflow-tpu}"
TPU_TYPE="${COLAB_TPU:-v5e1}"
GPU_TYPE="${COLAB_GPU:-}"
CONFIG="${COLAB_CONFIG:-configs/svhn_tpu.yaml}"
LOCAL_OUT="${LOCAL_OUT:-./outputs/${SESSION}}"
SYNC_INTERVAL="${SYNC_INTERVAL:-60}"
STOP_ON_FINISH="${STOP_ON_FINISH:-1}"
REMOTE_DIR="/content/rflow"
BUNDLE="/tmp/rflow_colab_${SESSION}.tar.gz"
LOG_DIR="./logs"
LOG_FILE="${LOG_DIR}/${SESSION}.log"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [[ "${1:-}" == "--bg" ]]; then
  shift
  mkdir -p "${LOG_DIR}"
  nohup bash "${BASH_SOURCE[0]}" "$@" >"${LOG_FILE}" 2>&1 &
  BG_PID=$!
  echo "Launched Colab TPU job in background:"
  echo "  session:   ${SESSION} (${TPU_TYPE})"
  echo "  pid:       ${BG_PID}"
  echo "  log:       ${LOG_FILE}"
  echo "  artefacts: ${LOCAL_OUT}"
  exit 0
fi

sync_artefacts() {
  mkdir -p "${LOCAL_OUT}"
  colab exec -s "${SESSION}" --timeout 120 <<PY >/dev/null 2>&1 || return 1
import os, subprocess
os.makedirs("/content/rflow/outputs", exist_ok=True)
cmd = ["tar", "-czf", "/content/rflow_outputs_${SESSION}.tar.gz", "-C", "/content/rflow/outputs", "."]
if os.path.exists("/content/rflow/train.log"):
    cmd = ["tar", "-czf", "/content/rflow_outputs_${SESSION}.tar.gz", "-C", "/content/rflow", "outputs", "train.log"]
subprocess.run(cmd, check=True)
PY
  colab download -s "${SESSION}" "/content/rflow_outputs_${SESSION}.tar.gz" "${LOCAL_OUT}/rflow_outputs.tar.gz" >/dev/null 2>&1 || return 1
  tar -xzf "${LOCAL_OUT}/rflow_outputs.tar.gz" -C "${LOCAL_OUT}" >/dev/null 2>&1 || return 1
  rm -f "${LOCAL_OUT}/rflow_outputs.tar.gz"
}

ACCEL_LABEL="${GPU_TYPE:-${TPU_TYPE}}"
echo "[1/5] Ensuring Colab session '${SESSION}' (${ACCEL_LABEL})..."
STATUS_OUT="$(colab status -s "${SESSION}" 2>&1 || true)"
if [[ "${STATUS_OUT}" == *"not found"* ]] || ! colab status -s "${SESSION}" >/dev/null 2>&1; then
  if [[ -n "${GPU_TYPE}" ]]; then
    colab new -s "${SESSION}" --gpu "${GPU_TYPE}"
  else
    colab new -s "${SESSION}" --tpu "${TPU_TYPE}"
  fi
fi

echo "[2/5] Packaging and uploading code to ${REMOTE_DIR}..."
tar -czf "${BUNDLE}" \
  rflow/__init__.py rflow/device.py rflow/flow.py rflow/model.py \
  configs/*.yaml train.py sample.py plot.py requirements.txt
colab upload -s "${SESSION}" "${BUNDLE}" "/content/rflow_colab_${SESSION}.tar.gz"
rm -f "${BUNDLE}"

echo "[3/5] Extracting bundle and installing dependencies on Colab..."
colab exec -s "${SESSION}" --timeout 600 <<PY
import os, subprocess
os.makedirs("${REMOTE_DIR}", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/rflow_colab_${SESSION}.tar.gz", "-C", "${REMOTE_DIR}"], check=True)
subprocess.run(["pip", "install", "-q", "-r", "${REMOTE_DIR}/requirements.txt"], check=True)
if not "${GPU_TYPE}":
    subprocess.run(
        ["pip", "install", "-q", "torch_tpu", "--extra-index-url", "https://download.pytorch.org/whl/cpu"],
        check=True,
    )
print("Colab environment ready.", flush=True)
PY

echo "[4/5] Starting detached remote training (train.py --config ${CONFIG} $*)..."
EXTRA_ARGS="$*"
colab exec -s "${SESSION}" --timeout 120 <<PY
import shlex, subprocess
args = shlex.split("""${EXTRA_ARGS}""")
cmd = ["python3", "-u", "train.py", "--config", "${CONFIG}"] + args
shell_cmd = (
    "nohup " + " ".join(shlex.quote(c) for c in cmd) +
    " > ${REMOTE_DIR}/train.log 2>&1; echo \$? > ${REMOTE_DIR}/train.exit"
)
proc = subprocess.Popen(["bash", "-lc", shell_cmd], cwd="${REMOTE_DIR}", start_new_session=True)
with open("${REMOTE_DIR}/train.pid", "w") as f:
    f.write(str(proc.pid))
print(f"Remote training started (pid={proc.pid})", flush=True)
PY

echo "[5/5] Syncing artefacts every ${SYNC_INTERVAL}s to ${LOCAL_OUT}..."
while true; do
  sleep "${SYNC_INTERVAL}"
  STATUS="$(colab exec -s "${SESSION}" --timeout 60 <<PY
import os
pid_file = "${REMOTE_DIR}/train.pid"
exit_file = "${REMOTE_DIR}/train.exit"
if os.path.exists(exit_file):
    print("DONE:" + open(exit_file).read().strip())
elif os.path.exists(pid_file):
    pid = open(pid_file).read().strip()
    alive = os.path.exists(f"/proc/{pid}")
    print("RUNNING" if alive else "DONE:unknown")
else:
    print("DONE:missing")
PY
)"
  sync_artefacts || true
  if [[ "${STATUS}" == DONE:* ]]; then
    EXIT_CODE="${STATUS#DONE:}"
    echo "Remote training finished (exit=${EXIT_CODE}). Final artefacts synced to ${LOCAL_OUT}."
    break
  fi
  echo "[$(date +%H:%M:%S)] Remote training still running; synced latest artefacts to ${LOCAL_OUT}."
done

if [[ "${STOP_ON_FINISH}" == "1" ]]; then
  echo "Stopping Colab session '${SESSION}'..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
fi
