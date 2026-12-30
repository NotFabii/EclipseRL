#!/usr/bin/env bash
# EclipseRL v3.1 startup script for RunPod / Vast.ai PyTorch CUDA containers.
#
# Installs or updates eclipse-rl, wires /workspace/collision_meshes when present,
# optionally launches background training via AUTO_TRAIN_ARGS, and starts the
# EclipseRL Web Control Panel on 0.0.0.0:${PORT:-8000}.
#
# Environment variables (all optional):
#   PORT               Web Control Panel port (default: 8000)
#   HOST               Bind address (default: 0.0.0.0)
#   WORKSPACE_DIR      Persistent volume root (default: /workspace)
#   ECLIPSE_MESHES     Collision meshes directory (default: /workspace/collision_meshes if present)
#   RUNS_DIR           Directory for checkpoints and logs (default: /workspace/runs)
#   ECLIPSE_PACKAGE    PyPI spec to install (default: eclipse-rl[rlbot,tensorboard])
#   ECLIPSE_WHEEL_URL  Direct URL to a prebuilt GitHub Release .whl (overrides ECLIPSE_PACKAGE)
#   SKIP_PIP_INSTALL   Set to 1 to skip pip install/upgrade on container boot
#   TENSORBOARD_PORT   If set (e.g. 6006), launches TensorBoard pointing at RUNS_DIR
#   AUTO_TRAIN_ARGS    Optional CLI arguments for automatic background training, e.g.:
#                        AUTO_TRAIN_ARGS="--mode soccar --preset balanced --steps 100M"
#   AUTO_TRAIN_SCRIPT  Training script for AUTO_TRAIN_ARGS (default: examples/starter_bot.py)
#   ECLIPSE_REPO_DIR   Local repo checkout for examples/ scripts (default: /workspace/EclipseRL)

set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
RUNS_DIR="${RUNS_DIR:-${WORKSPACE_DIR}/runs}"
ECLIPSE_PACKAGE="${ECLIPSE_PACKAGE:-eclipse-rl[rlbot,tensorboard]}"
ECLIPSE_WHEEL_URL="${ECLIPSE_WHEEL_URL:-}"
SKIP_PIP_INSTALL="${SKIP_PIP_INSTALL:-0}"
TENSORBOARD_PORT="${TENSORBOARD_PORT:-}"
AUTO_TRAIN_ARGS="${AUTO_TRAIN_ARGS:-}"
AUTO_TRAIN_SCRIPT="${AUTO_TRAIN_SCRIPT:-examples/starter_bot.py}"
ECLIPSE_REPO_DIR="${ECLIPSE_REPO_DIR:-${WORKSPACE_DIR}/EclipseRL}"

log() {
    printf '[eclipse-rl] %s\n' "$*"
}

PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
    log "ERROR: python3/python not found in PATH."
    exit 1
fi

log "Using Python: $("${PYTHON_BIN}" --version 2>&1) (${PYTHON_BIN})"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
    log "WARNING: nvidia-smi not found. EclipseRL requires an NVIDIA CUDA GPU."
fi

if [[ "${SKIP_PIP_INSTALL}" != "1" ]]; then
    if [[ -n "${ECLIPSE_WHEEL_URL}" ]]; then
        log "Installing EclipseRL from wheel URL: ${ECLIPSE_WHEEL_URL}"
        "${PYTHON_BIN}" -m pip install --no-cache-dir --upgrade "${ECLIPSE_WHEEL_URL}"
    else
        log "Installing/updating ${ECLIPSE_PACKAGE}..."
        "${PYTHON_BIN}" -m pip install --no-cache-dir --upgrade "${ECLIPSE_PACKAGE}"
    fi
else
    log "SKIP_PIP_INSTALL=1 set; skipping pip install."
fi

mkdir -p "${RUNS_DIR}"

# Auto-detect persistent collision meshes under /workspace/collision_meshes
DEFAULT_MESHES="${WORKSPACE_DIR}/collision_meshes"
if [[ -z "${ECLIPSE_MESHES:-}" && -d "${DEFAULT_MESHES}" ]]; then
    export ECLIPSE_MESHES="${DEFAULT_MESHES}"
fi

if [[ -n "${ECLIPSE_MESHES:-}" && -d "${ECLIPSE_MESHES}" ]]; then
    log "Mounted collision meshes: ${ECLIPSE_MESHES}"
else
    log "No collision meshes found at ${DEFAULT_MESHES}."
    log "Upload soccar/*.cmf to ${DEFAULT_MESHES} (or set ECLIPSE_MESHES) for Soccar/Heatseeker/Snowday/Rumble."
    log "Procedural Hoops and Dropshot work without uploaded meshes."
    ECLIPSE_MESHES=""
fi

CHILD_PIDS=()
cleanup() {
    for pid in "${CHILD_PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT INT TERM

if [[ -n "${TENSORBOARD_PORT}" ]]; then
    if "${PYTHON_BIN}" -c "import tensorboard" >/dev/null 2>&1; then
        log "Starting TensorBoard on ${HOST}:${TENSORBOARD_PORT} (logdir: ${RUNS_DIR})..."
        "${PYTHON_BIN}" -m tensorboard.main \
            --logdir "${RUNS_DIR}" \
            --host "${HOST}" \
            --port "${TENSORBOARD_PORT}" \
            >"${RUNS_DIR}/tensorboard.log" 2>&1 &
        CHILD_PIDS+=("$!")
    else
        log "WARNING: TENSORBOARD_PORT=${TENSORBOARD_PORT} set, but tensorboard is not installed."
    fi
fi

if [[ -n "${AUTO_TRAIN_ARGS}" ]]; then
    SCRIPT_PATH="${AUTO_TRAIN_SCRIPT}"
    if [[ ! -f "${SCRIPT_PATH}" && -f "${ECLIPSE_REPO_DIR}/${AUTO_TRAIN_SCRIPT}" ]]; then
        SCRIPT_PATH="${ECLIPSE_REPO_DIR}/${AUTO_TRAIN_SCRIPT}"
    fi
    if [[ ! -f "${SCRIPT_PATH}" ]]; then
        log "Cloning EclipseRL repository into ${ECLIPSE_REPO_DIR} for ${AUTO_TRAIN_SCRIPT}..."
        git clone --depth 1 https://github.com/NotFabii/EclipseRL.git "${ECLIPSE_REPO_DIR}"
        SCRIPT_PATH="${ECLIPSE_REPO_DIR}/${AUTO_TRAIN_SCRIPT}"
    fi

    # Split AUTO_TRAIN_ARGS safely into an array
    # shellcheck disable=SC2206
    EXTRA_ARGS=(${AUTO_TRAIN_ARGS})
    CMD=("${PYTHON_BIN}" "${SCRIPT_PATH}")
    if [[ -n "${ECLIPSE_MESHES}" && " ${AUTO_TRAIN_ARGS} " != *" --meshes "* ]]; then
        CMD+=(--meshes "${ECLIPSE_MESHES}")
    fi
    if [[ " ${AUTO_TRAIN_ARGS} " != *" --out "* ]]; then
        CMD+=(--out "${RUNS_DIR}/auto_train")
    fi
    CMD+=("${EXTRA_ARGS[@]}")

    log "Starting background auto-training: ${CMD[*]}"
    "${CMD[@]}" >"${RUNS_DIR}/auto_train.log" 2>&1 &
    CHILD_PIDS+=("$!")
    log "Auto-training PID=${CHILD_PIDS[-1]}, log=${RUNS_DIR}/auto_train.log"
fi

UI_CMD=(
    "${PYTHON_BIN}" -m eclipse_rl.ui
    --host "${HOST}"
    --port "${PORT}"
    --runs-dir "${RUNS_DIR}"
    --no-browser
)
if [[ -n "${ECLIPSE_MESHES}" ]]; then
    UI_CMD+=(--meshes "${ECLIPSE_MESHES}")
fi

log "Starting EclipseRL Web Control Panel on http://${HOST}:${PORT}"
exec "${UI_CMD[@]}"
