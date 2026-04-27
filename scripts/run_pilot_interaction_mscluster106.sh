#!/usr/bin/env bash

set -euo pipefail

NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NEURIPS_ROOT"

source "$NEURIPS_ROOT/scripts/pilot_interaction_env.sh"

mkdir -p "${PILOT_DIR}/logs"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

mapfile -t COMMON_ARGS < <(interaction_common_args)

LOG_4="${PILOT_DIR}/logs/interaction_worker_4.log"
LOG_5="${PILOT_DIR}/logs/interaction_worker_5.log"

echo "[$(date '+%F %T')] host=$(hostname) starting direct workers 4,5" | tee -a "$LOG_4"

CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    "${COMMON_ARGS[@]}" \
    --worker-index 4 \
    --keep-clip-on-gpu \
    >> "$LOG_4" 2>&1 &
PID_4=$!

CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    "${COMMON_ARGS[@]}" \
    --worker-index 5 \
    --keep-clip-on-gpu \
    >> "$LOG_5" 2>&1 &
PID_5=$!

echo "Started workers on $(hostname): PID4=${PID_4} PID5=${PID_5}"
echo "Logs:"
echo "  $LOG_4"
echo "  $LOG_5"
echo "Use 'wait ${PID_4} ${PID_5}' in this shell, or run under nohup/tmux if desired."

wait "$PID_4"
wait "$PID_5"
