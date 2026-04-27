#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --job-name=interaction-gap

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  NEURIPS_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$NEURIPS_ROOT"

NODE_INDEX="${NODE_INDEX:?NODE_INDEX must be 0 or 1}"
if [[ "$NODE_INDEX" -lt 0 || "$NODE_INDEX" -gt 1 ]]; then
  echo "NODE_INDEX must be 0 or 1 (got $NODE_INDEX)" >&2
  exit 1
fi

source "$NEURIPS_ROOT/scripts/pilot_interaction_env.sh"

WORKER_A=$(( NODE_INDEX * 2 ))
WORKER_B=$(( NODE_INDEX * 2 + 1 ))

mkdir -p "${PILOT_DIR}/logs"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

LOG_A="${PILOT_DIR}/logs/interaction_worker_${WORKER_A}.log"
LOG_B="${PILOT_DIR}/logs/interaction_worker_${WORKER_B}.log"
mapfile -t COMMON_ARGS < <(interaction_common_args)

echo "[$(date '+%F %T')] host=$(hostname) node_index=${NODE_INDEX} workers=${WORKER_A},${WORKER_B}" | tee -a "$LOG_A"

CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    "${COMMON_ARGS[@]}" \
    --worker-index "$WORKER_A" \
    --keep-clip-on-gpu \
    >> "$LOG_A" 2>&1 &
PID_A=$!

CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    "${COMMON_ARGS[@]}" \
    --worker-index "$WORKER_B" \
    --keep-clip-on-gpu \
    >> "$LOG_B" 2>&1 &
PID_B=$!

EC=0
wait "$PID_A" || EC=1
wait "$PID_B" || EC=1

if [[ "$EC" -ne 0 ]]; then
  echo "[$(date '+%F %T')] One or more workers failed on node_index=${NODE_INDEX}." >&2
  exit "$EC"
fi

echo "[$(date '+%F %T')] Completed interaction-gap work on node_index=${NODE_INDEX}."
