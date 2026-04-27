#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --job-name=sdipc_repair

# Repairs all 300 pair-dirs that have poe.png but are missing pstar_sdipc.png.
# Run two workers in parallel (one per GPU) on a single node.
#
# Submit:
#   sbatch slurm_scripts/repair_sdipc.sh

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  NEURIPS_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$NEURIPS_ROOT"

PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds}"
CONDA_ENV="${CONDA_ENV:-jaxstack}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

mkdir -p "${PILOT_DIR}/logs"
LOG_0="${PILOT_DIR}/logs/repair_sdipc_worker_0.log"
LOG_1="${PILOT_DIR}/logs/repair_sdipc_worker_1.log"

echo "[$(date '+%F %T')] Starting SDIPC repair on $(hostname)" | tee -a "$LOG_0"

# GPU 0 — worker 0
CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/repair_sdipc_pass.py" \
    --num-workers 2 \
    --worker-index 0 \
    --keep-clip-on-gpu \
    >> "$LOG_0" 2>&1 &
PID_0=$!

# GPU 1 — worker 1
CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/repair_sdipc_pass.py" \
    --num-workers 2 \
    --worker-index 1 \
    --keep-clip-on-gpu \
    >> "$LOG_1" 2>&1 &
PID_1=$!

EC=0
wait "$PID_0" || EC=1
wait "$PID_1" || EC=1

echo "[$(date '+%F %T')] SDIPC repair complete (exit code $EC)" | tee -a "$LOG_0"
exit "$EC"
