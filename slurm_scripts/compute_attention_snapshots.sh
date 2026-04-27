#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --job-name=attn_snapshots

# Recompute monolithic cross-attention snapshots for G1 and G6 representative pairs.
# Uses UP-layer only aggregation + proper CFG + correct latent save order.
#
# Submit:
#   sbatch slurm_scripts/compute_attention_snapshots.sh
#
# To force recompute (overwrite cached files):
#   OVERWRITE=1 sbatch slurm_scripts/compute_attention_snapshots.sh

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  NEURIPS_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$NEURIPS_ROOT"

PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds}"
CONDA_ENV="${CONDA_ENV:-jaxstack}"
GROUPS="${GROUPS:-group1_cooccurrence group6_coherent_collision}"
SEEDS="${SEEDS:-42 1 2 3 4}"
OVERWRITE="${OVERWRITE:-0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

EXTRA_ARGS=""
if [[ "$OVERWRITE" == "1" ]]; then
  EXTRA_ARGS="--overwrite"
fi

echo "[$(date '+%F %T')] Starting attention snapshot recompute on $(hostname)"
echo "  pilot_dir: ${PILOT_DIR}"
echo "  groups: ${GROUPS}"
echo "  seeds: ${SEEDS}"
echo "  overwrite: ${OVERWRITE}"

CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python scripts/compute_attention_snapshots.py \
    --pilot-dir "${PILOT_DIR}" \
    --groups ${GROUPS} \
    --seeds ${SEEDS} \
    --device cuda \
    --dtype float16 \
    ${EXTRA_ARGS}

echo "[$(date '+%F %T')] Done."
