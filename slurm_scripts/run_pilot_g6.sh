#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --exclusive
#SBATCH --job-name=neurips-pilot-g6

# Run canonical hard-collision G6 pairs (10 pairs × 5 seeds = 50 records) on one node.
# GPU 0 handles worker 0 (seeds 42, 1, 3) and GPU 1 handles worker 1 (seeds 2, 4).
# Representative paper pair: group6_coherent_collision/a_cat__x__a_dog
#
# Submit:
#   sbatch slurm_scripts/run_pilot_g6.sh

set -euo pipefail

# When Slurm executes a batch script it may copy it into a spool directory
# (for example /var/lib/slurm/slurmd), so BASH_SOURCE no longer points at the
# repository checkout. Prefer the submit directory, which is the repo root in
# the documented invocation.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  NEURIPS_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$NEURIPS_ROOT"

PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds}"
CONDA_ENV="${CONDA_ENV:-jaxstack}"
SEEDS="${SEEDS:-42 1 2 3 4}"
GRID_SEED="${GRID_SEED:-42}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"

# Canonical G6 hard-collision roster used by the paper-facing pipeline.
# These pairs are intended to force same-slot / same-identity competition,
# not merely visually compatible near-neighbor composition.
G6_PAIRS=(
  "group6_coherent_collision/a_cat__x__a_dog"
  "group6_coherent_collision/a_lion__x__a_horse"
  "group6_coherent_collision/a_cow__x__a_horse"
  "group6_coherent_collision/a_lion__x__a_dog"
  "group6_coherent_collision/a_tiger__x__a_dog"
  "group6_coherent_collision/a_cat__x__a_horse"
  "group6_coherent_collision/a_wolf__x__a_horse"
  "group6_coherent_collision/a_cat__x__a_lion"
  "group6_coherent_collision/a_dog__x__a_horse"
  "group6_coherent_collision/a_mug__x__a_wine_glass"
)

mkdir -p "${PILOT_DIR}/logs"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH. Load your module or adjust PATH." >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

if ! python - <<'PY' >/dev/null 2>&1
import importlib.util
import sys
sys.exit(0 if importlib.util.find_spec("open_clip") else 1)
PY
then
  echo "Missing Python dependency 'open_clip' in conda env '${CONDA_ENV}'." >&2
  echo "Install with: conda activate ${CONDA_ENV} && pip install open-clip-torch" >&2
  exit 1
fi

LOG_0="${PILOT_DIR}/logs/g6_worker_0.log"
LOG_1="${PILOT_DIR}/logs/g6_worker_1.log"

echo "[$(date '+%F %T')] G6 pilot start host=$(hostname) pairs=${#G6_PAIRS[@]}" | tee -a "$LOG_0"

# GPU 0 — worker 0 of 2
CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    --pairs "${G6_PAIRS[@]}" \
    --output-dir "$PILOT_DIR" \
    --seeds ${SEEDS} \
    --grid-seed "$GRID_SEED" \
    --num-inference-steps "$NUM_INFERENCE_STEPS" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --num-workers 2 \
    --worker-index 0 \
    --keep-clip-on-gpu \
    >> "$LOG_0" 2>&1 &
PID_0=$!

# GPU 1 — worker 1 of 2
CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    --pairs "${G6_PAIRS[@]}" \
    --output-dir "$PILOT_DIR" \
    --seeds ${SEEDS} \
    --grid-seed "$GRID_SEED" \
    --num-inference-steps "$NUM_INFERENCE_STEPS" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --num-workers 2 \
    --worker-index 1 \
    --keep-clip-on-gpu \
    >> "$LOG_1" 2>&1 &
PID_1=$!

EC=0
wait "$PID_0" || EC=1
wait "$PID_1" || EC=1

if [[ "$EC" -ne 0 ]]; then
  echo "[$(date '+%F %T')] One or more G6 workers failed." >&2
  exit "$EC"
fi

echo "[$(date '+%F %T')] Completed G6 pilot run (10 pairs × 5 seeds)."
