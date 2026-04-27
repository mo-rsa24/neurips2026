#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --job-name=gap

# Run G1-G5 pairs across 3 nodes (mscluster107/108/109), 2 GPU workers each.
# Each node handles 2 of the 6 total workers (NODE_INDEX=0/1/2).
#
# Submit on each node:
#   NODE_INDEX=0 sbatch slurm_scripts/run_pilot.sh   # node107
#   NODE_INDEX=1 sbatch slurm_scripts/run_pilot.sh   # node108
#   NODE_INDEX=2 sbatch slurm_scripts/run_pilot.sh   # node109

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

NODE_INDEX="${NODE_INDEX:?NODE_INDEX must be set to 0, 1, or 2}"
if [[ "$NODE_INDEX" -lt 0 || "$NODE_INDEX" -gt 2 ]]; then
  echo "NODE_INDEX must be 0, 1, or 2 (got $NODE_INDEX)" >&2
  exit 1
fi

PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds}"
CONDA_ENV="${CONDA_ENV:-jaxstack}"
SEEDS="${SEEDS:-42 1 2 3 4}"
GRID_SEED="${GRID_SEED:-42}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
ROSTER_MANIFEST="${ROSTER_MANIFEST:-${NEURIPS_ROOT}/manifests/sdxl_paper_roster.json}"

WORKER_A=$(( NODE_INDEX * 2 ))
WORKER_B=$(( NODE_INDEX * 2 + 1 ))
NUM_WORKERS=6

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

mapfile -t ROSTER_PAIRS < <(
  python - "$ROSTER_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
payload = json.loads(manifest_path.read_text())
allowed_groups = {
    "group1_cooccurrence",
    "group2_factorization",
    "group3_role_separable_object_scene",
    "group4_dual_object_composition",
    "group5_concept_prior_entanglement",
}

for group in payload.get("groups", []):
    if group.get("taxonomy_group_key") not in allowed_groups:
        continue
    for pair in group.get("selected_pairs", []):
        slug = pair.get("qualitative_pair_slug")
        if slug:
            print(f"{group['taxonomy_group_key']}/{slug}")
PY
)

if [[ "${#ROSTER_PAIRS[@]}" -eq 0 ]]; then
  echo "No G1-G5 roster pairs found in ${ROSTER_MANIFEST}" >&2
  exit 1
fi

LOG_A="${PILOT_DIR}/logs/worker_${WORKER_A}.log"
LOG_B="${PILOT_DIR}/logs/worker_${WORKER_B}.log"

echo "[$(date '+%F %T')] node_index=${NODE_INDEX} workers=${WORKER_A},${WORKER_B} host=$(hostname)" | tee -a "$LOG_A"

# GPU 0 — worker WORKER_A
CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    --pairs "${ROSTER_PAIRS[@]}" \
    --output-dir "$PILOT_DIR" \
    --seeds ${SEEDS} \
    --grid-seed "$GRID_SEED" \
    --num-inference-steps "$NUM_INFERENCE_STEPS" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --num-workers "$NUM_WORKERS" \
    --worker-index "$WORKER_A" \
    --keep-clip-on-gpu \
    >> "$LOG_A" 2>&1 &
PID_A=$!

# GPU 1 — worker WORKER_B
CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
  python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
    --pairs "${ROSTER_PAIRS[@]}" \
    --output-dir "$PILOT_DIR" \
    --seeds ${SEEDS} \
    --grid-seed "$GRID_SEED" \
    --num-inference-steps "$NUM_INFERENCE_STEPS" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --num-workers "$NUM_WORKERS" \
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

echo "[$(date '+%F %T')] Completed G1-G5 pilot work on node_index=${NODE_INDEX} (workers ${WORKER_A},${WORKER_B})."
