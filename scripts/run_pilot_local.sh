#!/usr/bin/env bash
# Local-machine pilot launcher for the 6 groups x 3 pairs x 3 seeds scope.
#
# Drives scripts/run_taxonomy_with_sdipc.py on the local machine using the
# trimmed manifest manifests/sdxl_paper_roster_pilot_6x3x3.json. No SLURM
# directives, no cluster-only paths.
#
# This is the local-development counterpart to slurm_scripts/run_pilot.sh and
# slurm_scripts/run_pilot_g6.sh. The cluster scripts and their broader scope
# are preserved at git tag cluster-pilot-5seeds-baseline.
#
# Usage:
#   bash scripts/run_pilot_local.sh
#
# Environment knobs:
#   PILOT_DIR             default: $NEURIPS_ROOT/experiments/pilot_6x3x3
#   ROSTER_MANIFEST       default: $NEURIPS_ROOT/manifests/sdxl_paper_roster_pilot_6x3x3.json
#   CONDA_ENV             default: jaxstack (set to "" to skip activation)
#   SEEDS                 default: "42 1 2"
#   GRID_SEED             default: 42
#   NUM_INFERENCE_STEPS   default: 50
#   GUIDANCE_SCALE        default: 7.5
#   NUM_WORKERS           default: 1   (set 2 to fork two GPU workers)
#   GPU_IDS               default: "0" ("0 1" when NUM_WORKERS=2)

set -euo pipefail

NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NEURIPS_ROOT"

PILOT_DIR="${PILOT_DIR:-${NEURIPS_ROOT}/experiments/pilot_6x3x3}"
ROSTER_MANIFEST="${ROSTER_MANIFEST:-${NEURIPS_ROOT}/manifests/sdxl_paper_roster_pilot_6x3x3.json}"
CONDA_ENV="${CONDA_ENV-jaxstack}"
SEEDS="${SEEDS:-42 1 2}"
GRID_SEED="${GRID_SEED:-42}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
NUM_WORKERS="${NUM_WORKERS:-1}"
GPU_IDS="${GPU_IDS:-0}"

if [[ ! -f "$ROSTER_MANIFEST" ]]; then
  echo "Roster manifest not found: $ROSTER_MANIFEST" >&2
  exit 1
fi

mkdir -p "${PILOT_DIR}/logs"

if [[ -n "$CONDA_ENV" ]]; then
  if ! command -v micromamba >/dev/null 2>&1; then
    echo "micromamba not found in PATH. Install it or unset CONDA_ENV to skip." >&2
    exit 1
  fi
  eval "$(micromamba shell hook --shell bash)"
  micromamba activate "$CONDA_ENV"
fi

# Convert GPU_IDS string into an array.
read -r -a GPU_ARR <<<"$GPU_IDS"
if (( "${#GPU_ARR[@]}" < NUM_WORKERS )); then
  echo "GPU_IDS lists ${#GPU_ARR[@]} ids but NUM_WORKERS=$NUM_WORKERS." >&2
  exit 1
fi

PIDS=()
for (( w=0; w<NUM_WORKERS; w++ )); do
  gpu="${GPU_ARR[$w]}"
  log="${PILOT_DIR}/logs/local_worker_${w}.log"
  echo "[$(date '+%F %T')] worker=${w} gpu=${gpu} log=${log}" >&2
  CUDA_VISIBLE_DEVICES="$gpu" USE_TF=0 PYTHONUNBUFFERED=1 \
    python "${NEURIPS_ROOT}/scripts/run_taxonomy_with_sdipc.py" \
      --roster-manifest "$ROSTER_MANIFEST" \
      --output-dir "$PILOT_DIR" \
      --seeds ${SEEDS} \
      --grid-seed "$GRID_SEED" \
      --num-inference-steps "$NUM_INFERENCE_STEPS" \
      --guidance-scale "$GUIDANCE_SCALE" \
      --num-workers "$NUM_WORKERS" \
      --worker-index "$w" \
      --keep-clip-on-gpu \
      >> "$log" 2>&1 &
  PIDS+=("$!")
done

EC=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || EC=1
done

if [[ "$EC" -ne 0 ]]; then
  echo "[$(date '+%F %T')] One or more local pilot workers failed." >&2
  exit "$EC"
fi

echo "[$(date '+%F %T')] Local pilot run complete (6 groups x 3 pairs x ${SEEDS// /,} seeds)."
echo "Outputs: $PILOT_DIR"
