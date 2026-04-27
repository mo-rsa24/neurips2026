#!/usr/bin/env bash
# run_vlm_eval.sh
# End-to-end launcher: VLM probes + OWL-ViT detection → regenerate figure.
#
# Usage:
#   bash scripts/run_vlm_eval.sh [--all-seeds] [--model-id <hf_id>]
#
# By default:
#   - Scores only seed 2 (the fixed representative-pair seed)
#   - Scores only the 6 representative pairs (one per group)
#   - Uses llava-hf/llava-v1.6-mistral-7b-hf
#
# Flags:
#   --all-seeds     Score all 5 pilot seeds (42 1 2 3 4) for all 60 pairs
#   --model-id ID   Override the VLM model (e.g. OpenGVLab/InternVL2-8B)
#   --no-detection  Skip the OWL-ViT detection step
#   --data-dir DIR  Override data root (default: /datasets/mmolefe/neurips2026/pilot_5seeds)
#   --out-dir DIR   Output/metrics directory (default: DATA_DIR/metrics)
#   --plot-dir DIR  Plot output directory (default: scripts/plots/out)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="/datasets/mmolefe/neurips2026/pilot_5seeds"
MODEL_ID="llava-hf/llava-v1.6-mistral-7b-hf"
ALL_SEEDS=false
RUN_DETECTION=true
SEEDS=(2)
PLOT_DIR="${SCRIPT_DIR}/plots/out"

# --- Parse flags ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all-seeds)
      ALL_SEEDS=true
      SEEDS=(42 1 2 3 4)
      shift ;;
    --model-id)
      MODEL_ID="$2"; shift 2 ;;
    --no-detection)
      RUN_DETECTION=false; shift ;;
    --data-dir)
      DATA_DIR="$2"; shift 2 ;;
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    --plot-dir)
      PLOT_DIR="$2"; shift 2 ;;
    *)
      echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

OUT_DIR="${OUT_DIR:-${DATA_DIR}/metrics}"
mkdir -p "${OUT_DIR}" "${PLOT_DIR}"

SEEDS_STR="${SEEDS[*]}"
REP_FLAG="--representative-pairs-only"
if ${ALL_SEEDS}; then
  REP_FLAG=""
fi

echo "============================================================"
echo "  VLM Probe Evaluation"
echo "  Model   : ${MODEL_ID}"
echo "  Seeds   : ${SEEDS_STR}"
echo "  Data    : ${DATA_DIR}"
echo "  Output  : ${OUT_DIR}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Step 1: VLM probe scoring
# ---------------------------------------------------------------------------
echo ""
echo "[1/3] Running VLM probe scoring ..."
python "${SCRIPT_DIR}/eval_vlm_probes.py" \
  --data-dir "${DATA_DIR}" \
  --model-id "${MODEL_ID}" \
  --conditions mono poe \
  --seeds ${SEEDS_STR} \
  ${REP_FLAG} \
  --out "${OUT_DIR}" \
  --device cuda

echo "  ✓ vlm_probe_scores.json written to ${OUT_DIR}"

# ---------------------------------------------------------------------------
# Step 2: OWL-ViT detection scoring
# ---------------------------------------------------------------------------
if ${RUN_DETECTION}; then
  echo ""
  echo "[2/3] Running OWL-ViT detection scoring ..."
  python "${SCRIPT_DIR}/eval_detection_probes.py" \
    --data-dir "${DATA_DIR}" \
    --conditions mono poe \
    --seeds ${SEEDS_STR} \
    ${REP_FLAG} \
    --out "${OUT_DIR}" \
    --device cuda

  echo "  ✓ detection_scores.json written to ${OUT_DIR}"
else
  echo ""
  echo "[2/3] Skipping detection (--no-detection flag set)"
fi

# ---------------------------------------------------------------------------
# Step 3: Regenerate the representative-pair figure
# ---------------------------------------------------------------------------
echo ""
echo "[3/3] Generating plot_representative_pair_probes_vlm.png ..."

python - <<PYEOF
import sys
sys.path.insert(0, "${SCRIPT_DIR}")
import matplotlib
matplotlib.use("Agg")
from plots.groupwise import plot_representative_pair_probe_figure

plot_representative_pair_probe_figure(
    df_term=None,
    df_traj=None,
    out_dir="${PLOT_DIR}",
    data_dir="${DATA_DIR}",
    scorer="vlm",
    show_detection=False,
)
PYEOF

echo "  ✓ Figure written to ${PLOT_DIR}/plot_representative_pair_probes_vlm.png"
echo ""
echo "Done."
