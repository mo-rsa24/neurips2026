#!/usr/bin/env bash
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --job-name=poe3-probe
#
# Run the PoE-3 correction probe for "a cat" × "a dog" (G6 Collision).
#
# Runs 5 seeds in parallel across the 2 GPUs on this node:
#   GPU 0 — seeds 42, 1, 2
#   GPU 1 — seeds  3, 4
#
# Each seed run:
#   1. Generates Row 1 (Mono), Row 2 (PoE-2), and 10 × Row 3 (PoE-3 c*)
#   2. Saves results.json with gap-reduction ranking
#   3. Generates all 5 publication figures
#
# Submit:
#   sbatch slurm_scripts/run_poe3_correction_probe.sh
#
# Override defaults with env vars, e.g.:
#   OUTPUT_DIR=/my/path SEEDS_GPU0="42 1" SEEDS_GPU1="2" sbatch ...

set -euo pipefail

# ── repo root ──────────────────────────────────────────────────────────────
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  NEURIPS_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  NEURIPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$NEURIPS_ROOT"

# ── config ─────────────────────────────────────────────────────────────────
CONDA_ENV="${CONDA_ENV:-jaxstack}"
PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds}"
OUTPUT_DIR="${OUTPUT_DIR:-/datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog}"
MODEL_ID="${MODEL_ID:-stabilityai/stable-diffusion-xl-base-1.0}"
STEPS="${STEPS:-50}"
GUIDANCE="${GUIDANCE:-7.5}"
IMAGE_SIZE="${IMAGE_SIZE:-1024}"
DTYPE="${DTYPE:-float16}"

# Seeds split across the 2 GPUs
SEEDS_GPU0="${SEEDS_GPU0:-42 1 2}"
SEEDS_GPU1="${SEEDS_GPU1:-3 4}"

# Fixed pair — cat × dog is the canonical G6 collision pair
PROMPT_A="a cat"
PROMPT_B="a dog"
PROMPT_MONO="a cat and a dog"
PAIR_DIR_BASE="${PILOT_DIR}"

# ── conda ──────────────────────────────────────────────────────────────────
if ! command -v conda >/dev/null 2>&1; then
  echo "[poe3] ERROR: conda not found in PATH" >&2
  exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "[poe3] conda env: $CONDA_ENV  python: $(which python)"

# ── sanity check: pilot pair dirs exist ───────────────────────────────────
ALL_SEEDS="$SEEDS_GPU0 $SEEDS_GPU1"
for seed in $ALL_SEEDS; do
  pdir="${PAIR_DIR_BASE}/seed_${seed}/group6_coherent_collision/a_cat__x__a_dog"
  if [[ ! -f "${pdir}/grid_assets.json" ]]; then
    echo "[poe3] WARNING: pair dir missing for seed ${seed}: ${pdir}" >&2
    echo "[poe3]   Will use fresh random noise for this seed." >&2
  fi
done

mkdir -p "${OUTPUT_DIR}/logs"
echo "[$(date '+%F %T')] poe3 probe start  host=$(hostname)  out=${OUTPUT_DIR}" \
  | tee "${OUTPUT_DIR}/logs/run.log"

# ── worker function ────────────────────────────────────────────────────────
# Usage: run_seeds_on_gpu <gpu_id> <seed1> [seed2] ...
run_seeds_on_gpu() {
  local gpu_id="$1"; shift
  local seeds=("$@")
  local log="${OUTPUT_DIR}/logs/gpu${gpu_id}.log"

  echo "[$(date '+%F %T')] GPU ${gpu_id} starting seeds: ${seeds[*]}" \
    | tee -a "${OUTPUT_DIR}/logs/run.log"

  for seed in "${seeds[@]}"; do
    local seed_out="${OUTPUT_DIR}/seed_${seed}"
    local pair_dir="${PAIR_DIR_BASE}/seed_${seed}/group6_coherent_collision/a_cat__x__a_dog"
    local figures_out="${seed_out}/figures"

    echo "[$(date '+%F %T')] GPU ${gpu_id} | seed=${seed} | START generation" \
      >> "$log" 2>&1

    # ── Step 1: generate images + gap data ──────────────────────────────
    if [[ -f "${pair_dir}/grid_assets.json" ]]; then
      # Use the exact shared noise from the existing pilot run
      CUDA_VISIBLE_DEVICES="${gpu_id}" USE_TF=0 PYTHONUNBUFFERED=1 \
        python -m scripts.poe3_correction_probe \
          --pair-dir    "${pair_dir}" \
          --output-dir  "${seed_out}" \
          --prompt-a    "${PROMPT_A}" \
          --prompt-b    "${PROMPT_B}" \
          --prompt-mono "${PROMPT_MONO}" \
          --model-id    "${MODEL_ID}" \
          --seed        "${seed}" \
          --steps       "${STEPS}" \
          --guidance    "${GUIDANCE}" \
          --image-size  "${IMAGE_SIZE}" \
          --dtype       "${DTYPE}" \
          >> "$log" 2>&1
    else
      # Fresh random noise (pilot pair dir not found)
      CUDA_VISIBLE_DEVICES="${gpu_id}" USE_TF=0 PYTHONUNBUFFERED=1 \
        python -m scripts.poe3_correction_probe \
          --output-dir  "${seed_out}" \
          --prompt-a    "${PROMPT_A}" \
          --prompt-b    "${PROMPT_B}" \
          --prompt-mono "${PROMPT_MONO}" \
          --model-id    "${MODEL_ID}" \
          --seed        "${seed}" \
          --steps       "${STEPS}" \
          --guidance    "${GUIDANCE}" \
          --image-size  "${IMAGE_SIZE}" \
          --dtype       "${DTYPE}" \
          >> "$log" 2>&1
    fi

    echo "[$(date '+%F %T')] GPU ${gpu_id} | seed=${seed} | START figures" \
      >> "$log" 2>&1

    # ── Step 2: generate publication figures ────────────────────────────
    CUDA_VISIBLE_DEVICES="${gpu_id}" USE_TF=0 PYTHONUNBUFFERED=1 \
      python -m scripts.plot_poe3_correction_figures \
        --results-dir "${seed_out}" \
        --out-dir     "${figures_out}" \
        >> "$log" 2>&1

    echo "[$(date '+%F %T')] GPU ${gpu_id} | seed=${seed} | DONE" \
      >> "$log" 2>&1
  done
}

# ── launch both GPUs in parallel ──────────────────────────────────────────
# Convert space-separated strings to arrays
IFS=' ' read -r -a GPU0_SEEDS <<< "$SEEDS_GPU0"
IFS=' ' read -r -a GPU1_SEEDS <<< "$SEEDS_GPU1"

run_seeds_on_gpu 0 "${GPU0_SEEDS[@]}" &
PID_0=$!

run_seeds_on_gpu 1 "${GPU1_SEEDS[@]}" &
PID_1=$!

EC=0
wait "$PID_0" || { echo "[poe3] GPU 0 worker failed" >&2; EC=1; }
wait "$PID_1" || { echo "[poe3] GPU 1 worker failed" >&2; EC=1; }

if [[ "$EC" -ne 0 ]]; then
  echo "[$(date '+%F %T')] One or more GPU workers failed. Check logs in ${OUTPUT_DIR}/logs/" >&2
  exit "$EC"
fi

# ── aggregate results across seeds ───────────────────────────────────────
echo "[$(date '+%F %T')] Aggregating results across seeds ..."

python - "${OUTPUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path
from collections import defaultdict

out_dir = Path(sys.argv[1])
seed_dirs = sorted(out_dir.glob("seed_*"))

# Collect per-prompt records across seeds
by_prompt: dict[str, list[dict]] = defaultdict(list)

for sd in seed_dirs:
    rpath = sd / "results.json"
    if not rpath.exists():
        print(f"  [agg] missing {rpath}", flush=True)
        continue
    records = json.loads(rpath.read_text())
    for rec in records:
        by_prompt[rec["correction_prompt"]].append(rec)

# Compute mean ± std gap reduction across seeds per prompt
import numpy as np
summary = []
for prompt, recs in by_prompt.items():
    deltas = [r["gap_reduction_pct"] for r in recs]
    gap2s  = [r["gap2_mean"] for r in recs]
    gap3s  = [r["gap3_mean"] for r in recs]
    summary.append({
        "correction_prompt": prompt,
        "rank": recs[0]["rank"],
        "n_seeds": len(recs),
        "gap_reduction_mean": float(np.mean(deltas)),
        "gap_reduction_std":  float(np.std(deltas)),
        "gap2_mean":          float(np.mean(gap2s)),
        "gap3_mean":          float(np.mean(gap3s)),
        "per_seed": [
            {"seed_dir": str(sd), "gap_reduction_pct": d}
            for sd, d in zip(seed_dirs, deltas)
        ],
    })

summary.sort(key=lambda r: r["gap_reduction_mean"], reverse=True)

agg_path = out_dir / "aggregate_results.json"
agg_path.write_text(json.dumps(summary, indent=2))
print(f"\n  Aggregated {len(summary)} correction prompts across {len(seed_dirs)} seeds.")
print(f"  Saved → {agg_path}\n")
print(f"  {'Rank':<5} {'Mean Δ%':>9} {'±std':>7}   Prompt")
print(f"  {'-'*60}")
for i, r in enumerate(summary, 1):
    print(f"  {i:<5} {r['gap_reduction_mean']:>+8.1f}% {r['gap_reduction_std']:>6.1f}   {r['correction_prompt']}")
PY

echo "[$(date '+%F %T')] Done. Results in ${OUTPUT_DIR}"
echo "  aggregate_results.json  — ranked table across all seeds"
echo "  seed_*/figures/         — per-seed publication figures"
echo "  logs/gpu{0,1}.log       — full generation logs"
