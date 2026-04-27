#!/usr/bin/env bash

# Shared environment for the interaction-gap rerun.

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  export NEURIPS_ROOT="${NEURIPS_ROOT:-$(cd "${SLURM_SUBMIT_DIR}" && pwd)}"
else
  export NEURIPS_ROOT="${NEURIPS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
fi

export PILOT_DIR="${PILOT_DIR:-/datasets/mmolefe/neurips2026/pilot_5seeds_interaction}"
export CONDA_ENV="${CONDA_ENV:-jaxstack}"
export SEEDS="${SEEDS:-42 1 2 3 4}"
export GRID_SEED="${GRID_SEED:-42}"
export NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
export GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
export NUM_WORKERS="${NUM_WORKERS:-6}"
export RUN_NAME="${RUN_NAME:-interaction_rerun}"
export CLAIM_TIMEOUT_MINUTES="${CLAIM_TIMEOUT_MINUTES:-720}"

INTERACTION_GROUPS=(
  group1_cooccurrence
  group2_factorization
  group3_role_separable_object_scene
  group4_dual_object_composition
  group5_concept_prior_entanglement
  group6_coherent_collision
)

interaction_common_args() {
  printf '%s\n' \
    --output-dir "$PILOT_DIR" \
    --groups "${INTERACTION_GROUPS[@]}" \
    --seeds ${SEEDS} \
    --grid-seed "$GRID_SEED" \
    --num-inference-steps "$NUM_INFERENCE_STEPS" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --num-workers "$NUM_WORKERS" \
    --execution-mode base_only \
    --log-interaction-gap \
    --interaction-gap-mode reference_and_poe \
    --skip-existing \
    --claim-timeout-minutes "$CLAIM_TIMEOUT_MINUTES" \
    --run-name "$RUN_NAME"
}
