# 05 Generation Pipeline And Artifacts

## Topic

How the repo creates the pilot corpus and what artifacts downstream analysis depends on.

## Why It Matters In This Repo

The entire analysis stack assumes a specific artifact contract. If you do not understand that contract, metric scripts will look arbitrary and reproducibility will be fragile.

## Key Files To Read

- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)
- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [scripts/sdxl_sdipc_utils.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/sdxl_sdipc_utils.py)
- [slurm_scripts/run_pilot.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot.sh)
- [slurm_scripts/run_pilot_g6.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot_g6.sh)
- [results/sdxl_pilot_bundle/metrics/run_config.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/run_config.json)

## Key Concepts To Learn

- seed-root and pair-dir layout
- `grid_assets.json` as the pair-level manifest
- decoded endpoints versus trajectory flats
- G1-G5 and G6 launch separation
- why G6 has a dedicated hard-collision launcher

## Example Anchors

- Seed-root and pair-dir layout:
  [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) gives the canonical layout under `$PILOT_DIR/seed_42/group1_cooccurrence/...`. Downstream scripts assume this layout when discovering pairs.
- `grid_assets.json`:
  [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) uses `_asset_rel_path(...)` and `load_trajectory_array(...)` to pull trajectory paths from `grid_assets.json` before falling back to hard-coded filenames.
- Decoded endpoints versus trajectory flats:
  `poe.png` and `monolithic.png` feed semantic evaluators like [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py). `trajectory_flat_poe.npy` and `trajectory_flat_monolithic.npy` feed bundle and path-geometry analysis in [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py).
- G1-G5 and G6 launch separation:
  [slurm_scripts/run_pilot.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot.sh) covers G1-G5, while [slurm_scripts/run_pilot_g6.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot_g6.sh) isolates the harder collision roster.
- Hard-collision G6:
  [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md) explicitly resolves roster drift in favor of hard coherent collisions like `a cat × a dog`, because they better express the intended failure regime.

## Current Evidence Truth

The current main evidence tier is the 5-seed pilot:

- 6 groups
- 10 pairs per group
- 5 seeds
- 300 pair-seed records

This is stated explicitly in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md) and [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md).

## What Downstream Scripts Expect

Downstream analysis depends on:

- pair directory names matching taxonomy slugs
- saved `trajectory_flat_*.npy` arrays
- decoded image files per condition
- `grid_assets.json` path resolution
- consistent seed and group metadata

## Suggested Exercises

1. Use [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) to sketch the artifact graph from pilot generation to paper figures.
2. Compare [slurm_scripts/run_pilot.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot.sh) and [slurm_scripts/run_pilot_g6.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot_g6.sh). Explain why G6 is operationally separated.
3. In your own words, define what information belongs in `grid_assets.json` versus what is recoverable from filenames alone.

## Signs Of Mastery

- You can explain the pilot directory layout without opening the docs.
- You know which artifacts must exist for semantic metrics and oracle diagnostics to run offline.
- You can describe the pilot as an experiment, not just as a file tree.
