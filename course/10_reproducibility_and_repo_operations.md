# 10 Reproducibility And Repo Operations

## Topic

How to reason about reproducing the repo end-to-end from the current artifact and script layout.

## Why It Matters In This Repo

Understanding the project deeply means you can reproduce its current evidence stack, not just read the figures. This repo mixes generation code, offline evaluation, plotting, and prototype diagnostics, so reproducibility requires an operational map.

## Key Files To Read

- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)
- [slurm_scripts/run_pilot.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot.sh)
- [slurm_scripts/run_pilot_g6.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot_g6.sh)
- [scripts/repair_sdipc_pass.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/repair_sdipc_pass.py)
- [scripts/build_gap_report_bundle.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_gap_report_bundle.py)
- [manifests/sdxl_paper_roster.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/manifests/sdxl_paper_roster.json)

## Reproduction Order

1. validate the canonical scope and roster
2. generate or verify pilot outputs
3. render qualitative figures
4. run semantic evaluators
5. build the SDXL-native metrics bundle
6. render grouped figures
7. optionally run oracle diagnostics
8. package report assets

## Example Anchors

- Validate scope and roster:
  [manifests/sdxl_paper_roster.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/manifests/sdxl_paper_roster.json) plus [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py) tell you what should be generated.
- Generate or verify pilot outputs:
  [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) defines the expected files such as `trajectory_flat_poe.npy`, `monolithic.png`, and `grid_assets.json`.
- Run semantic evaluators:
  [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py), [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py), and [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py) convert images into metrics JSONs.
- Build the SDXL-native bundle:
  [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) consolidates pilot trajectory data into analysis-ready files in [results/sdxl_pilot_bundle/metrics/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics).
- Package report assets:
  [scripts/build_gap_report_bundle.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_gap_report_bundle.py) is the last-mile bundler for paper-facing artifacts and summaries.

## Operational Risks To Understand

- roster drift
- legacy aliases in taxonomy handling
- missing `pstar_sdipc` artifacts after partial runs
- confusion between pilot bundle metrics and prototype-local outputs
- accidental use of archive or superseded figures
- assuming git history or branch cleanliness explains scientific truth

## Suggested Exercises

1. Turn the "If You Have `$PILOT_DIR` Right Now" section of [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) into your own one-page reproduction checklist.
2. Explain what can be recomputed offline from existing pilot outputs and what requires regeneration.
3. Use [results/sdxl_pilot_bundle/metrics/run_config.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/run_config.json) to reconstruct the evidence assumptions baked into the current bundle.

## Signs Of Mastery

- You can describe the reproduction pathway from raw pilot outputs to paper figures.
- You know which stages are expensive generation steps and which are offline analysis steps.
- You can spot an artifact mismatch before treating it as scientific evidence.
