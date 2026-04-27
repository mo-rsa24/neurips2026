# 08 Quantitative Bundle And Figure Stack

## Topic

How raw pilot artifacts become paper-facing bundles, grouped summaries, and figures.

## Why It Matters In This Repo

The repo's scientific claims live in the conversion from saved assets to aggregated evidence. That conversion is distributed across bundle builders, plotters, figure renderers, and planning documents that specify which outputs are claim-bearing.

## Key Files To Read

- [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py)
- [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)
- [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py)
- [scripts/build_gap_report_bundle.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_gap_report_bundle.py)
- [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md)
- [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md)
- [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures)

## Stack Map

Stage 1: generation writes pair-level artifacts.

Stage 2: semantic and trajectory evaluators write metrics JSONs.

Stage 3: [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) builds an SDXL-native bundle with per-seed, temporal, and within-anchor records.

Stage 4: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) converts the bundle into grouped figures.

Stage 5: figure selection is filtered by [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md) and [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md), not by mere availability.

## What To Notice

The repo distinguishes three roles for figures:

- orientation figures: representative trajectories and endpoints
- primary evidence figures: corrected joint probes, CLIP semantic gap, semantic balance
- supporting or appendix figures: BLIP-VQA, reachability, prototype-local diagnostics unless sufficiently aggregated

## Example Anchors

- Pair-level artifacts to bundle records:
  [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) computes values like `d_T_mono` and `d_t_mono` by comparing saved trajectory arrays. Those records populate bundle files such as [results/sdxl_pilot_bundle/metrics/trajectory_distances.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/trajectory_distances.json).
- Grouped plotting:
  [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) exposes named plot targets such as `plot_clip_semantic_gap_groupwise` and `plot_joint_probe_corrected_groupwise`, which correspond to current main-text figure roles.
- Qualitative orientation figures:
  [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) renders assets such as `trajectory_3x2_sdxl.png` and `representative_endpoints_3x2.png`, used for reader orientation rather than primary quantitative proof.
- Probe explainer:
  [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py) makes one representative pair's scoring logic legible before groupwise bars are shown.
- Figure validity is not file existence:
  [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md) may mark an available figure as `partial` or `demoted`, so having a PNG in [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures) is not enough to make it paper-safe.

## Suggested Exercises

1. Read the first half of [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) and explain what goes into `per_seed_distances`, `trajectory_distances`, and `within_and_distances`.
2. Open [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures) and classify at least ten files into main-text, support, appendix, archive, or superseded.
3. Use [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md) to explain why joint-probe figures must come before BLIP-VQA figures.

## Signs Of Mastery

- You can describe the figure pipeline as a claim pipeline.
- You know which grouped figures are primary and why.
- You can explain why an existing figure file is not automatically valid evidence.
