# Rebuild Roadmap

This directory is the implementation-first companion to [course/README.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/README.md). `course/` explains what the repo means. `rebuild/` explains how to reconstruct it from scratch, one narrow coding milestone at a time, until you can reproduce the current canonical SDXL-first stack yourself.

## Ground Rules

- Build one file at a time.
- Add one function at a time.
- Verify one observable output at a time.
- Produce one visualization before generalizing.
- Do not jump to batching, plotting suites, or paper integration before the single-case path is solid.
- Treat SDXL and the 5-seed pilot as the canonical destination.
- Treat SD-IPC, SD3.5, and correction prototypes as secondary until the end.

## Study Order

1. [00_readme_and_rules.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/00_readme_and_rules.md)
2. [01_environment_and_sdxl_loading.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/01_environment_and_sdxl_loading.md)
3. [02_single_prompt_generation.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/02_single_prompt_generation.md)
4. [03_shared_latent_control.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/03_shared_latent_control.md)
5. [04_manual_cfg_loop.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/04_manual_cfg_loop.md)
6. [05_minimal_poe.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/05_minimal_poe.md)
7. [06_mono_vs_poe_comparison.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/06_mono_vs_poe_comparison.md)
8. [07_trajectory_capture.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/07_trajectory_capture.md)
9. [08_basic_gap_plots.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/08_basic_gap_plots.md)
10. [09_minimal_taxonomy_manifest.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/09_minimal_taxonomy_manifest.md)
11. [10_small_batch_runner.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/10_small_batch_runner.md)
12. [11_clip_semantic_gap.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/11_clip_semantic_gap.md)
13. [12_minimal_joint_probes.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/12_minimal_joint_probes.md)
14. [13_oracle_gap_minimal.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/13_oracle_gap_minimal.md)
15. [14_groupwise_aggregation_and_plots.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/14_groupwise_aggregation_and_plots.md)
16. [15_report_bundle_and_repo_alignment.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/15_report_bundle_and_repo_alignment.md)
17. [16_secondary_and_demoted_threads.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/rebuild/16_secondary_and_demoted_threads.md)

## What This Track Rebuilds

- SDXL model loading and prompt execution
- shared-noise comparisons
- manual CFG understanding
- PoE score composition
- monolithic-versus-PoE qualitative comparison
- trajectory capture and basic path-geometry plots
- a small taxonomy scaffold
- small-batch generation
- CLIP semantic metrics
- minimal pair-aware probes
- oracle-style mechanistic diagnostics
- grouped summaries and paper-facing aggregation

## What This Track Delays

- full pilot scale
- polished Slurm orchestration
- appendix reachability
- legacy SD3.5 infrastructure
- correction-method prototypes

## Completion Standard

The `rebuild/` sequence is complete when you can explain and reimplement the current canonical stack without copying the large existing scripts wholesale, and can map your rebuilt pieces back to the corresponding current repo files.
