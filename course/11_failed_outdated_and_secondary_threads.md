# 11 Failed, Outdated, And Secondary Threads

## Topic

What in the repo appears historical, superseded, prototype-only, appendix-only, or in tension with canonical scope.

## Why It Matters In This Repo

The repo contains several real tensions. Deep understanding requires not just learning the canonical path, but also learning what not to mistake for the canonical path.

## Key Files To Read

- [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)
- [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md)
- [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md)
- [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py)
- [prototypes/tweedie_disagreement_sdxl/README.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/tweedie_disagreement_sdxl/README.md)
- [paper/figures/archive/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures/archive)

## Failed, Outdated, Conflicting, Or Demoted Threads

24-seed language versus 5-seed truth:

- The current paper backbone is pilot-first.
- Any 24-seed wording should be treated as forward-looking or stale until the full run exists.

SDXL main story versus SD3.5 legacy stack:

- [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py) is historically important, but it is not the canonical main-paper route.
- Learn it as legacy infrastructure, not as the central current analysis engine.

Reachability as appendix-only:

- `p*` and SD-IPC are scientifically interesting, operationally integrated, and visually prominent.
- They are still secondary to the main theory-plus-diagnosis story.

Latent MSE as primary semantic evidence:

- explicitly demoted in [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md)
- still useful for path geometry and noise-floor motivation

Prototype correction methods:

- [prototypes/tweedie_disagreement_sdxl/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/tweedie_disagreement_sdxl) is intentionally isolated
- it is useful for hypothesis generation and future work, not for the current main claim

Legacy taxonomy remnants:

- legacy group names, subgroup specs, and alias helpers remain in [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)
- they are compatibility scaffolding, not the current scientific taxonomy

Archive figures and superseded plots:

- [paper/figures/archive/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures/archive) contains historically useful material
- some figures in the active directory are also superseded by corrected or renamed versions

## Example Anchors

- 24-seed drift:
  [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) has been partially rewritten, but the planning docs still warn against language that implies the final 24-seed study already exists.
- SD3.5 legacy route:
  [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py) contains the older heavier workflow with many legacy plot IDs and model-family handling. It is valuable for history, not as the current canonical path.
- Reachability as secondary:
  Files like `trajectory_3x2_sdxl_sdipc.png` and `representative_endpoints_3x2_sdipc.png` in [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures) exist, but [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md) moves them to the appendix.
- Superseded probe figure:
  [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md) explicitly says `joint_probe_grouped_bar.png` is superseded by `plot_joint_probe_corrected_groupwise.png`.
- Prototype-local correction thread:
  [prototypes/tweedie_disagreement_sdxl/run_pair.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/tweedie_disagreement_sdxl/run_pair.py) writes outputs only under `experiments/prototypes/...`, which is a structural sign that it is not integrated into the main evidence path.

## Suggested Exercises

1. Make a two-column table: "canonical now" versus "historical / secondary." Populate it with at least fifteen items from the repo.
2. Explain why the Tweedie disagreement prototype is valuable scientifically even though it should not define the main paper.
3. Pick three archived figures and explain what claim they once probably supported, and why that claim is now weaker or secondary.

## Signs Of Mastery

- You can navigate the repo without conflating active evidence and historical residue.
- You can explain why a thread is demoted, not just that it is demoted.
- You know which branches to ignore on a first serious study pass.
