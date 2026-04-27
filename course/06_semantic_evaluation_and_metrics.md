# 06 Semantic Evaluation And Metrics

## Topic

How the repo decides whether monolithic prompting and PoE are semantically close, and which metrics are primary versus secondary.

## Why It Matters In This Repo

The metric hierarchy is one of the most important scientific choices in the project. The repo explicitly demotes latent MSE as a primary semantic metric and promotes image-space and pair-aware metrics.

## Key Files To Read

- [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md)
- [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py)
- [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py)
- [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py)
- [scripts/eval_semantic_variance.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_semantic_variance.py)
- [scripts/eval_basin_entropy.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_basin_entropy.py)
- [results/sdxl_pilot_bundle/metrics/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics)

## Metric Hierarchy To Learn

Primary output-level metrics:

- pair-type-aware joint probe score
- CLIP semantic gap between `monolithic` and `poe`
- CLIP solo coverage

Supporting metrics:

- semantic balance quantities such as joint coverage and dominance
- BLIP-VQA concept presence
- variance asymmetry and basin entropy

Demoted or cautionary metrics:

- latent MSE as primary semantic ordering evidence

## Example Anchors

- Pair-type-aware joint probe score:
  [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py) defines `PAIR_TYPE_BY_GROUP` so that G2, G3-G5, and G6 get different probe logic. The grouped outputs are stored in [results/sdxl_pilot_bundle/metrics/joint_probe_scores.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/joint_probe_scores.json).
- CLIP semantic gap:
  The key quantity is effectively `1 - cos(CLIP(mono), CLIP(poe))`, evaluated in [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py). The repo stores per-image records in [results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json).
- CLIP solo coverage:
  The same CLIP evaluator stores `sim_c1`, `sim_c2`, and derived fields like `joint_coverage` and `balance`, which help distinguish low-coverage versus dominance failures.
- BLIP-VQA concept presence:
  [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py) outputs `p_c1` and `p_c2` values into [results/sdxl_pilot_bundle/metrics/blip_vqa_scores.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/blip_vqa_scores.json). These are supportive because they track cue presence, not joint correctness.
- Variance asymmetry and basin entropy:
  [scripts/eval_semantic_variance.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_semantic_variance.py) computes fields such as `variance_ratio`, and [scripts/eval_basin_entropy.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_basin_entropy.py) computes clustering-based entropy summaries.
- Latent MSE demotion:
  [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md) documents that SNR fell below 1 across all groups, so files like [results/sdxl_pilot_bundle/metrics/trajectory_distances.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/trajectory_distances.json) are now interpreted as path geometry rather than semantic truth.

## Why Joint Probes Matter

The central claim is that marginal cue presence is not enough. A PoE image can contain evidence of both concepts while still failing as a joint composition through collapse, dominance, merger, or hybridization.

That is why [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py) is more central than [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py).

## Why CLIP Gap Was Promoted

[plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md) records a critical update: latent MSE was found unreliable for group ordering because it was noise-dominated and could invert semantic difficulty.

That forced the repo toward image-space semantic comparison:

- compare decoded outputs directly
- use pair-aware correctness where possible
- reserve latent path metrics for geometry and timing, not semantic truth

## Suggested Exercises

1. Open [results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json) and identify what fields support CLIP gap, coverage, and balance analysis.
2. In [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py), trace how group type determines probe type.
3. Explain why BLIP-VQA can look acceptable for a failure case in G4 or G6.
4. Read one pair record from [results/sdxl_pilot_bundle/metrics/semantic_variance.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/semantic_variance.json) and interpret what a high `variance_ratio` might mean.

## Signs Of Mastery

- You can rank the repo's semantic metrics by evidentiary importance.
- You can explain the specific failure of latent MSE as a main semantic metric.
- You can tell when a metric measures marginal presence, joint correctness, semantic divergence, or seed instability.
