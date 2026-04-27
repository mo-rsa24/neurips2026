# 07 Mechanistic Diagnostics

## Topic

How the repo tries to make the omitted interaction field empirically legible.

## Why It Matters In This Repo

The semantic metrics tell you that outputs differ. The mechanistic diagnostics try to say something closer to why they differ over denoising time. This is where the oracle prototype and the interaction-diagnostic plan enter.

## Key Files To Read

- [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md)
- [prototypes/oracle_gap_sdxl/README.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/README.md)
- [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py)
- [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py)
- [experiments/prototypes/oracle_gap_sdxl/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/experiments/prototypes/oracle_gap_sdxl)

## Key Concepts To Learn

- oracle residual
- Tweedie-style disagreement proxy
- onset, peak, AUC, and early AUC
- representative-case versus groupwise mechanistic evidence
- why offline evaluation on saved `x_t` is preferred over rerunning generation

## Example Anchors

- Oracle residual:
  In [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py), `oracle_residual = eps_joint_on_poe - eps_poe`. Its norms become `oracle_residual_l2` and `oracle_residual_mean_abs`, which act as score-space gap summaries.
- Tweedie-style disagreement proxy:
  The function `disagreement_proxy(mu_a, mu_b, mu_uncond)` in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py) uses Tweedie means to build a marginal-only predictor of interaction severity.
- Onset, peak, and AUC:
  [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md) recommends metrics such as `oracle_peak`, `oracle_peak_step`, and `oracle_onset_step`. The current prototype summary already records peak and onset in [experiments/prototypes/oracle_gap_sdxl/sdxl_six_group_seed42_steps50_cfg7p5_group6_edit/metrics/oracle_gap_summary.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/experiments/prototypes/oracle_gap_sdxl/sdxl_six_group_seed42_steps50_cfg7p5_group6_edit/metrics/oracle_gap_summary.json).
- Representative versus groupwise evidence:
  The prototype can run in single-pair mode and groupwise mode in [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py), but the planning docs still treat groupwise oracle evidence as partial unless coverage is broad enough.
- Offline evaluation on saved `x_t`:
  [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md) argues for evaluating the UNet on saved PoE trajectory states like `trajectory_flat_poe.npy` instead of regenerating images, because the goal is a mechanistic diagnostic on the same latent path.

## Current Status

Representative oracle diagnostics are supported.

Taxonomy-wide grouped oracle evidence is only partially mature.

That means the mechanistic section is important, but claims must remain bounded. This is exactly the kind of evidence discipline the repo's planning documents are trying to enforce.

## How The Oracle Prototype Works

The prototype computes:

- `eps_a`
- `eps_b`
- `eps_uncond`
- `eps_joint`
- `eps_poe = eps_a + eps_b - eps_uncond`
- `oracle_residual = eps_joint - eps_poe`

This is the repo's clearest operational proxy for the omitted interaction field.

## Suggested Exercises

1. In [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py), trace the definitions of `guided_eps`, `poe_eps`, and `disagreement_proxy`.
2. Read [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md) and explain why raw latent trajectory MSE is explicitly rejected as the main interaction-gap metric.
3. Open [experiments/prototypes/oracle_gap_sdxl/sdxl_six_group_seed42_steps50_cfg7p5_group6_edit/metrics/oracle_gap_summary.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/experiments/prototypes/oracle_gap_sdxl/sdxl_six_group_seed42_steps50_cfg7p5_group6_edit/metrics/oracle_gap_summary.json) and interpret each summary field.

## Signs Of Mastery

- You can explain what the oracle residual measures and what it does not prove.
- You can explain why representative mechanistic evidence is still scientifically useful.
- You can distinguish between output-level evidence and score-space mechanistic evidence.
