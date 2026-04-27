# 13 Oracle Gap Minimal

## Goal

Build a minimal mechanistic diagnostic that estimates the missing interaction contribution on saved PoE states.

## Why This Stage Exists

This is the closest rebuild stage to the repo’s mechanistic core. It moves from output-level differences to a score-space residual between semantic joint behavior and PoE behavior.

## What You Should Build

For saved PoE latents `x_t`, compute:

- `eps_a(x_t, t)`
- `eps_b(x_t, t)`
- `eps_uncond(x_t, t)`
- `eps_joint(x_t, t)`
- `eps_poe = eps_a + eps_b - eps_uncond`
- `oracle_residual = eps_joint - eps_poe`

Then summarize:

- `oracle_residual_l2_t`
- peak value
- peak step
- onset step

## Minimal Functions/Classes To Write

- `guided_eps(eps_cond, eps_uncond, guidance_scale)`
- `poe_eps(eps_a, eps_b, eps_uncond)`
- `oracle_residual(eps_joint, eps_poe)`
- `run_oracle_gap_pair(pair_dir, ...)`

## Expected Console Prints

- per-step residual norm
- peak residual
- peak step
- onset step

## Expected Saved Artifacts

- `rebuild_outputs/13_oracle/oracle_gap_timeseries.json`
- `rebuild_outputs/13_oracle/oracle_gap_summary.json`
- `rebuild_outputs/13_oracle/oracle_gap_curve.png`

## Visualization Output To Produce Before Moving On

- one time-series plot of oracle residual over denoising steps
- optionally one side-by-side endpoint panel for `poe` versus `joint`

## What Repo File(s) This Eventually Corresponds To

- [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py)
- [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py)
- [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md)

## What To Ignore For Now

- full grouped oracle aggregation
- fancy heatmap panels
- proxy-oracle correlation analysis beyond the basics

## Mastery Checkpoint

You can explain:

- why `oracle_residual` is an interaction proxy
- why this does not prove full interaction recovery
- why this diagnostic is run on saved PoE states

## Stop Condition

Do not move on until you can compute and plot oracle residuals for one pair from your own saved trajectories.
