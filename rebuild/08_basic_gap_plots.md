# 08 Basic Gap Plots

## Goal

Turn saved trajectories into simple path-geometry summaries and plots.

## Why This Stage Exists

Before using complex figure renderers, you need a first-principles understanding of how to compute and visualize divergence over time from saved latent arrays.

## What You Should Build

Compute a stepwise gap curve between `monolithic` and `poe`:

```python
d_t = mean((z_t_mono - z_t_poe) ** 2)
```

Write a small script that:

- loads both trajectories
- computes `d_t`
- saves the curve values
- renders a simple line plot

## Minimal Functions/Classes To Write

- `load_trajectory(path)`
- `mse(a, b)`
- `compute_gap_curve(traj_a, traj_b)`
- `plot_gap_curve(values, out_path)`

## Expected Console Prints

- trajectory shapes
- first, middle, and last `d_t`
- peak step

## Expected Saved Artifacts

- `rebuild_outputs/08_gap/basic_gap_curve.json`
- `rebuild_outputs/08_gap/basic_gap_curve.png`

## Visualization Output To Produce Before Moving On

- a single line plot of `d_t` over step index

Treat this as path geometry only, not semantic truth.

## What Repo File(s) This Eventually Corresponds To

- [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py)
- [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md)

## What To Ignore For Now

- semantic ordering claims
- groupwise averages
- oracle diagnostics

## Mastery Checkpoint

You can explain:

- how `d_t` is computed
- why latent MSE is a geometry measure rather than a final semantic metric
- why this plot is still useful even after later demotion

## Stop Condition

Do not move on until you can compute and plot `d_t` from raw trajectory files without any help from the existing plotting stack.
