# 07 Trajectory Capture

## Goal

Save denoising trajectories for later geometric and mechanistic analysis.

## Why This Stage Exists

The current repo does not only compare decoded endpoints. It also reasons about how paths diverge over denoising time. That requires storing latent trajectories.

## What You Should Build

Modify your sampling loops so they save latent states at every step for:

- `monolithic`
- `poe`

Optional later additions:

- `prompt_a`
- `prompt_b`

## Minimal Functions/Classes To Write

- `LatentTrajectoryCollector`
- `store_step(step_idx, latents, timestep)`
- `finalize()`
- `save_trajectory(path, trajectory)`

## Expected Console Prints

- number of saved steps
- trajectory tensor shape
- timestep list length

## Expected Saved Artifacts

- `rebuild_outputs/07_trajectory/trajectory_flat_monolithic.npy`
- `rebuild_outputs/07_trajectory/trajectory_flat_poe.npy`
- `rebuild_outputs/07_trajectory/timesteps.json`

Recommended trajectory shape:

- `[num_steps, channels, height, width]`

## Visualization Output To Produce Before Moving On

- print the first and last latent norms
- optionally save a quick plot of latent norm over steps for each condition

## What Repo File(s) This Eventually Corresponds To

- [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py)
- [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)

## What To Ignore For Now

- MDS or PCA projections
- grouped plots
- CLIP metrics

## Mastery Checkpoint

You can explain:

- why trajectory flats are saved separately from images
- why step alignment matters
- what later analyses become possible once trajectories exist

## Stop Condition

Do not move on until trajectories are saved reliably and their shapes are exactly what later metrics will expect.
