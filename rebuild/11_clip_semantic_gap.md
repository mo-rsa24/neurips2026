# 11 CLIP Semantic Gap

## Goal

Add an image-space semantic comparison between `monolithic` and `poe`.

## Why This Stage Exists

The current repo promotes image-space semantic metrics because latent MSE alone is not reliable for semantic ordering. This stage rebuilds that turn explicitly.

## What You Should Build

Use CLIP to compute:

- `clip_gap = 1 - cos(CLIP(mono), CLIP(poe))`
- `sim_c1`
- `sim_c2`
- `joint_coverage = min(sim_c1, sim_c2)`
- `balance = abs(sim_c1 - sim_c2)`

Do this first for one pair, then for the tiny batch.

## Minimal Functions/Classes To Write

- `load_clip_model(device)`
- `embed_image(image)`
- `embed_text(text)`
- `cosine_similarity(a, b)`
- `evaluate_clip_gap(pair_dir)`

## Expected Console Prints

- pair slug
- CLIP gap
- `sim_c1`
- `sim_c2`
- joint coverage
- balance

## Expected Saved Artifacts

- `rebuild_outputs/11_clip/clip_semantic_gap.json`
- `rebuild_outputs/11_clip/clip_semantic_gap.png`

## Visualization Output To Produce Before Moving On

- one bar plot for a few pairs or one grouped scatter/bar showing `clip_gap` and `joint_coverage`

## What Repo File(s) This Eventually Corresponds To

- [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py)
- [results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json)

## What To Ignore For Now

- pair-aware probe logic
- grouped confidence intervals
- full paper plot styling

## Mastery Checkpoint

You can explain:

- why CLIP gap lives in image space
- why `joint_coverage` and `balance` are useful complements
- why the repo promoted CLIP-based summaries over latent MSE for semantics

## Stop Condition

Do not move on until you can compute and save CLIP semantic records from your own batch outputs.
