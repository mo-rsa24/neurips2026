# 10 Small Batch Runner

## Goal

Scale the single-pair path into a tiny controlled batch run over a minimal taxonomy subset.

## Why This Stage Exists

This is where the rebuild stops being a toy and becomes a small experimental system. You need a filesystem contract before you can build metrics or grouped plots.

## What You Should Build

Create a runner that loops over:

- 2 groups
- 2 pairs per group
- 2 seeds

For each pair/seed, save:

- `prompt_a`
- `prompt_b`
- `monolithic`
- `poe`
- optional trajectories
- metadata JSON

Use a stable directory structure like:

```text
rebuild_outputs/10_batch/
  seed_42/
    group1_cooccurrence/
      a_cat__x__a_dog/
```

## Minimal Functions/Classes To Write

- `pair_output_dir(root, seed, group_key, pair_slug)`
- `run_pair(seed, group, prompt_a, prompt_b, ...)`
- `run_manifest(seed_list, manifest, ...)`

## Expected Console Prints

- seed
- group key
- pair slug
- success/failure per pair
- total completed runs

## Expected Saved Artifacts

- one directory per pair/seed
- one per-pair metadata JSON
- one top-level run manifest JSON

## Visualization Output To Produce Before Moving On

- one contact sheet of representative outputs across the small run

## What Repo File(s) This Eventually Corresponds To

- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)

## What To Ignore For Now

- full pilot scale
- Slurm job sharding
- `pstar_sdipc`

## Mastery Checkpoint

You can explain:

- how the filesystem layout supports later evaluation
- why seed and pair metadata must be explicit
- why this repo’s analysis scripts rely on predictable pair directories

## Stop Condition

Do not move on until the tiny batch run produces a clean, queryable directory tree with consistent filenames.
