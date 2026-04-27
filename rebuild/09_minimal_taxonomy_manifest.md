# 09 Minimal Taxonomy Manifest

## Goal

Introduce a tiny hand-written taxonomy manifest before scaling to the full canonical six-group manifest.

## Why This Stage Exists

You should not learn the full current manifest by starting with all compatibility helpers and historical branches. First build a minimal version so the design intent is clear.

## What You Should Build

Write a tiny manifest with:

- 2 groups
- 2 pairs per group
- 1 representative pair per group

Suggested first groups:

- G1 Co-occurrence
- G6 Collision

## Minimal Functions/Classes To Write

- `slugify_text(text)`
- `pair_slug(c1, c2)`
- `get_group_specs()`
- `representative_pairs()`
- `validate_manifest()`

## Expected Console Prints

- total groups
- total pairs
- representative pairs
- validation passed

## Expected Saved Artifacts

- `rebuild_outputs/09_manifest/minimal_taxonomy_manifest.json`

## Visualization Output To Produce Before Moving On

- a small markdown table or PNG table showing group, representative pair, and pair count

## What Repo File(s) This Eventually Corresponds To

- [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)

## What To Ignore For Now

- legacy aliases
- subgroup compatibility
- full six-group scale

## Mastery Checkpoint

You can explain:

- why the taxonomy is code and not just prose
- what a representative pair is for
- how slugs and group metadata feed later scripts

## Stop Condition

Do not move on until the minimal manifest validates and you can explain every field in it.
