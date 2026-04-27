# 14 Groupwise Aggregation And Plots

## Goal

Aggregate pair-level outputs into groupwise summaries and simple taxonomy-level figures.

## Why This Stage Exists

The current repo’s claims are not based on one pair. They depend on structured groupwise behavior across the taxonomy.

## What You Should Build

Take the outputs from your tiny batch and aggregate by group:

- mean CLIP gap
- mean joint correctness score
- mean oracle peak or onset if available

Render:

- grouped bar plots
- grouped line plots where relevant

## Minimal Functions/Classes To Write

- `group_records(records, key="taxonomy_group_key")`
- `mean_std(values)`
- `render_group_bar(summary, out_path)`
- `render_group_curve(summary, out_path)`

## Expected Console Prints

- number of records per group
- group means
- group standard deviations

## Expected Saved Artifacts

- `rebuild_outputs/14_groupwise/group_summary.json`
- `rebuild_outputs/14_groupwise/clip_gap_grouped.png`
- `rebuild_outputs/14_groupwise/joint_probe_grouped.png`
- `rebuild_outputs/14_groupwise/oracle_grouped.png` if available

## Visualization Output To Produce Before Moving On

- at least two grouped plots

The goal is not polish. The goal is to understand the aggregation contract.

## What Repo File(s) This Eventually Corresponds To

- [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md)

## What To Ignore For Now

- final paper styling
- archive plots
- appendix-only figures

## Mastery Checkpoint

You can explain:

- how pair-level metrics become taxonomy-level evidence
- why grouped plots are the unit of many current claims
- why the existence of a plot is not enough without the right aggregation contract

## Stop Condition

Do not move on until your tiny run can produce stable grouped summaries and corresponding simple plots.
