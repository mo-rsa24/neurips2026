# 06 Mono Vs PoE Comparison

## Goal

Compare semantic joint prompting against PoE on the same pair and same starting latent.

## Why This Stage Exists

This is the first complete scientific comparison in miniature. It reproduces the core contrast that later scales to the full taxonomy and pilot.

## What You Should Build

For one pair and one seed:

- generate `prompt_a`
- generate `prompt_b`
- generate `monolithic` using a joint prompt like `"A and B"`
- generate `poe`
- save all four outputs plus one comparison panel

Use the same initial latent for all four conditions.

## Minimal Functions/Classes To Write

- `make_joint_prompt(prompt_a, prompt_b)`
- `run_monolithic(...)`
- `run_prompt_a(...)`
- `run_prompt_b(...)`
- `render_four_panel(images, out_path)`

## Expected Console Prints

- pair name
- seed
- all condition names saved successfully

## Expected Saved Artifacts

- `rebuild_outputs/06_compare/prompt_a.png`
- `rebuild_outputs/06_compare/prompt_b.png`
- `rebuild_outputs/06_compare/monolithic.png`
- `rebuild_outputs/06_compare/poe.png`
- `rebuild_outputs/06_compare/comparison_panel.png`
- `rebuild_outputs/06_compare/run_config.json`

## Visualization Output To Produce Before Moving On

- one 2x2 comparison panel

Look for visible agreement or failure. Do not quantify yet.

## What Repo File(s) This Eventually Corresponds To

- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [paper/figures/representative_endpoints_3x2.png](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures/representative_endpoints_3x2.png)

## What To Ignore For Now

- all trajectory analysis
- batch generation
- semantic scoring

## Mastery Checkpoint

You can explain:

- what `monolithic` means operationally
- why `monolithic` versus `poe` is the primary comparison
- what kinds of failures are already visually obvious

## Stop Condition

Do not move on until you can generate and save all four conditions from the same initial latent and inspect them side by side.
