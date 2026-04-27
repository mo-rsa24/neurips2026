# 02 Single Prompt Generation

## Goal

Generate one image from one prompt and save it cleanly.

## Why This Stage Exists

Before thinking about composition, you need confidence that a single-prompt SDXL generation path is working end to end: prompt in, image out, seed controlled, artifact saved.

## What You Should Build

Extend the previous minimal script into one that:

- takes a prompt string
- sets a seed
- generates one image
- saves the image and a run config JSON

Use a simple prompt like `a cat`.

## Minimal Functions/Classes To Write

- `set_seed(seed)`
- `generate_single(pipe, prompt, seed, steps, guidance_scale)`
- `save_image(image, out_path)`
- `save_run_config(out_path, payload)`

## Expected Console Prints

- prompt
- seed
- steps
- guidance scale
- output path

## Expected Saved Artifacts

- `rebuild_outputs/02_single/a_cat.png`
- `rebuild_outputs/02_single/run_config.json`

Recommended config fields:

- `prompt`
- `seed`
- `num_inference_steps`
- `guidance_scale`
- `height`
- `width`

## Visualization Output To Produce Before Moving On

- one PNG image

Open it and verify basic sanity:

- the image exists
- it matches the prompt at a coarse level
- changing the seed changes the output

## What Repo File(s) This Eventually Corresponds To

- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)

## What To Ignore For Now

- shared-noise control
- trajectory saving
- batch structure

## Mastery Checkpoint

You can explain:

- what seed control does
- what guidance scale changes
- what a minimal per-run config artifact should store

## Stop Condition

Do not move on until one prompt can reliably produce one saved image and one saved config JSON.
