# 03 Shared Latent Control

## Goal

Generate two prompts from the same initial latent so later comparisons are controlled rather than anecdotal.

## Why This Stage Exists

The current repo’s core comparisons are shared-noise comparisons. Without shared initial latents, differences between outputs mix composition effects with random initialization effects.

## What You Should Build

Create a script that:

- samples one initial latent tensor `x_T`
- uses that same latent for two prompts, for example `a cat` and `a dog`
- saves the two outputs and the initial latent tensor

## Minimal Functions/Classes To Write

- `make_shared_latents(shape, seed, device, dtype)`
- `generate_with_latents(pipe, prompt, latents, steps, guidance_scale)`
- `save_latents(path, latents)`

## Expected Console Prints

- latent shape
- seed used for latent creation
- confirmation that the same latent object or copy is reused for both runs

## Expected Saved Artifacts

- `rebuild_outputs/03_shared_latent/init_latents.pt` or `.npy`
- `rebuild_outputs/03_shared_latent/a_cat.png`
- `rebuild_outputs/03_shared_latent/a_dog.png`
- `rebuild_outputs/03_shared_latent/run_config.json`

## Visualization Output To Produce Before Moving On

- a side-by-side comparison image or simple 1x2 panel of the two outputs

The purpose is not semantic success. The purpose is to internalize that only the condition changed.

## What Repo File(s) This Eventually Corresponds To

- [scripts/sdxl_sdipc_utils.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/sdxl_sdipc_utils.py)
- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)

## What To Ignore For Now

- manual UNet calls
- CFG internals
- monolithic versus PoE

## Mastery Checkpoint

You can explain:

- what shared noise controls for
- why the same `x_T` matters scientifically
- why this repo stores trajectory arrays later on

## Stop Condition

Do not proceed until you can prove to yourself that the only changed variable between the two generations is the prompt conditioning.
