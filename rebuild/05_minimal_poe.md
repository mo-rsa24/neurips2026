# 05 Minimal PoE

## Goal

Implement the base PoE composition term explicitly using two singleton prompts and the unconditional branch.

## Why This Stage Exists

This is the first stage where you reproduce the central operational object of the repo rather than a prerequisite around it.

## What You Should Build

Extend the manual UNet path to compute:

- `eps_a`
- `eps_b`
- `eps_uncond`
- `eps_poe = eps_a + eps_b - eps_uncond`

Then run one denoising path using `eps_poe`.

Use a simple test pair like `a cat` and `a dog`.

## Minimal Functions/Classes To Write

- `predict_eps_for_prompt(prompt, latents, timestep, models, ...)`
- `poe_eps(eps_a, eps_b, eps_uncond)`
- `run_poe(init_latents, prompt_a, prompt_b, models, scheduler, ...)`

Key equation to implement:

```python
eps_poe = eps_a + eps_b - eps_uncond
```

## Expected Console Prints

- norms of `eps_a`, `eps_b`, `eps_uncond`
- norm of `eps_poe`
- prompt pair

## Expected Saved Artifacts

- `rebuild_outputs/05_poe/poe.png`
- `rebuild_outputs/05_poe/run_config.json`

## Visualization Output To Produce Before Moving On

- one PoE-generated PNG

This is the first direct visual test of score-level composition.

## What Repo File(s) This Eventually Corresponds To

- [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py)
- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)

## What To Ignore For Now

- semantic joint prompt baseline
- trajectory saving
- taxonomy

## Mastery Checkpoint

You can explain:

- why unconditional subtraction appears in PoE
- why this is the Bayes base term in operational form
- why this stage still does not capture the missing interaction field

## Stop Condition

Do not move on until the PoE path runs from scratch and produces a saved image from a pair of prompts.
