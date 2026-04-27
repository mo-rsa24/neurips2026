# 04 Manual CFG Loop

## Goal

Drop below the high-level pipeline and implement classifier-free guidance explicitly in a minimal denoising loop.

## Why This Stage Exists

The repo’s PoE logic is built on score-space manipulation. To understand it, you need to understand CFG explicitly rather than only through a pipeline API.

## What You Should Build

Write a minimal manual sampling loop that:

- loads tokenizer, text encoders, UNet, VAE, and scheduler
- encodes one prompt and the empty prompt
- runs conditional and unconditional UNet calls
- combines them with explicit CFG

Use a small step count first for debugging.

## Minimal Functions/Classes To Write

- `encode_prompt_sdxl(prompt, models, device, dtype)`
- `guided_eps(eps_cond, eps_uncond, guidance_scale)`
- `run_manual_cfg(init_latents, prompt, models, scheduler, ...)`
- `decode_latents(models, latents)`

Key equation to implement:

```python
eps_cfg = eps_uncond + w * (eps_cond - eps_uncond)
```

## Expected Console Prints

- embedding shapes
- latent shapes before and after scheduler scaling
- timestep index
- per-step min/max or norm of `eps_cond`, `eps_uncond`, and `eps_cfg`

## Expected Saved Artifacts

- `rebuild_outputs/04_cfg/manual_cfg.png`
- `rebuild_outputs/04_cfg/run_config.json`

## Visualization Output To Produce Before Moving On

- one image from the manual CFG path
- optionally a small line plot of `||eps_cfg||` over timesteps

## What Repo File(s) This Eventually Corresponds To

- [prototypes/oracle_gap_sdxl/runtime.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/runtime.py)
- [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py)

## What To Ignore For Now

- multi-prompt composition
- oracle diagnostics
- filesystem taxonomy

## Mastery Checkpoint

You can explain:

- why unconditional prediction is needed
- why CFG is a score-space combination
- what objects must be loaded when you stop relying on the pipeline wrapper

## Stop Condition

Do not move on until the manual CFG path produces a plausible image and you can account for every tensor involved in the loop.
