# 01 Environment And SDXL Loading

## Goal

Load SDXL from Hugging Face in a minimal script and verify the runtime environment before any sampling logic is introduced.

## Why This Stage Exists

You need to separate environment failures from modeling failures. If imports, dtype, device placement, or model loading are unstable, every later stage becomes harder to diagnose.

## What You Should Build

Create one future script, for example `rebuild/01_environment_and_sdxl_loading.py`, that:

- imports `torch`, `diffusers`, and `transformers`
- chooses a device and dtype
- loads `stabilityai/stable-diffusion-xl-base-1.0`
- prints model/device metadata
- writes a small JSON manifest summarizing the environment

## Minimal Functions/Classes To Write

- `resolve_device() -> torch.device`
- `resolve_dtype(device) -> torch.dtype`
- `load_sdxl_pipeline(model_id, device, dtype)`
- `write_env_manifest(out_path, payload)`

## Expected Console Prints

- torch version
- CUDA available or not
- chosen device
- chosen dtype
- model id
- confirmation that pipeline load succeeded

## Expected Saved Artifacts

- `rebuild_outputs/01_env/env_check.json`

Recommended JSON fields:

- `model_id`
- `device`
- `dtype`
- `torch_version`
- `cuda_available`

## Visualization Output To Produce Before Moving On

No image yet. Produce a tiny text visualization for yourself by printing a readable summary block of the loaded system.

## What Repo File(s) This Eventually Corresponds To

- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [prototypes/oracle_gap_sdxl/runtime.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/runtime.py)

## What To Ignore For Now

- tokenization details
- schedulers
- latent initialization
- prompt comparisons

## Mastery Checkpoint

You can explain:

- why SDXL is the canonical model family here
- why device and dtype are explicit choices
- what the minimum reproducibility manifest should record

## Stop Condition

Do not proceed until loading SDXL is repeatable and the environment JSON is written successfully every time.
