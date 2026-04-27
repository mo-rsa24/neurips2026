# Tweedie-Disagreement SDXL Prototype

This folder contains an isolated prototype of the Tweedie-space disagreement
correction for SDXL composition. It is intentionally separate from the current
paper and production analysis code so the entire experiment can be removed by
deleting this folder and its prototype outputs.

## What it does

- Reads an existing SDXL pair directory with `grid_assets.json`
- Reconstructs the shared PoE start latent from the saved trajectory flat
- Runs an SDXL DDIM sampler with a Tweedie-space disagreement correction
- Supports two correction modes:
  - `gradient_penalty`: spatially gated Tweedie disagreement gradient
  - `co3_balance`: score-space closeness-aware balancing around PoE
- Writes only prototype-local outputs under `experiments/prototypes/...`
- Computes lightweight image comparisons against existing `poe` and `monolithic`
  decoded images when they are available

## Files

- `config.py`: prototype defaults
- `runtime.py`: pair loading, model loading, local trajectory tracker
- `sampler.py`: Tweedie-disagreement DDIM sampler
- `export.py`: prototype asset export, comparison metrics, panel rendering
- `run_pair.py`: CLI entrypoint

## Usage

```bash
python -m prototypes.tweedie_disagreement_sdxl.run_pair \
  --pair-dir /path/to/existing/sdxl/pair_dir \
  --output-dir experiments/prototypes/tweedie_disagreement_sdxl \
  --method co3_balance \
  --steps 50 \
  --guidance 7.5 \
  --co3-beta 0.8 \
  --co3-anchor-weight 2.0 \
  --co3-mix 0.5 \
  --td-active-frac 0.3
```

## Output layout

For a source pair slug `foo_bar`, seed `42`, the runner writes:

```text
experiments/prototypes/tweedie_disagreement_sdxl/
  pairs/
    foo_bar/
      seed_42/
        tweedie_disagreement.png
        trajectory_flat_tweedie_disagreement.npy
        metrics.json
        prototype_assets.json
        comparison_panel.png
```

## Notes

- This prototype does not edit `grid_assets.json` or any mainline metrics files.
- It assumes SDXL base weights are available through Hugging Face / local cache.
- It expects the source pair directory to include a PoE trajectory flat in
  `grid_assets.json`, because that is used to reconstruct the shared `x_T`.
