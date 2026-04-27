# Oracle Gap SDXL Prototype

This folder contains an isolated prototype for diagnosing strict-PoE failure in
SDXL by comparing the marginal PoE branch against an oracle joint prompt branch.

The prototype is intentionally separate from the production gap-analysis stack.
It reads existing SDXL pair assets and writes all outputs under:

`experiments/prototypes/oracle_gap_sdxl/<run_name>/`

## What it computes

- `eps_A`, `eps_B`, `eps_uncond`, `eps_joint`
- `eps_poe = eps_A + eps_B - eps_uncond`
- `oracle_residual = eps_joint - eps_poe`
- timestep-level residual magnitudes
- a marginal-only Tweedie disagreement proxy
- per-seed peak/onset summaries
- prototype-only figures

## Entry point

```bash
python -m prototypes.oracle_gap_sdxl.run_diagnostics \
  --data-dir /path/to/existing/sdxl/run_root \
  --output-dir experiments/prototypes/oracle_gap_sdxl \
  --steps 50 \
  --guidance 7.5 \
  --oracle-threshold 5.0 \
  --save-heatmaps \
  --save-raw-arrays
```

## Outputs

- `metrics/oracle_gap_timeseries.json`
- `metrics/oracle_gap_summary.json`
- `pairs/<pair_slug>/oracle_gap_peak_step.png`
- `pairs/<pair_slug>/oracle_gap_heatmap_peak.png`
- optional `pairs/<pair_slug>/oracle_gap_heatmap_peak.npy`
- `figures/oracle_gap_timeline.png`
- `figures/oracle_vs_poe_trajectory.png`
- `figures/oracle_gap_heatmap_panel.png`

## Notes

- The oracle prompt is currently the naive joint prompt `"A and B"`.
- Existing run roots are never modified.
- If the source run lacks replayable flat trajectories, the prototype falls back to a deterministic seed-based latent initialization.
