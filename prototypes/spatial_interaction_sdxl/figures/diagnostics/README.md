# Diagnostic Visualizations

These are **debugging / sanity-check** figures, intentionally separate from
the publication figures one level up. They expose the per-pair, per-step,
and per-iteration detail that the summary figures aggregate away.

Use them in this order before launching pilot-scale runs:

1. **`synth_training_curves.py`** — confirm the synthesizer trained.
2. **`d1_pca.py`** — confirm the embedding-space geometry stratifies as
   expected (pure text-encoder pass; no synthesizer needed).
3. **`d3_attention_overlay.py`** — confirm token-group selection and
   layer aggregation are not silently broken on at least one G6 pair.
4. **`dashboard.py`** — one (pair, seed) end-to-end sanity panel.
5. **`d2_per_step_curves.py`**, **`d3_per_step_curves.py`**,
   **`d4_per_pair_scatter.py`** — examine outliers and time dynamics
   that summary figures hide.
6. **`m3_step_trace.py`** — after first M3 inference run, confirm
   overlap actually decreases at active steps.

## Inputs

| Script | Reads | Needs SDXL? |
|---|---|---|
| `d1_pca.py` | (encodes prompts on the fly) | yes |
| `d2_per_step_curves.py` | `metrics/d2_recovery_per_step.json` | no |
| `d3_attention_overlay.py` | pilot trajectory + UNet capture for one cell | yes |
| `d3_per_step_curves.py` | `metrics/d3_overlap.json` | no |
| `d4_per_pair_scatter.py` | `metrics/d4_split.json` | no |
| `m3_step_trace.py` | `summary_m3.json` for one pair-seed | no |
| `synth_training_curves.py` | `synthesizer/<arch>/training_log.json` | no |
| `dashboard.py` | D2/D3/D4 per-step JSONs + optional M2/M3 outputs | no |

## Recommended one-pair sanity sequence

```bash
# After D1, D3 only (no synthesizer needed yet):
python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d1_pca \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/d1_pca.png

python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d3_attention_overlay \
  --pair-slug a_cat__x__a_dog --seed 42 --step-index 25 \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/d3_overlay_cat_dog.png

python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d3_per_step_curves \
  --overlap-json $SPATIAL_INTERACTION_OUT/d3/metrics/d3_overlap.json \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/d3_per_step.png

# After synthesizer training:
python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.synth_training_curves \
  --training-log $SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/training_log.json \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/synth_curves.png

# After D2, D4:
python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d2_per_step_curves \
  --per-step-json $SPATIAL_INTERACTION_OUT/d2/metrics/d2_recovery_per_step.json \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/d2_per_step.png

python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d4_per_pair_scatter \
  --split-json $SPATIAL_INTERACTION_OUT/d4/metrics/d4_split.json \
  --output $SPATIAL_INTERACTION_OUT/diagnostics/d4_scatter.png

# End-to-end dashboard for one pair:
python -m prototypes.spatial_interaction_sdxl.figures.diagnostics.dashboard \
  --pair-slug a_cat__x__a_dog --seed 42 \
  --pair-dir $PILOT_DIR/seed_42/group6_coherent_collision/a_cat__x__a_dog \
  --d2-per-step $SPATIAL_INTERACTION_OUT/d2/metrics/d2_recovery_per_step.json \
  --d3-overlap  $SPATIAL_INTERACTION_OUT/d3/metrics/d3_overlap.json \
  --d4-split    $SPATIAL_INTERACTION_OUT/d4/metrics/d4_split.json \
  --m2-run-dir  $SPATIAL_INTERACTION_OUT/m2_replace \
  --m3-summary  $SPATIAL_INTERACTION_OUT/m3/pairs/a_cat__x__a_dog/seed_42/summary_m3.json \
  --output      $SPATIAL_INTERACTION_OUT/diagnostics/dashboard_cat_dog.png
```

If any of the per-step or per-pair visualizations look wrong (flat lines,
NaN-only, IoU stuck at 1.0, attention maps that don't localize on the
subject), **stop and debug before running the full pilot**.
