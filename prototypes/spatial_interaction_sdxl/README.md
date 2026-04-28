# Spatial-Interaction SDXL Prototype

This prototype tests an M2/M3 decomposition of the omitted interaction field
in PoE diffusion composition and proposes two partial corrections targeted at
the **spatial co-occurrence component** of that field.

## Thesis

```
g_{12,t}(x_t) := eps_theta(x_t, e_J) - eps_PoE(x_t)
              ~ g_M2(x_t) + g_M3-spatial(x_t) + residual
```

- **M2** lives in the text encoder. The joint embedding `e_J = E("a A and a B")`
  carries information not in the linear span of singleton embeddings. A learned
  synthesizer `e_hat_J = f(e_A, e_B, e_empty)` can recover a measurable fraction
  of `g_{12,t}` when fed back through the UNet.
- **M3-spatial** lives in the UNet's cross-attention. Branch-wise attention maps
  for the two concept tokens overlap on hard-collision pairs (G6); pushing them
  apart via inner-loop x_t gradient steps approximates the spatial-allocation
  component of `g_{12,t}`.
- **Residual** is M1 (data-level interaction) plus parts of M3 outside the
  spatial subspace. Forbidden by identifiability for the M1 share; out of scope
  for the rest.

## Layout

```
spatial_interaction_sdxl/
  config.py              Canonical defaults + dataclasses
  runtime.py             Re-exports oracle_gap_sdxl helpers + pilot iterator
  embeddings/            M2 synthesizer (dataset, model, train, infer)
  attention/             M3 utilities (gradient-attention, overlap losses, AD-PoE sampler)
  diagnostics/           D1, D2, D3, D4 measurement scripts
  methods/               m2_run_repair, m3_run_adpoe, m23_combined inference scripts
  eval/                  Score outputs against joint probes + BLIP-VQA, aggregate
  figures/               F1-F8 paper-figure producers
  figures/diagnostics/   Per-pair / per-step debugging visualizations
  tests/                 Smoke and unit tests
```

## Workflow

1. **Phase 0** (done by this scaffold): directory + skeleton + import wiring.
2. **Phase 1** Diagnostics that need no synthesizer:
   - `python -m prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality`
   - `python -m prototypes.spatial_interaction_sdxl.diagnostics.d3_attention_overlap`
3. **Phase 2** Train the embedding synthesizer:
   - `python -m prototypes.spatial_interaction_sdxl.embeddings.train`
4. **Phase 3** Diagnostics that depend on the synthesizer:
   - `python -m prototypes.spatial_interaction_sdxl.diagnostics.d2_score_recovery`
   - `python -m prototypes.spatial_interaction_sdxl.diagnostics.d4_decomposition`
5. **Phase 3.5 — DECISION GATE.** Read F1-F4 and consult the table below
   before any method run.
6. **Phase 4-6** Method inference (M2, M3, combined).
7. **Phase 7** Evaluate via the existing `scripts/eval_joint_probes.py` and
   `scripts/eval_blip_vqa.py`, aggregate.
8. **Phase 8** Boundary characterization (G6 prior insufficiency).

## Decision Gate

| `alpha_M2` high | `alpha_spatial` high | Action |
|---|---|---|
| Yes | Yes | Combined M2+M3. |
| Yes | No  | M2-only. |
| No  | Yes | M3-only. |
| No  | No  | Diagnostic-only paper; no method runs. |

`alpha_M2` and `alpha_spatial` are reported by D4.

## Outputs

Everything writes under
`$SPATIAL_INTERACTION_OUT/<run_name>/{metrics,figures,pairs,...}` where
`$SPATIAL_INTERACTION_OUT` defaults to
`/home/molefe/PhD/neurips2026/experiments/prototypes/spatial_interaction_sdxl`.
The pilot directory defaults to `$PILOT_DIR` if set or
`/home/molefe/PhD/neurips2026/debug_runs/run_taxonomy_smoke` as a fallback.

## What this prototype does NOT do

- It does not retrain the SDXL backbone.
- It does not propose to recover the joint distribution from singleton image
  marginals (the M1 identifiability bound stands).
- It does not solve G5 (prior entanglement). Predicted to help G4 and G6.
- It does not produce final-run benchmark numbers; everything is pilot-grade.

See [the top-level project plan](../../plans/08_spatial_interaction_project_plan.md)
for the full design and verification protocol, and
[`figures/diagnostics/README.md`](figures/diagnostics/README.md) for the
recommended per-pair sanity sequence to run before launching the pilot.

For the *why* behind the project — the M1/M2/M3 derivation, the third-prompt
failure that motivated this direction, the per-diagnostic interpretive
rationale, and the limits we will not cross — see the pedagogical
documentation tree at
[`docs/spatial_interaction/00_overview.md`](../../docs/spatial_interaction/00_overview.md).
