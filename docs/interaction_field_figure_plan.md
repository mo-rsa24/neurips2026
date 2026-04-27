# Interaction-Field Figure Plan

This document is a companion planning note to [FIGURE_PIPELINE.md](../FIGURE_PIPELINE.md). It does not replace the current paper pipeline. Instead, it explains how an interaction-field / composability-gap analysis layer should fit on top of the existing SDXL pilot assets and the isolated prototype outputs under `experiments/prototypes/tweedie_disagreement_sdxl`.

## Summary

The existing `FIGURE_PIPELINE.md` already covers:

- the six-group taxonomy,
- qualitative trajectory and endpoint figures,
- output-level evaluations,
- the heavy quantitative composability-gap run.

This note adds a mechanistic analysis layer focused on the missing interaction term `g_{12,t}` and on structured correction methods in `prototypes/tweedie_disagreement_sdxl`.

The document is meant to make four things explicit:

- where the new analysis fits in the paper narrative,
- which categories of concept interaction to study,
- which experiments and metrics to run,
- which visualizations are worth generating first.

## Position in the Existing Pipeline

This work should fit into the current figure workflow as two additional analysis waves:

### Wave 1.75 - Interaction-Field Diagnostics

Seed-42, representative-pair, figure-first analysis.

Use this wave to generate fast, legible diagnostics on one representative pair per taxonomy group. The goal is to explain where PoE fails and whether the current structured correctors reduce conflict in a visible and measurable way.

### Wave 2.5 - Interaction-Field Quantification

Groupwise aggregation over more pairs and seeds.

Use this wave to quantify how disagreement metrics, predictor signals, and correction benefit vary across the six-group taxonomy. This wave should support claims about robustness and group-specific behavior.

Both waves should consume:

- the same canonical pair directories already used by `FIGURE_PIPELINE.md`,
- prototype outputs written under `experiments/prototypes/tweedie_disagreement_sdxl`.

This note assumes the canonical paper assets remain unchanged. Prototype outputs should remain isolated from the main figure pipeline data products.

## Interaction Categories

These categories add a mechanistic interpretation layer on top of the existing six-group taxonomy. They do not replace the paper taxonomy. They provide a second axis for explaining why the composability gap appears.

### Category A - Negligible Interaction

Use for pairs where PoE should already be close to the semantic joint because the missing interaction term is small.

Typical examples:

- co-occurrence pairs,
- clean style-content factorization,
- strongly disentangled concept pairs.

### Category B - Structured Spatial Interaction

Use for pairs where the main missing term is layout, exclusion, or object allocation.

Typical examples:

- dual-object pairs,
- coherent-collision pairs,
- object-object co-occurrence with overlap risk.

### Category C - Structured Feature Interaction

Use for pairs where concepts compete in a shared feature channel rather than in spatial layout.

Typical examples:

- attribute-object tension,
- prior-entanglement pairs,
- material or texture conflict.

### Category D - Role / Scene Allocation Interaction

Use for pairs where one concept provides context and the other provides foreground content.

Typical examples:

- object-scene pairs,
- object-weather pairs,
- object-environment mismatches.

### Category E - Complex / Hard-to-Recover Interaction

Use for pairs where no simple joint-free corrector is expected to fully recover the semantic joint.

Typical examples:

- severe slot competition,
- highly entangled OOD combinations,
- concept pairs requiring strong semantic binding.

## Experimental Program

### Experiment Family 1 - Descriptive Diagnostics

Goal: measure where and when PoE diverges from semantic composition.

Recommended scope:

- start with the six representative pairs at seed `42`,
- then expand to all pairs in the pilot set if the first pass is informative.

Compare:

- `prompt_a`,
- `prompt_b`,
- `monolithic`,
- `poe`,
- prototype correction outputs such as:
  - `gradient_penalty`,
  - `co3_balance`,
  - `two_region_split`,
  - `proto_mask_layout`.

Main questions:

- Does disagreement peak early or persist across the trajectory?
- Do failures cluster by taxonomy group?
- Do correction methods reduce conflict or only move samples around?

### Experiment Family 2 - Predictor Analysis

Goal: test whether semantic-vs-PoE failure is predictable from marginal-only signals.

Candidate predictors:

- Tweedie disagreement energy,
- early-step disagreement AUC,
- peak disagreement timestep,
- singleton saliency overlap,
- proto-mask separation,
- activation norm imbalance,
- conflict concentration in top-activation spatial regions.

Targets:

- endpoint gap between PoE and monolithic,
- trajectory gap between PoE and monolithic,
- BLIP-VQA delta,
- joint-probe delta,
- group-specific artifact incidence.

Main questions:

- Which marginal-only signals best predict the composability gap?
- Are early-step signals more predictive than full-trajectory summaries?
- Do different groups need different predictors?

### Experiment Family 3 - Correction Experiments

Goal: test whether simple structured surrogates for the missing interaction term reduce artifacts or narrow the gap.

Methods to compare:

- raw `poe`,
- `gradient_penalty`,
- `co3_balance`,
- `two_region_split`,
- `proto_mask_layout`.

Evaluation criteria:

- improvement versus PoE,
- movement toward monolithic behavior,
- probe improvement,
- whether gains are group-specific or general.

Main questions:

- Which structured correctors help most in spatial-conflict regimes?
- Which methods help only visually but not semantically?
- Are any methods reliably neutral or destabilizing?

## Metrics

### Tier 1 - Metrics to Prioritize First

These should be the default metrics in this note because they align with the current prototype structure and avoid scope creep.

- `tweedie_disagreement_auc`
  Integrated disagreement over timesteps.
- `tweedie_disagreement_peak`
  Maximum disagreement value over timesteps.
- `tweedie_disagreement_t_peak`
  Timestep where peak disagreement occurs.
- `tweedie_disagreement_early_auc`
  Same metric restricted to early timesteps.
- `singleton_saliency_overlap`
  Overlap of normalized singleton activation maps.
- `proto_mask_separation`
  Degree to which inferred masks occupy separate regions.
- `endpoint_distance_to_monolithic`
  How far PoE or a corrector ends from the semantic joint.
- `endpoint_distance_to_poe`
  Whether a corrector makes a meaningful intervention.
- `joint_probe_delta_vs_poe`
  Change in joint correctness relative to PoE.
- `blip_vqa_delta_vs_poe`
  Change in BLIP-VQA relative to PoE.

### Tier 2 - Optional Follow-On Metrics

These should be listed as follow-up ideas, not core requirements for the first pass.

- score-space cosine disagreement,
- Jacobian disagreement or curvature proxies,
- cross-attention overlap,
- CLIP embedding distance to monolithic,
- detector-based object separation metrics for dual-object groups.

## Visualizations

### Figure I1 - Representative Correction Panel

Layout: one row per representative pair, columns for:

- `prompt_a`,
- `prompt_b`,
- `monolithic`,
- `poe`,
- best correction result,
- one compact disagreement summary.

Purpose: show how failure mode changes by group and whether correction visibly helps.

### Figure I2 - Disagreement Trajectory Grid

Layout: 3x2 grid over the six representative pairs.

Each panel should plot disagreement over timestep for PoE and selected correction methods.

Purpose: show whether failures are early-step layout failures, persistent conflicts, or near-zero-interaction cases.

### Figure I3 - Groupwise Interaction Strength Distribution

Plot box or violin plots of disagreement AUC or peak, grouped by the six paper taxonomy groups.

Purpose: connect the interaction metric to the current taxonomy already used in `FIGURE_PIPELINE.md`.

### Figure I4 - Predictor vs Gap Scatter

Plot one marginal-only predictor on the x-axis and one semantic gap target on the y-axis, colored by group.

Purpose: support the claim that some of the composability gap is predictable from marginal geometry alone.

### Figure I5 - Method Benefit by Group

Plot grouped bars or slope charts for each correction method, summarized by group.

Metrics to show:

- probe improvement,
- BLIP-VQA improvement,
- endpoint-gap reduction.

Purpose: show that different correction strategies help different interaction regimes.

### Figure I6 - Single-Pair Interaction Explainer

Plot one or two exemplar pairs showing:

- singleton saliency maps,
- overlap/conflict map,
- proto masks,
- final corrected sample.

Purpose: make the proposed mechanism visually interpretable.

## Suggested Execution Stages

### Stage A - Representative-Pair Feasibility Pass

Run on:

- six representative pairs,
- seed `42`,
- all current prototype methods.

Outputs to prioritize:

- representative correction panel,
- disagreement trajectory grid,
- single-pair interaction explainer.

### Stage B - Representative-Pair Robustness Pass

Run on:

- six representative pairs,
- all pilot seeds.

Outputs to prioritize:

- method benefit by group,
- metric stability over seeds,
- summary tables with means and uncertainty.

### Stage C - Full Taxonomy Quantification

Run on:

- all pilot pairs,
- seed `42` first,
- all pilot seeds only if the first pass is promising and affordable.

Outputs to prioritize:

- groupwise interaction-strength distributions,
- predictor-vs-gap scatter plots,
- compact ranking of which groups are most interaction-dominated.

## Interface / Output Expectations

This plan should remain analysis-only and should not require changes to canonical paper assets.

Expected outputs from prototype runs:

- corrected image,
- flat trajectory,
- `metrics.json`,
- `prototype_assets.json`,
- comparison panel.

Recommended future extension:

Expand `metrics.json` into a richer interaction summary bundle containing:

- per-timestep disagreement curves,
- overlap curves,
- scalar summaries,
- method metadata.

Keep prototype outputs isolated from:

- canonical `grid_assets.json`,
- mainline pair directories,
- paper-run metrics files.

## Validation Checklist

- Representative-pair figures use the same seed and pair ordering as the main figure pipeline.
- Groupwise plots aggregate by the existing six paper groups.
- Every correction method is evaluated relative to PoE, not only in raw absolute terms.
- Any claimed improvement must be reflected in at least one semantic or probe-based metric, not only visual inspection.
- Low-interaction groups should show lower disagreement summaries than coherent-collision groups.
- Early-step disagreement should be explicitly checked for structured spatial conflicts.

## Assumptions

- `FIGURE_PIPELINE.md` remains the canonical end-to-end paper pipeline.
- This markdown is a companion planning note, not a replacement pipeline.
- The current prototype methods are treated as structured interaction surrogates, not as exact recovery methods.
- `seed 42` remains the default for qualitative and explainer figures.
- Multi-seed aggregation is reserved for robustness claims.
- The first implementation pass should stay focused on Tier 1 metrics and the fixed figure slate above.
