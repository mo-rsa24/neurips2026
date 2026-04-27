# Interaction Diagnostic Suite

This note turns the interaction-gap discussion into a concrete implementation and figure plan. Its goal is to produce a paper-facing diagnostic suite that makes the omitted interaction field legible at three levels:

1. mechanistic trajectory dynamics over denoising time,
2. output-level semantic consequences at the decoded endpoints,
3. groupwise separation between success regimes and failure regimes.

The suite is designed for the current SDXL 5-seed pilot and assumes the existing canonical taxonomy and representative pairs.

## Main Decision

Do **not** lead with raw latent trajectory MSE as the main interaction-gap metric.

The current SDXL pilot bundle already computes same-seed, same-step latent MSE between `monolithic` and `poe`, so the failure of that metric is not explained by an obvious seed-mismatch implementation bug. The problem is that

- latent MSE between independently evolved trajectories measures path separation, not the interaction field directly,
- it mixes semantic disagreement with benign style/background variation,
- it is strongly affected by stochastic instability and scheduler dynamics,
- the current within-anchor normalization is terminal-only, not stepwise.

Latent MSE remains useful as a **secondary path-geometry diagnostic**, but the primary dynamic metric should be an **offline oracle residual** or a mathematically equivalent **Tweedie-gap** computed at the same saved `x_t`.

## Metric Suite

### Tier A: Primary dynamic mechanistic metric

Use an offline score-space proxy evaluated on saved PoE trajectory states.

For each saved PoE latent `x_t` and timestep `t`, compute:

- `eps_a(x_t, t)`
- `eps_b(x_t, t)`
- `eps_uncond(x_t, t)`
- `eps_joint(x_t, t)`
- `eps_poe(x_t, t) = eps_a + eps_b - eps_uncond`

Then define:

- `oracle_residual_l2_t = ||eps_joint - eps_poe||_2`
- `oracle_residual_mean_abs_t = mean(abs(eps_joint - eps_poe))`

This is the closest empirical proxy to the omitted interaction field when the semantic joint is available for evaluation.

Recommended aggregated summaries:

- `oracle_auc`
- `oracle_early_auc`
- `oracle_peak`
- `oracle_peak_step`
- `oracle_onset_step`

Definition notes:

- `oracle_auc`: trapezoidal integral of `oracle_residual_l2_t` over all steps
- `oracle_early_auc`: same integral over the first 30% of steps
- `oracle_peak`: max over steps
- `oracle_peak_step`: argmax over steps
- `oracle_onset_step`: first step above a stepwise noise-calibrated band or a fixed per-run threshold

### Tier A': Joint-free predictive proxy

Compute a proxy from the singleton marginals alone on the same saved `x_t`.

Use the existing disagreement construction from the oracle prototype:

- `disagreement_proxy_t`

This is not the main claim metric. Its role is:

- predict which pairs are likely to exhibit a large oracle residual,
- support future corrective methods,
- connect the measurement program back to marginal-only structure.

Recommended summaries:

- `proxy_auc`
- `proxy_peak`
- `proxy_peak_step`
- `corr_proxy_oracle_within_seed`

### Tier B: Output-level semantic consequence metrics

Keep two endpoint metrics:

- `clip_mono_poe_gap = 1 - cos(CLIP(mono), CLIP(poe))`
- `joint_correctness_score`

Use them for different jobs:

- `clip_mono_poe_gap`: group-agnostic semantic divergence between methods
- `joint_correctness_score`: semantic correctness / failure mode evidence

Interpretation:

- high oracle residual + high CLIP gap + low joint correctness is the clean failure signature,
- low oracle residual + low CLIP gap + high joint correctness is the clean success signature.

### Tier C: Secondary path-geometry metric

Retain:

- `d_t_mono = mse(z_t^mono, z_t^poe)`

but only after fixing the normalization:

- compute a **stepwise** within-PoE noise band, not a terminal-only groupwise band reused across all steps,
- report it as path separation / temporal context, not as the main interaction-field proxy.

This keeps the earlier latent-MSE intuition alive without overclaiming.

## What Can Be Computed From Existing Pilot Outputs

### No rerun needed

The existing pilot outputs already support:

- `d_t_mono` from saved trajectory flats
- `clip_mono_poe_gap`
- `joint_correctness_score`
- decoded endpoints for `prompt_a`, `prompt_b`, `monolithic`, `poe`

### Offline UNet evaluation needed, but no image regeneration needed

The missing mechanistic layer can be computed from the existing pilot by reusing the saved PoE trajectory flats:

- `trajectory_flat_poe.npy` already stores the PoE latent states across timesteps
- the offline evaluator only needs to reload the SDXL model and run forward passes on those saved states
- no new sampling run is required

This is the recommended way to produce a primary dynamic proxy for the interaction field.

## Recommended Code Changes

### 1. New evaluator: offline interaction-gap metrics

Add:

- `scripts/eval_interaction_gap_offline.py`

Purpose:

- read saved `trajectory_flat_poe.npy` for one or more pair directories,
- reconstruct the timestep schedule used by the pilot,
- run SDXL UNet on each saved PoE `x_t`,
- compute `eps_a`, `eps_b`, `eps_uncond`, `eps_joint`,
- write per-step and per-seed summaries.

Inputs:

- `--data-dir`
- `--pairs`
- `--seeds`
- `--steps`
- `--guidance`
- `--device`
- `--dtype`

Outputs:

- `interaction_gap_timeseries.json`
- `interaction_gap_summary.json`

Suggested record schema:

```json
{
  "pair_slug": "...",
  "taxonomy_group_key": "...",
  "seed": 42,
  "step": 17,
  "timestep": 640,
  "oracle_residual_l2": 0.0,
  "oracle_residual_mean_abs": 0.0,
  "disagreement_proxy_t": 0.0,
  "tweedie_gap_l2": 0.0,
  "latent_gap_mse": 0.0
}
```

Suggested per-seed summary fields:

- `oracle_auc`
- `oracle_early_auc`
- `oracle_peak`
- `oracle_peak_step`
- `oracle_onset_step`
- `proxy_auc`
- `proxy_peak`
- `corr_proxy_oracle_within_seed`
- `latent_gap_auc`
- `clip_mono_poe_gap`
- `joint_correctness_mono`
- `joint_correctness_poe`
- `joint_correctness_delta`

Implementation note:

- start by adapting `prototypes/oracle_gap_sdxl/metrics.py` into a script that evaluates the stored PoE trajectory states rather than resampling a new trajectory;
- keep the prototype implementation as the mathematical reference.

### 2. New renderer: representative mechanistic + semantic panel

Add:

- `scripts/render_interaction_diagnostic_panel.py`

Purpose:

- create the main reader-facing figure that co-visualizes trajectory metrics and decoded endpoints.

Recommended single-group row layout:

- left: trajectory curve panel
- center: `monolithic` decoded endpoint
- right: `poe` decoded endpoint

Trajectory panel contents:

- mean `oracle_residual_l2_t` over seeds
- shaded SEM or bootstrap CI
- optional dashed `disagreement_proxy_t` on a secondary axis
- optional faint grey `d_t_mono` line for context only
- vertical marker at mean `oracle_peak_step`
- small text box with:
  - `oracle_auc`
  - `clip_mono_poe_gap`
  - `joint_correctness_poe`

Endpoint panel contents:

- same pair and same seed used for the displayed trajectory row,
- optionally annotate PoE failure type from the probe stack:
  - omission
  - dominance
  - hybridization
  - drift

Suggested figure variants:

- `interaction_diagnostic_3x2.png`
  - six rows in canonical G1-G6 order
  - one representative pair per group
- `interaction_diagnostic_single_pair.png`
  - larger standalone panel for one representative case, especially G6

### 3. Extend grouped plotting

Either extend `scripts/plot_gap_analysis.py` or add a focused plotter:

- `scripts/plot_interaction_gap_groupwise.py`

This should produce:

- `plot_interaction_gap_curves_groupwise.png`
- `plot_interaction_gap_summary_groupwise.png`

Recommended grouped plots:

1. groupwise mean `oracle_residual_l2_t` curves with variance bands
2. grouped bar or dot plot of:
   - `oracle_auc`
   - `oracle_peak`
   - `oracle_onset_step`
3. grouped alignment plot:
   - `oracle_auc` vs `clip_mono_poe_gap`
   - `oracle_auc` vs `joint_correctness_delta`

### 4. Fix the latent-gap normalization

Update the temporal-gap summary code so the latent-MSE context plot uses:

- stepwise within-PoE mean and variance by group,
- not a terminal-only within-group threshold reused across all steps.

This can live in:

- `scripts/build_sdxl_pilot_gap_metrics.py`
- `scripts/plots/groupwise.py`

If compute or time is limited, this is lower priority than the offline oracle evaluator.

## Figure Plan

### Figure D1: Representative interaction diagnostic panel

This is the main co-visualization figure.

Layout:

- `3 x 2` grid, one cell per taxonomy group
- each cell contains:
  - top: trajectory curve
  - bottom-left: monolithic endpoint
  - bottom-right: PoE endpoint

Per-cell title:

- group label
- canonical representative pair

Trajectory legend:

- solid red: `oracle_residual_l2_t`
- dashed blue: `disagreement_proxy_t`
- faint grey: `d_t_mono` path-separation context

Caption claim:

- low-interaction groups show low residual and matched endpoints,
- failure groups show higher residual and visibly degraded PoE endpoints,
- the dynamic peak or sustained elevation corresponds to the observed failure mode.

### Figure D2: Groupwise interaction-gap summary

This is the primary quantitative figure.

Layout:

- left panel: grouped bars or dots for `oracle_auc`
- middle panel: grouped bars or dots for `clip_mono_poe_gap`
- right panel: grouped bars or dots for `joint_correctness_delta = mono - poe`

Use identical group ordering G1-G6.

Caption claim:

- success groups cluster at low oracle AUC / low CLIP gap / low semantic delta,
- failure groups cluster at high oracle AUC / high CLIP gap / large semantic delta,
- G3 is allowed to behave as a boundary case.

### Figure D3: Groupwise temporal curves

Layout:

- one axis with six mean `oracle_residual_l2_t` curves by group
- same-color CI bands
- optional onset markers

Use this to show:

- when the interaction gap becomes active,
- whether it is early and persistent or late and mild,
- whether the groups separate dynamically, not just at endpoints.

### Appendix Figure D4: Pair pages

For each representative pair, render a larger pair-specific page:

- top-left: trajectory curves
- top-right: heatmap at peak residual step
- bottom row: `prompt_a`, `prompt_b`, `monolithic`, `poe`
- right-side text block with:
  - oracle summaries
  - CLIP gap
  - joint probe summary
  - dominant failure mode

This is the best place to show G6 in detail.

## Interpretation Rules

### Strong success case

- low `oracle_auc`
- low `clip_mono_poe_gap`
- high `joint_correctness_poe`
- endpoint images show mono and PoE both semantically correct

Expected groups:

- G1
- G2

### Boundary case

- moderate `oracle_auc`
- moderate CLIP gap
- variable probe scores across seeds
- some PoE seeds succeed, some fail

Expected group:

- G3

### Strong failure case

- high `oracle_auc`
- early or persistent residual curve
- high CLIP gap
- low PoE joint correctness
- endpoint images show omission, dominance, hybridization, or drift

Expected groups:

- G4
- G5
- G6

Do not force an ordering within G4-G6. If the pilot says G5 is worse than G6, that is scientifically acceptable.

## Paper Claim Enabled By This Suite

This suite supports a four-layer evidentiary stack:

1. formal: PoE omits `g_{12,t}`
2. mechanistic: the omitted term has a measurable trajectory-level proxy on saved states
3. semantic: larger trajectory-level proxy corresponds to larger mono-vs-PoE semantic divergence
4. visual: the high-gap cases are exactly the cases where PoE endpoints fail while mono succeeds

The key claim should be:

> The omitted interaction field is not merely a post hoc interpretation of endpoint differences. When evaluated on shared PoE states, the semantic-joint correction term becomes active over denoising time, grows systematically in the failure regimes, and predicts the endpoint-level semantic gap between PoE and monolithic generation.

## Priority Order

Implement in this order:

1. `scripts/eval_interaction_gap_offline.py`
2. `scripts/render_interaction_diagnostic_panel.py`
3. groupwise summary plotter for oracle AUC / CLIP gap / probe delta
4. stepwise within-PoE normalization for the legacy latent-MSE plot

If only one new thing is built before the paper draft stabilizes, it should be the offline interaction-gap evaluator plus the representative 3x2 panel.
