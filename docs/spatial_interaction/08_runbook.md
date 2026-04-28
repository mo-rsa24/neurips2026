# Runbook — Test the Pipeline End-to-End

This is the **operational** companion to the pedagogical docs in
`docs/spatial_interaction/00–07`. Each section gives a command, says
what it does, what it writes, and how its output is interpreted in terms
of the hypotheses laid out in
[`00_overview.md`](00_overview.md) and
[`03_diagnostics_rationale.md`](03_diagnostics_rationale.md).

The flow is:

```
0  environment    →  1  pilot data    →  2  no-synth diagnostics
                                          (D1, D3)
                  →  3  synth training →  4  synth-dependent diagnostics
                                          (D2, D4)
                                          [DECISION GATE]
                  →  5  method runs    →  6  probe scores
                  →  7  aggregation    →  8  paper figures
                                       →  9  diagnostic figures
```

Total wall-clock on RTX 5090 32 GB, G6 × 3 pairs × 1 seed: **~30–40 min**.

---

## 0 — Environment

**Why this step exists.** Every command below resolves the same paths.
Sourcing this once saves typing and avoids accidental cross-runs into
production directories.

**Run.**

```bash
cat > /tmp/spatial_env.sh << 'EOF'
export PILOT_DIR="/home/molefe/PhD/neurips2026/experiments/test_pilot"
export SPATIAL_INTERACTION_OUT="/home/molefe/PhD/neurips2026/experiments/prototypes/spatial_interaction_sdxl"
export PAPER_FIGS="/home/molefe/PhD/neurips2026/paper/figures/spatial_interaction"
export PYTHONPATH="/home/molefe/PhD/neurips2026"
export HF_HUB_OFFLINE=1
export HF_HOME=/home/molefe/PhD/neurips2026/.hf_cache
export PY=/home/molefe/micromamba/envs/jaxstack/bin/python
mkdir -p "$SPATIAL_INTERACTION_OUT/diagnostics" "$PAPER_FIGS"
EOF
source /tmp/spatial_env.sh
```

**What it does.**

- `PILOT_DIR` — input fixtures (per-pair-seed `grid_assets.json` +
  `trajectory_flat_*.npy` + decoded PNGs).
- `SPATIAL_INTERACTION_OUT` — every diagnostic / synthesizer / method
  run writes here.
- `PAPER_FIGS` — final F1–F8 PNGs.
- `HF_HUB_OFFLINE=1` + `HF_HOME=…/.hf_cache` keeps SDXL weights local
  and forbids unintended downloads.
- `PY` is the project's `jaxstack` env interpreter that has torch +
  diffusers + transformers installed.

---

## 1 — Pilot data

**Why.** Diagnostics D2/D3/D4 and methods M2/M3/M23 all read saved
PoE trajectory states `x_t` from per-pair-seed cells. Without these,
nothing downstream has data. We use the canonical generator
[`scripts/run_taxonomy_with_sdipc.py`](../../scripts/run_taxonomy_with_sdipc.py)
because it produces the exact on-disk layout the rest of the pipeline
expects.

**Run.**

```bash
PYTHONPATH="/home/molefe/PhD/eccv2026/scripts:/home/molefe/PhD/neurips2026" \
$PY /home/molefe/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py \
  --output-dir "$PILOT_DIR" \
  --groups group6_coherent_collision \
  --max-per-group 3 \
  --seeds 42 --grid-seed 42 \
  --num-inference-steps 25 \
  --execution-mode base_only --no-sdipc --skip-existing
```

**Produces.** Three pair-seed directories under
`$PILOT_DIR/group6_coherent_collision/`:

- `a_cat__x__a_dog/`, `a_lion__x__a_horse/`, `a_cow__x__a_horse/`
- each with `solo_a.png`, `solo_b.png`, `monolithic.png`, `poe.png`
- and `grid_assets.json` + `grid_assets/trajectory_flat_*.npy` for the
  four conditions.

**How it helps.** This is the *only* step that depends on the sibling
`eccv2026` repo. Everything below uses
`PYTHONPATH=/home/molefe/PhD/neurips2026` only, so this step has to run
once and the rest is portable.

**How to read the result.** Open any of the four PNGs per cell and
visually confirm: `solo_a` shows a recognizable A, `solo_b` shows B,
`monolithic` typically shows both, `poe` typically hybridizes. That
qualitative ordering is what every later diagnostic explains
quantitatively.

---

## 2 — Diagnostics that don't need a synthesizer

### 2.1 D1 — embedding orthogonality (~2 minutes)

**Why.** Tests **H1**: the joint embedding `e_J = E("a A and a B")` carries
information not in `span(e_A, e_B, e_∅)`. If this is small, M2 cannot
help. If this is large on the failure groups, the embedding-repair
direction is justified. D1 ignores pilot seeds entirely — it operates on
the full canonical taxonomy via its text encoders.

**Run.**

```bash
$PY -m prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality \
  --output-run-name d1_test
```

**Produces.**

- `$SPATIAL_INTERACTION_OUT/d1_test/metrics/d1_rho.json` — per-pair
  ρ values in three operationalizations (`pooled`, `seq_mean`, `seq_frob`).
- `$SPATIAL_INTERACTION_OUT/d1_test/metrics/d1_rho_summary.json` — group
  means and bootstrap CIs.

**How to read the result.** ρ ∈ [0, 1]. Small means `e_J` is essentially
in the singleton span; large means `e_J` adds a direction PoE never sees.
Expected stratification: G1/G2 small, G4/G5/G6 larger. **F1** plots this.

### 2.2 D3 — attention overlap predicts failure (~3 minutes)

**Why.** Tests **H3**: branch-wise cross-attention overlap on subject
tokens at saved PoE `x_t` correlates with PoE failure. If high overlap
correlates with low joint-correctness, AD-PoE has a real signal to act
on. If not, the spatial-allocation hypothesis is wrong.

**Run.**

```bash
$PY -m prototypes.spatial_interaction_sdxl.diagnostics.d3_attention_overlap \
  --output-run-name d3_test \
  --pilot-dir "$PILOT_DIR" \
  --resolutions 16 --n-snapshots 5
```

**Produces.**

- `$SPATIAL_INTERACTION_OUT/d3_test/metrics/d3_overlap.json` — per-pair-seed-step
  IoU-soft / JS / mass overlap values.
- `$SPATIAL_INTERACTION_OUT/d3_test/metrics/d3_regression.json` —
  per-group Spearman correlation of overlap vs `1 - joint_correctness`.

**How to read the result.** Spearman ρ should be positive on G4/G6
(higher overlap → more failure) and weak on G5 (failure is featural
there, not spatial). **F3** plots this.

---

## 3 — Train the embedding synthesizer

**Why.** M2 hinges on a learned mapping `(e_A, e_B, e_∅) → ê_J`.
Without a trained synthesizer, D2/D4 and M2 cannot run.

**Run** (5k steps, batch 32, ~7–10 min on RTX 5090):

```bash
$PY -m prototypes.spatial_interaction_sdxl.embeddings.train \
  --arch residual_mlp \
  --num-steps 5000 \
  --n-train-pairs 4000 \
  --n-taxonomy-oversample 500 \
  --n-supercategory-oversample 500 \
  --batch-size 32 \
  --output-name residual_mlp
```

**Verify the checkpoint.**

```bash
ls -lh "$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/"
```

**Produces.** `best.pt`, `last.pt`, `training_log.json` under
`$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/`.

**How to read the result.** End-of-training validation `seq_cos` ≥ 0.85
on the held-out G6 split is a sanity floor. The 5k-step variant is a
**stub for pipeline testing**; for a real read on M2 you want ≥50k
steps and probably the capacity sweep
(`--arch linear`, `residual_mlp`, `gated_attn`).

---

## 4 — Diagnostics that need the synthesizer

### 4.1 D2 — score recovery (~2 minutes)

**Why.** Tests **H2**: how much of the mono-vs-PoE residual
`r_oracle = ε_J − ε_PoE` does the synthesizer recover when fed back
through the UNet? If recovery is high on the failure groups, M2 is the
right method. If low, the gap lives in M3 or M1.

**Run.**

```bash
$PY -m prototypes.spatial_interaction_sdxl.diagnostics.d2_score_recovery \
  --output-run-name d2_test \
  --pilot-dir "$PILOT_DIR" \
  --n-snapshots 5 \
  --synthesizer residual_mlp:"$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/best.pt"
```

**Produces.**

- `metrics/d2_recovery_per_step.json` — per-pair-seed-step recovery,
  cosine, projection fraction.
- `metrics/d2_recovery_summary.json` — group means / medians.

**How to read.** Recovery ∈ [−∞, 1]. > 0 means the synthesizer
captures *something* of the joint direction; ≥ 0.3 on a group is
genuinely encouraging. **F2** plots this.

### 4.2 D4 — operational decomposition of `g_{12,t}` (~3 minutes)

**Why.** Splits the omitted interaction field into:

```
g_total = ε_J − ε_PoE
g_M2    = ε_synth − ε_PoE
g_residual = g_total − g_M2
α_M2     = (cos(g_M2, g_total))²
α_spatial = projection of g_residual onto ∇ L_att
α_orth   = 1 − α_M2 − α_spatial
```

**This is the decision-gate input.**

**Run.**

```bash
$PY -m prototypes.spatial_interaction_sdxl.diagnostics.d4_decomposition \
  --output-run-name d4_test \
  --pilot-dir "$PILOT_DIR" \
  --n-snapshots 5 \
  --synthesizer-path "$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/best.pt"
```

**Produces.** `metrics/d4_split.json`, `metrics/d4_split_summary.json`.

**How to read.**

| `α_M2` median (G4/G6) | `α_spatial` median (G4/G6) | What this implies |
|---|---|---|
| ≥ 0.20 | ≥ 0.20 | Run M2 + M3 + M23. |
| ≥ 0.20 | < 0.20 | Run only M2. |
| < 0.20 | ≥ 0.20 | Run only M3. |
| < 0.20 | < 0.20 | Stop. Diagnostic-only paper. |

**F4** plots the stacked decomposition; **d4_scatter** shows per-pair
points for outlier inspection.

---

## 5 — Method runs

Only run the methods consistent with the decision gate above.

### 5.1 M2 replace (~2 minutes)

**Why.** Drops PoE entirely and conditions on `ê_J` instead — the
strongest test of "is the embedding gap the whole story?".

```bash
$PY -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode replace --output-run-name m2_replace \
  --num-inference-steps 25
```

### 5.2 M2 correction (~3 minutes)

**Why.** Keeps PoE and adds `ε_synth − ε_PoE` as a corrective term,
controlled by `--correction-strength`. Useful when the synthesizer is
imperfect and you want to attenuate.

```bash
$PY -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode correction --output-run-name m2_correction \
  --num-inference-steps 25
```

### 5.3 M3 — AD-PoE (~5 minutes)

**Why.** The spatial-allocation surrogate. Tests **H4**: pushing
branch-wise attention apart at layout-forming steps reduces hybrids.

```bash
$PY -m prototypes.spatial_interaction_sdxl.methods.m3_run_adpoe \
  --output-run-name m3 \
  --num-inference-steps 25 \
  --inner-steps 2 --inner-lr 5.0 --overlap-loss iou_soft \
  --active-lo 0.6 --active-hi 0.9 --attn-res 16
```

**How to verify it actually fired.** Per-cell `summary_m3.json` should
have `step_records[*].overlap_before > overlap_after` on the active
window steps, and `mean_overlap_after < mean_overlap_before` in the run
manifest. NaN values mean the inner loop was skipped — investigate
before trusting the F6 figure.

### 5.4 M2+M3 combined (~5 minutes)

**Why.** Stacks the embedding-repair conditioning with the inner-loop
attention disjointness. Should beat each individual method on G6 if
both M2 and M3-spatial are real.

```bash
$PY -m prototypes.spatial_interaction_sdxl.methods.m23_combined \
  --output-run-name m23 \
  --num-inference-steps 25 \
  --inner-steps 2 --inner-lr 5.0
```

---

## 6 — Probe scores

The figures `F3` / `F5` / `F6` / `F7` and the aggregator need
`joint_probe_scores.json`. The canonical evaluator
[`scripts/eval_joint_probes.py`](../../scripts/eval_joint_probes.py) uses
BLIP-VQA which is not cached on this node by default.

### 6.1 Synthetic probe scores (fast, hypothesis-test only)

**Why.** Lets you exercise the figure-rendering and aggregation code
without the BLIP-VQA download (~1.5 GB on first run). Scores are
deterministic random values calibrated to mirror the expected
qualitative ordering — they are **not measurements**, only structure.

```bash
$PY -m prototypes.spatial_interaction_sdxl.scripts.synthetic_joint_probes \
  --data-dir "$PILOT_DIR" --include-baselines --method-label poe

for label in m2_replace m2_correction m3 m23; do
  $PY -m prototypes.spatial_interaction_sdxl.scripts.synthetic_joint_probes \
    --data-dir "$PILOT_DIR" \
    --method-label "$label" \
    --output "$SPATIAL_INTERACTION_OUT/$label/joint_probe_scores.json"
done
```

The JSON sets `"synthetic": true` so anything you build on top is
honestly tagged as wiring-test output.

### 6.2 Real BLIP-VQA evaluator (optional)

```bash
for label in m2_replace m2_correction m3 m23; do
  $PY -m prototypes.spatial_interaction_sdxl.eval.score_pilot_outputs \
    --method-run-dir "$SPATIAL_INTERACTION_OUT/$label" \
    --method-label "$label" \
    --pilot-dir "$PILOT_DIR"
done
```

This downloads BLIP-VQA on first run.

---

## 7 — Aggregation

**Why.** Produces one comparison table across PoE / mono / M2 modes /
M3 / M23 that F5 / F6 / F7 / F8 all consume.

```bash
$PY -m prototypes.spatial_interaction_sdxl.eval.aggregate_results \
  --output-dir "$SPATIAL_INTERACTION_OUT/aggregated" \
  --method poe          "$PILOT_DIR/joint_probe_scores.json" \
  --method monolithic   "$PILOT_DIR/joint_probe_scores.json" \
  --method m2_replace   "$SPATIAL_INTERACTION_OUT/m2_replace/joint_probe_scores.json" \
  --method m2_correction "$SPATIAL_INTERACTION_OUT/m2_correction/joint_probe_scores.json" \
  --method m3           "$SPATIAL_INTERACTION_OUT/m3/joint_probe_scores.json" \
  --method m23          "$SPATIAL_INTERACTION_OUT/m23/joint_probe_scores.json"
```

**Produces.** `aggregated/aggregated_method_scores.json` with one record
per `(pair_slug, seed, method)` plus per-group summaries.

---

## 8 — Paper figures F1–F8

Each `Fk` is the single figure that supports a specific paper claim.
See [`03_diagnostics_rationale.md`](03_diagnostics_rationale.md) for the
hypothesis-to-figure mapping.

```bash
$PY -m prototypes.spatial_interaction_sdxl.figures.f1_orthogonality \
  --rho-json     "$SPATIAL_INTERACTION_OUT/d1_test/metrics/d1_rho.json" \
  --summary-json "$SPATIAL_INTERACTION_OUT/d1_test/metrics/d1_rho_summary.json" \
  --output       "$PAPER_FIGS/f1_orthogonality.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f2_score_recovery \
  --summary-json "$SPATIAL_INTERACTION_OUT/d2_test/metrics/d2_recovery_summary.json" \
  --output       "$PAPER_FIGS/f2_score_recovery.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f3_attention_overlap \
  --overlap-json     "$SPATIAL_INTERACTION_OUT/d3_test/metrics/d3_overlap.json" \
  --joint-probe-json "$PILOT_DIR/joint_probe_scores.json" \
  --output           "$PAPER_FIGS/f3_attention_overlap.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f4_decomposition \
  --summary-json "$SPATIAL_INTERACTION_OUT/d4_test/metrics/d4_split_summary.json" \
  --output       "$PAPER_FIGS/f4_decomposition.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f5_m2_results \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --output          "$PAPER_FIGS/f5_m2_results.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f6_m3_results \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --m3-run-manifest "$SPATIAL_INTERACTION_OUT/m3/run_manifest.json" \
  --output          "$PAPER_FIGS/f6_m3_results.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f7_combined \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --m23-run-dir     "$SPATIAL_INTERACTION_OUT/m23" \
  --joint-probe-json "$SPATIAL_INTERACTION_OUT/m23/joint_probe_scores.json" \
  --output          "$PAPER_FIGS/f7_combined.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.f8_qualitative_grid \
  --pilot-dir   "$PILOT_DIR" \
  --m2-run-dir  "$SPATIAL_INTERACTION_OUT/m2_replace" \
  --m3-run-dir  "$SPATIAL_INTERACTION_OUT/m3" \
  --m23-run-dir "$SPATIAL_INTERACTION_OUT/m23" \
  --seed 42 --group-filter group6_coherent_collision \
  --output      "$PAPER_FIGS/f8_qualitative_grid.png"
```

| Figure | Paper claim it supports |
|---|---|
| F1 | The joint embedding contains an irreducible component vs singletons; magnitude stratifies by group. |
| F2 | A learned synthesizer recovers a measurable fraction of `g_{12,t}`. |
| F3 | Attention overlap is a real predictor of PoE failure on spatial-conflict groups. |
| F4 | g_{12,t} decomposes operationally into M2 + spatial + residual; the residual is the principled M1 limit. |
| F5 | M2-replace and M2-correction shift joint correctness vs PoE/mono baselines, by group. |
| F6 | AD-PoE reduces overlap and (hopefully) improves correctness on G6. |
| F7 | M2+M3 combined > each alone on G6, with a characterized boundary at high `‖x_T‖`. |
| F8 | Qualitative side-by-side: row-of-pair × column-of-method visual comparison. |

---

## 9 — Diagnostic visualizations

Use these **before** trusting the paper figures. They expose the per-pair,
per-step, per-iteration detail F1–F8 aggregate away.

```bash
$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d1_pca \
  --representative-only \
  --output "$SPATIAL_INTERACTION_OUT/diagnostics/d1_pca.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d3_attention_overlay \
  --pair-slug a_cat__x__a_dog --seed 42 --step-index 12 --res 16 \
  --output "$SPATIAL_INTERACTION_OUT/diagnostics/d3_overlay_cat_dog.png" \
  --num-inference-steps 25

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.synth_training_curves \
  --training-log "$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/training_log.json" \
  --output       "$SPATIAL_INTERACTION_OUT/diagnostics/synth_curves.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d2_per_step_curves \
  --per-step-json "$SPATIAL_INTERACTION_OUT/d2_test/metrics/d2_recovery_per_step.json" \
  --output        "$SPATIAL_INTERACTION_OUT/diagnostics/d2_per_step.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d3_per_step_curves \
  --overlap-json "$SPATIAL_INTERACTION_OUT/d3_test/metrics/d3_overlap.json" \
  --output       "$SPATIAL_INTERACTION_OUT/diagnostics/d3_per_step.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.d4_per_pair_scatter \
  --split-json "$SPATIAL_INTERACTION_OUT/d4_test/metrics/d4_split.json" \
  --output     "$SPATIAL_INTERACTION_OUT/diagnostics/d4_scatter.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.m3_step_trace \
  --summary-json "$SPATIAL_INTERACTION_OUT/m3/pairs/a_cat__x__a_dog/seed_42/summary_m3.json" \
  --output       "$SPATIAL_INTERACTION_OUT/diagnostics/m3_trace_cat_dog.png"

$PY -m prototypes.spatial_interaction_sdxl.figures.diagnostics.dashboard \
  --pair-slug a_cat__x__a_dog --seed 42 \
  --pair-dir "$PILOT_DIR/group6_coherent_collision/a_cat__x__a_dog" \
  --d2-per-step "$SPATIAL_INTERACTION_OUT/d2_test/metrics/d2_recovery_per_step.json" \
  --d3-overlap  "$SPATIAL_INTERACTION_OUT/d3_test/metrics/d3_overlap.json" \
  --d4-split    "$SPATIAL_INTERACTION_OUT/d4_test/metrics/d4_split.json" \
  --m2-run-dir  "$SPATIAL_INTERACTION_OUT/m2_replace" \
  --m3-summary  "$SPATIAL_INTERACTION_OUT/m3/pairs/a_cat__x__a_dog/seed_42/summary_m3.json" \
  --output      "$SPATIAL_INTERACTION_OUT/diagnostics/dashboard_cat_dog.png"
```

| Diagnostic figure | What it exposes that the paper figure hides |
|---|---|
| `d1_pca` | The actual 2D geometry of `e_A`, `e_B`, `e_J`, `e_PoE` — qualitative companion to F1's scalar bars. |
| `d3_overlay` | The two attention maps overlaid on the decoded image. *The* sanity check before trusting D3 numbers. |
| `synth_curves` | Whether the synthesizer actually trained (loss decreased, val cosine rose). |
| `d2_per_step` / `d3_per_step` | Recovery / overlap as functions of `t`. Reveals whether the signal is early-step or late-step. |
| `d4_scatter` | Per-pair `α_M2` vs `α_spatial`. Shows outliers F4 averages away. |
| `m3_step_trace` | Step-by-step overlap before/after under AD-PoE. The single most direct evidence the inner loop is doing work. |
| `dashboard` | One-pair end-to-end panel combining all of the above for one cell. |

---

## What this exercises (every hypothesis the design tests)

| Hypothesis | Tested by |
|---|---|
| H1 — embedding gap exists, stratifies across groups | D1 + F1 + d1_pca |
| H2 — synthesizer recovers a measurable fraction of `g_{12,t}` | D2 + F2 + d2_per_step |
| H3 — branch-wise attention overlap predicts PoE failure | D3 + F3 + d3_per_step + d3_overlay |
| H4 — AD-PoE reduces overlap and improves correctness on G6 | M3 + F6 + m3_step_trace |
| H5 — G6 boundary: residual failures correlate with prior insufficiency | F7 |
| `g_{12,t}` decomposition operational definition | D4 + F4 + d4_scatter |
| Combined M2+M3 vs each alone | M23 + F5 + F8 |

---

## Total compute on this node

Approximately **30–40 minutes** end-to-end if all steps are run sequentially:

| Stage | Time |
|---|---|
| Pilot generation (3 cells, 25 steps) | ~1 min |
| D1 + D3 + D2 + D4 | ~10 min |
| Synthesizer training (5k steps) | ~7–10 min |
| M2 + M3 + M23 inference | ~10–15 min |
| Probes + aggregation + figures | ~1 min |

---

## Caveats for this scale

- **3 cells, 1 seed, G6 only.** Per-group bars in F2 / F4 / F5 / F6
  will only have data for G6. F1 still looks fine because D1 ignores
  pilot seeds and runs the full 60-pair canonical taxonomy via its
  text encoders.
- **Synthetic probe scores** mean F3 / F5 / F6 / F7 show
  plausible-looking structure that is **manufactured**. Real BLIP-VQA
  scoring replaces this when the weights are cached locally.
- **Synthesizer trained 5k steps** is a stub — for a real read on M2
  you want ≥ 50k steps and probably the full capacity sweep
  (`linear`, `residual_mlp`, `gated_attn`).
- **Inner-loop AD-PoE on RTX 5090 32 GB at 1024 × 1024** with
  `inner_steps=2`, autograd retained through cross-attention only,
  fits in memory comfortably. If OOM on lower-VRAM cards, reduce
  `--attn-res` or `--inner-steps` to 1.

---

## What to do if something looks broken

| Symptom | Most-likely cause |
|---|---|
| D3 overlap values are all 1.0 or 0.0 | token-group selection is broken — open `d3_overlay` |
| D2 recovery is negative everywhere | synthesizer underfit — check `synth_curves` |
| AD-PoE reports `overlap_before / overlap_after = nan / nan` | inner loop never fired — see `m3_step_trace`; if the active window is empty, lower `--active-lo` |
| F3 plot is empty | `joint_probe_scores.json` missing or `condition` not `"poe"` |
| F4 stacked bars don't sum to 1 | known: `α_orthogonal` clamps the residual to ≥ 0 — read raw `d4_split.json` to check |

When in doubt, regenerate `dashboard.py` for `a_cat__x__a_dog seed=42`
first — it combines D2/D3/D4/M2/M3 outputs into a single figure that
makes pipeline breakage obvious.
