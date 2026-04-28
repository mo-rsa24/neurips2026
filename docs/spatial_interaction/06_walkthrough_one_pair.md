# Walkthrough — cat × dog at seed 42, end-to-end

This file walks one canonical G6 (Coherent Collision) pair through every
diagnostic and method run. The point is to give a first-time user something
they can reproduce verbatim and compare against expected values, so they can
distinguish "my environment is broken" from "the science is broken".

The pair: `("a cat", "a dog")` from group **G6**, slug `a_cat_a_dog` (per
[scripts/taxonomy_manifest.py](../../scripts/taxonomy_manifest.py)). Seed
`42`.

This file does *not* re-document CLI flags exhaustively. For that, see
[prototypes/spatial_interaction_sdxl/README.md](../../prototypes/spatial_interaction_sdxl/README.md)
and the subdirectory READMEs.

## 0. Setup assumptions

You have followed the operational README and the environment is working —
SDXL loads, the pilot directory is at `$PILOT_DIR` (per
[prototypes/spatial_interaction_sdxl/README.md](../../prototypes/spatial_interaction_sdxl/README.md)
§Outputs), and the canonical taxonomy bundle has a directory for `a_cat_a_dog`
under it. Outputs land at
`$SPATIAL_INTERACTION_OUT/<run_name>/{metrics,figures,pairs,...}`.

Throughout this walkthrough we filter to one pair and one seed, which keeps
each step under a few minutes on an A100-class GPU.

```bash
PAIR=a_cat_a_dog
SEED=42
GROUP=G6_coherent_collision
```

If any step hangs at model load or fails on the very first batch, the issue
is environmental — return to
[prototypes/spatial_interaction_sdxl/README.md](../../prototypes/spatial_interaction_sdxl/README.md)
before continuing.

## 1. D1 — embedding orthogonality

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality \
  --output-run-name d1_walkthrough
```

D1 does not take a pair filter — it processes all 60 canonical pairs in one
pass (it is fast: ~30 minutes on a single GPU for the full set, much less if
you constrain the model load). After it finishes, look up the cat × dog row
in `metrics/d1_rho.json` under
`$SPATIAL_INTERACTION_OUT/d1_walkthrough/metrics/`.

**Expected $\rho$ (ranges, not point values):**

| Mode | Expected $\rho$ on `a_cat_a_dog` | Reading |
|---|---|---|
| `pooled` | $\sim 0.10$–$0.25$ | Non-trivial; same-supercategory subjects share much pooled direction. |
| `seq_mean` | $\sim 0.15$–$0.35$ | Larger; the sequence path captures token-level joint information. |
| `seq_frob` | $\sim 0.20$–$0.45$ | Largest; the full 77×2048 matrix carries the most joint structure. |

**What this means.** The joint embedding $E(\text{"a cat and a dog"})$ is *not*
in the affine span of the singletons. M2 has signal to recover.

**If you see something different.** $\rho \approx 0$ in all modes is
diagnostic of a bug in the projection — check that the orthogonality is
computed *after* subtracting $e_\emptyset$ (the affine anchor matters). If
$\rho$ is much larger than $0.5$ in any mode, double-check that you are
using the SDXL text encoders (the pooled vector should be 1280-dim from
OpenCLIP-G).

**Producer code:** [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py).

## 2. Train the synthesizer (Phase 2 prerequisite)

D2 and D4 need a trained synthesizer. Smoke train first:

```bash
python -m prototypes.spatial_interaction_sdxl.embeddings.train --smoke
```

This exercises every pathway in ~1 minute and produces a checkpoint at
`$SPATIAL_INTERACTION_OUT/synthesizer/<smoke_name>/best.pt`. For real D2/D4
runs, train at full schedule:

```bash
python -m prototypes.spatial_interaction_sdxl.embeddings.train \
  --arch residual_mlp --num-steps 100000 --batch-size 64 \
  --output-name residual_mlp
```

**Expected training behavior.** Validation cosine on the held-out G6 split
should rise above ~0.85 within the first ~20k steps; full schedule
plateaus above 0.90 (see
[embeddings/README.md](../../prototypes/spatial_interaction_sdxl/embeddings/README.md)
§"Held-out validation"). If the held-out cosine plateaus below 0.80, M2 has
limited recovery ceiling and you should still proceed — D2 will tell you
whether that ceiling translates to score-space recovery, which is the actual
mechanism question.

**If you see something different.** Validation loss flatlining above the
training loss is overfitting (rare at this dataset size); flatlining at the
same level is undertraining or capacity ceiling — switch architecture to
`gated_attn` as the ablation. A noisy training curve with frequent jumps
suggests batch-size issues — drop batch to 32.

For the rest of this walkthrough, set:

```bash
SYN_PATH=$SPATIAL_INTERACTION_OUT/synthesizer/residual_mlp/best.pt
```

## 3. D2 — score recovery

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d2_score_recovery \
  --output-run-name d2_walkthrough \
  --synthesizer residual_mlp:$SYN_PATH \
  --pair-filter $PAIR --seed-filter $SEED
```

D2 reads the saved PoE trajectory at $x_t$ snapshots from `$PILOT_DIR` for
the specified pair-seed and runs four UNet forwards per snapshot
(conditioning $\in \{e_A, e_B, e_J, \hat{e}_J\}$). Output is
`metrics/d2_recovery_per_step.json` with the per-snapshot recovery values.

**Expected recovery for cat × dog seed 42:**

| Snapshot timestep band | Expected recovery |
|---|---|
| Early ($t \approx 0.85T$) | $\sim 0.10$–$0.30$ — small, mostly noise. |
| Mid ($t \approx 0.55T$) | $\sim 0.25$–$0.55$ — peak: layout has formed but not locked. |
| Late ($t \approx 0.20T$) | $\sim 0.10$–$0.30$ — texture-time, M2 less relevant. |

The mid-trajectory peak is the M2-active band. Median across snapshots
should be ≥ 0.20 for G6 (this is the decision-gate threshold).

**If you see something different.** Recovery near zero across all snapshots
means the synthesizer is not contributing useful direction at sampling time.
Check that the synthesizer checkpoint loaded successfully (size of
`best.pt`, log lines from `load_synthesizer`) and that the joint template
matches the production default `"{a} and {b}"` (D2 has `--joint-template`;
mismatched templates produce mismatched supervision). Negative recovery
means the synthesizer is *hurting*; that is a bug, not a result — investigate
before proceeding.

**Producer code:** [diagnostics/d2_score_recovery.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d2_score_recovery.py).

## 4. D3 — attention overlap

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d3_attention_overlap \
  --output-run-name d3_walkthrough \
  --pair-filter $PAIR --seed-filter $SEED \
  --resolutions 16
```

D3 captures branch-wise cross-attention at the same saved $x_t$ snapshots,
aggregates to res=16, and computes three overlap metrics. Output is
`metrics/d3_overlap.json`.

**Expected overlap for cat × dog seed 42:**

| Metric | Expected | Reading |
|---|---|---|
| `iou_soft` | $\sim 0.30$–$0.55$ | High overlap: cat- and dog-attention masses concentrate on the same canvas region. |
| `js` (closer to 0 = more overlap) | $\sim 0.20$–$0.45$ | Moderate distributional disagreement, not full separation. |
| `mass` | $\sim 0.40$–$0.65$ | Substantial mass co-occupation. |

For a successful PoE generation (G1 pair), expect IoU-soft well below 0.20.
G6 sitting at 0.30+ is exactly the spatial-allocation pathology M3 is
designed to address.

**If you see something different.** Very low overlap (IoU-soft < 0.10) and a
*successful* decoded PoE image for cat × dog at seed 42 is the unlikely-but-not-impossible
case where the prior happened to place the two subjects on different regions
without intervention; per-seed variance is real. If overlap is low *and* the
output is broken, the failure is not spatial — D4 should then show low
$\alpha_{\text{spatial}}$ and the AD-PoE intervention will not help this
seed. That is consistent with the regime split, not a contradiction.

**Producer code:** [diagnostics/d3_attention_overlap.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d3_attention_overlap.py).

## 5. D4 — operational decomposition

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d4_decomposition \
  --output-run-name d4_walkthrough \
  --synthesizer-path $SYN_PATH \
  --pair-filter $PAIR --seed-filter $SEED \
  --attn-res 16
```

D4 combines D2 and D3 outputs to produce per-snapshot $\alpha_{M2}$,
$\alpha_{\text{spatial}}$, $\alpha_{\text{orthogonal}}$. Output is
`metrics/d4_split.json`.

**Expected stacked-bar reading for cat × dog seed 42:**

| Coefficient | Expected | Reading |
|---|---|---|
| $\alpha_{M2}$ | $\sim 0.20$–$0.40$ | M2 captures a substantial fraction. |
| $\alpha_{\text{spatial}}$ | $\sim 0.20$–$0.40$ | Branch-wise overlap gradient explains a substantial chunk of the residual. |
| $\alpha_{\text{orthogonal}}$ | $\sim 0.20$–$0.50$ | What is left — M1 + non-spatial M3. |

The decision-gate reading: both $\alpha_{M2}$ and $\alpha_{\text{spatial}}$
above the 0.20 threshold means **combined M2+M3** is the right method to
run for G6. (Decision-gate logic per
[plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md)
Phase 3.5.)

**If you see something different.** $\alpha_{M2}$ near zero for G6 should
not happen if D2 showed peak recovery ≥ 0.25 — disagreement between D2 and
D4's $\alpha_{M2}$ suggests the synthesizer used in the two passes was
different (re-check `--synthesizer-path`). $\alpha_{\text{orthogonal}}$
above 0.7 means most of $g_{12,t}$ is in the M1 / non-spatial-M3 channel —
methods are unlikely to help; this would falsify our prediction for G6.

**Producer code:** [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py).

## 6. M2 inference (`replace` mode)

```bash
python -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode replace \
  --output-run-name m2_replace_walkthrough \
  --synthesizer-path $SYN_PATH \
  --pair-filter $PAIR --seed-filter $SEED
```

Output PNG lands at
`$SPATIAL_INTERACTION_OUT/m2_replace_walkthrough/pairs/$PAIR/seed_$SEED/m2.png`.

**What to look for in the image.** Compared to the PoE baseline at the
same seed (which lives in `$PILOT_DIR/.../poe.png` or under the
`poe` decoded outputs of the canonical taxonomy bundle), expect:

- both subjects (cat *and* dog) visibly present, not omission/dominance;
- spatial layout is similar but cleaner (M2 does not change layout, it
  changes the conditioning signal that drives composition).
- if the PoE baseline was hybridized (cat-dog chimera), the M2 image should
  show two distinct subjects.

**If you see something different.** A washed-out image with both subjects
visible but indistinct is the regression-to-the-mean failure mode flagged
in [`05_caveats_and_limits.md`](05_caveats_and_limits.md) §7 — note it as a
data point and continue. Identical to PoE baseline (no visible change)
means the synthesizer is producing $\hat{e}_J \approx \frac{1}{2}(e_A + e_B)$
which collapses to a near-PoE forward — switch architecture or retrain.

Now run `correction` mode for the ablation:

```bash
python -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode correction --correction-strength 1.0 \
  --output-run-name m2_correction_walkthrough \
  --synthesizer-path $SYN_PATH \
  --pair-filter $PAIR --seed-filter $SEED
```

Expected: similar but milder effect than `replace` — partial compositional
improvement. If `correction` is identical to PoE baseline, lower the
`--correction-strength` justification (zero-strength check first); if it
differs from `replace` by more than the seed-noise gap, that is the
informative-ablation finding.

**Producer code:** [methods/m2_run_repair.py](../../prototypes/spatial_interaction_sdxl/methods/m2_run_repair.py).

## 7. M3 inference (AD-PoE)

```bash
python -m prototypes.spatial_interaction_sdxl.methods.m3_run_adpoe \
  --output-run-name m3_walkthrough \
  --pair-filter $PAIR --seed-filter $SEED \
  --inner-steps 2 --attn-res 16
```

Output PNG at
`$SPATIAL_INTERACTION_OUT/m3_walkthrough/pairs/$PAIR/seed_$SEED/m3.png`.
The defaults for active range, inner steps, overlap loss, and skip threshold
match the project plan (`active_lo=0.6`, `active_hi=0.9`, `inner_steps=2`,
`overlap_loss=iou_soft`).

**What to look for in the image.** The two subjects should occupy *different
canvas regions* — cat on one side, dog on the other — rather than fighting
over the center. Expect:

- spatial separation visibly cleaner than PoE baseline;
- subject identity preserved (no attempt to hybridize — AD-PoE only changes
  *placement*, not *content*).

**If you see something different.** No spatial change vs PoE baseline likely
means the skip-if-overlap-small gate fired on every step — check the run
log for skip-rate; lower `--skip-threshold` if so. A spatially separated
image where one subject is malformed (e.g. half a cat on the left, full dog
on the right) is the inner-loop overshooting — drop `--inner-lr` or set
`--inner-steps 1`. Wall-clock should be ~2–3× the PoE baseline; if it is
higher, the active range is wider than `[0.6, 0.9]` (re-check flags).

**Producer code:** [methods/m3_run_adpoe.py](../../prototypes/spatial_interaction_sdxl/methods/m3_run_adpoe.py).

## 8. M2+M3 combined

```bash
python -m prototypes.spatial_interaction_sdxl.methods.m23_combined \
  --output-run-name m23_walkthrough \
  --synthesizer-path $SYN_PATH \
  --pair-filter $PAIR --seed-filter $SEED
```

Output PNG at
`$SPATIAL_INTERACTION_OUT/m23_walkthrough/pairs/$PAIR/seed_$SEED/m23.png`.

**What to look for.** Best of both: two distinct subjects (M2 contribution)
in clearly separate regions (M3 contribution). On a G6 pair where each
method alone produced a partial fix, the combined method should be visibly
better — *if* the underlying mechanisms compose constructively (the
prediction; see [`04_methods_design.md`](04_methods_design.md) §7).

**If you see something different.** If combined is *worse* than either
method alone, that is the destructive-interaction failure mode — note it,
it is a publishable finding either way. If combined is identical to M2
alone, the AD-PoE gate is firing on every step under the M2 conditioning
(M2 may have already reduced overlap below threshold) — that is itself
a useful observation about how the methods interact.

**Producer code:** [methods/m23_combined.py](../../prototypes/spatial_interaction_sdxl/methods/m23_combined.py).

## 9. Reading F8 — where this pair lives in the qualitative grid

After running all four methods (M2-replace, M2-correction, M3, M23) on
`a_cat_a_dog` seed 42, [figures/f8_qualitative_grid.py](../../prototypes/spatial_interaction_sdxl/figures/f8_qualitative_grid.py)
will place this pair-seed as one row of the G6 qualitative grid:

| Column | Source | What it shows |
|---|---|---|
| `prompt_a` decoded | $\$$ PILOT_DIR | "a cat" alone — the cat-only baseline. |
| `prompt_b` decoded | $\$$ PILOT_DIR | "a dog" alone — the dog-only baseline. |
| `monolithic` decoded | $\$$ PILOT_DIR | Single-prompt $E(\text{"a cat and a dog"})$ — the joint-prompt baseline. |
| `poe` decoded | $\$$ PILOT_DIR | The PoE baseline — what we are correcting. |
| `m2_replace` | this walkthrough | M2 replace mode. |
| `m3` | this walkthrough | AD-PoE. |
| `m23` | this walkthrough | Combined. |

The "F8 reading" of this row, in expectation:

- Columns 1–2 (mono prompts) succeed on their own subject.
- Column 3 (monolithic joint) is variable on G6 — sometimes succeeds,
  sometimes fails in the same way PoE does.
- Column 4 (PoE) shows the failure mode (omission / dominance / hybridization).
- Columns 5–7 (our methods) progressively improve, with column 7 (M23) the
  best.

If your row does not match this pattern, that is a finding for the
*per-pair* picture, not necessarily for the *aggregate* — F8 is a grid of
representative pairs, not a quantitative claim. Aggregate claims live in
F5–F7; refer back to those after running the full pilot.

## 10. End-to-end sanity check

If steps 1–9 above all produced expected-shape outputs, your environment is
correct and the pipeline is working. The numerical values you observed for
this one pair-seed are informative anecdotally but not statistically — the
paper claims live at the aggregate level (per-group medians with bootstrap
CIs over the full pilot, see
[`05_caveats_and_limits.md`](05_caveats_and_limits.md) §4).

The next step is the full pilot: drop the `--pair-filter` and `--seed-filter`
flags from steps 3–8 and run on all 60 pairs × 5 seeds × 6 groups. Expect
each method run to take ~5 hours on an A100; full diagnostics + methods +
evaluation is an end-to-end day.
