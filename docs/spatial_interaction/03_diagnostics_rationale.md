# Diagnostics D1–D4 — Rationale and How to Read the Figures

This file is for a reader running the diagnostics for the first time, or
opening one of the F1–F4 figures cold. It tells you, per diagnostic, what
hypothesis is being tested, why the metric formula is the one we picked (and
not a near-cousin), what each group should look like if we are right, and what
shape "the hypothesis is wrong" takes.

The *protocols* (commands, JSON schemas, output paths) are in
[diagnostics/README.md](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md).
This file does not repeat them.

The mapping between diagnostics, hypotheses, figures, and producer scripts is
in [plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md).

---

## D1 — Embedding orthogonality

### Hypothesis tested (H1)

The joint embedding $e_J = E(\text{"A and B"})$ does not lie in the affine span
of the singletons $\{e_A, e_B, e_\emptyset\}$. The orthogonal residual is
non-trivial and stratifies by taxonomy group: small for distinct-supercategory
pairs, larger for same-supercategory and coherent-collision pairs.

### Operationalization — why this metric

Define $d_J = e_J - e_\emptyset$ and project onto $\text{span}\{e_A - e_\emptyset, e_B - e_\emptyset\}$
via least squares; let $d_J^\perp$ be the residual. Report

$$
\rho \;=\; \frac{\|d_J^\perp\|}{\|d_J\|} \;\in\; [0, 1].
$$

Why $\rho$ rather than alternatives:

- **Why anchor at $e_\emptyset$ rather than at the origin.** SDXL embeddings
  have a non-trivial mean (the empty / unconditional embedding is far from
  the zero vector). Asking whether $e_J$ is in the *linear* span of $e_A, e_B$
  conflates the joint-information question with the "is anything in the
  unconditional direction?" question. Anchoring at $e_\emptyset$ removes the
  shared bias and asks the right question: does the joint *direction* live in
  the singleton *directions*' span.
- **Why a fraction rather than a raw norm.** $\|d_J^\perp\|$ depends on
  embedding scale, which differs between encoders and modes. Dividing by
  $\|d_J\|$ gives a unit-free "what fraction of the joint direction is outside
  reach of PoE", directly comparable across pairs and groups.
- **Why three modes (`pooled`, `seq_mean`, `seq_frob`).** SDXL feeds the UNet
  *both* a 77×2048 sequence (concatenated from the two text encoders) and a
  1280-dim pooled vector from OpenCLIP-G; the conditioning pathway uses both.
  A pair could have $\rho \approx 0$ in one mode and large $\rho$ in another.
  All three are reported (see [diagnostics/README.md](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md)
  for the table). The `pooled` mode is cheapest and tracks the global
  conditioning; the `seq_*` modes capture the spatial-token pathway. We treat
  any pair with non-trivial $\rho$ in any mode as evidence for H1.

The implementation lives in [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py).

### Predicted outcome by group

| Group | Predicted $\rho$ (any mode) | Why |
|---|---|---|
| G1 (distinct supercategory, distinct region) | low | Singletons span the joint well — different "axes". |
| G2 (distinct supercategory, shared region) | low–moderate | Same as G1 plus mild positional fusion. |
| G3 (boundary) | variable | Mixed by construction. |
| G4 (distinct supercategory, hard spatial) | moderate | Singletons cover the concepts, but the joint adds spatial-relation tokens ("and", "next to"). |
| G5 (prior entanglement) | moderate–large | Joint caption inherits prior conditional structure absent in singletons. |
| G6 (coherent collision) | **largest** | Same-supercategory subjects share much of their direction; the joint adds disambiguating direction outside that span. |

### How to read F1

F1 is a ρ-by-group plot with one panel per encoder mode. Success shape: a
clear left-to-right ordering of group medians, with G1/G2 lowest and G6
highest. If groups overlap arbitrarily, H1 is wrong and M2 is unlikely to
be a real mechanism — D2 will then probably show no recovery and the M2 arm
should be dropped from the project (see decision gate in
[plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md)).

### Code pointers

- Producer: [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py)
- Figure: [figures/f1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/figures/f1_orthogonality.py)

---

## D2 — Score recovery from synthesizer

### Hypothesis tested (H2)

A learned synthesizer $f_\phi(e_A, e_B, e_\emptyset) \to \hat{e}_J$ recovers a
measurable fraction of the omitted interaction $g_{12,t}$ when fed back through
the UNet — and that fraction *saturates above zero* as the synthesizer's
capacity grows, indicating a real but bounded recoverable component.

### Operationalization — why this metric

For each saved $x_t$ in the pilot trajectory, compute four UNet forwards on
$\{e_A, e_B, e_J, \hat{e}_J\}$ and form the oracle and synthesized residuals
$r_{\text{oracle}} = g_{12,t} = \varepsilon_J - \varepsilon_{\text{PoE}}$ and
$r_{\text{synth}} = g_{M2} = \varepsilon_{\hat{J}} - \varepsilon_{\text{PoE}}$.
The headline metric is

$$
\text{recovery}_t \;=\; 1 \;-\; \frac{\|r_{\text{oracle}} - r_{\text{synth}}\|^2}{\|r_{\text{oracle}}\|^2}.
$$

This is an **explained-variance fraction**: $\text{recovery}_t = 1$ iff the
synthesizer reproduces the omitted field exactly; $\text{recovery}_t = 0$ iff
it adds nothing useful (residual error equals the field itself); negative
values mean it actively hurts. We additionally report cosine similarity and
projection fraction for diagnostic completeness (see
[diagnostics/README.md](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md)
for the exact formulas in `d2_score_recovery.py`).

Why this and not raw $L^2$:

- **Raw $\|r_{\text{oracle}} - r_{\text{synth}}\|^2$** is what we are
  *minimizing*, but it is not interpretable across pairs because pairs with
  larger $\|r_{\text{oracle}}\|$ trivially have larger absolute error. The
  recovery fraction normalizes by the scale of the field on this pair, making
  numbers comparable.
- **Why not just cosine.** Cosine ignores magnitude, but the UNet's response to
  embeddings *is* magnitude-sensitive. A synthesizer that gets the direction
  right but the scale wrong will pass a cosine test and fail an actual
  generation; the explained-variance fraction penalizes both.

Why we sweep capacity (linear → MLP → small transformer / `gated_attn`): the
reading of D2 depends on whether recovery saturates or grows. **Saturation
above zero** is the H2 prediction — there is an M2 ceiling that more
parameters cannot cross, and that ceiling is the size of the M2 component.
**Linear growth with capacity** would suggest we are still under-capacity;
**recovery-near-zero at all capacities** would suggest M2 is not a real
mechanism (the joint-embedding information is not learnable from text alone).

### Predicted outcome by group

| Group | Predicted recovery saturation | Why |
|---|---|---|
| G1, G2 | low (because the field itself is small) | Not much to recover. |
| G4 | moderate | Some M2, but M3-spatial is the dominant remainder. |
| G5 | low | The remainder is M1-dominated; M2 cannot reach it. |
| G6 | **highest among failure groups** | M2 is the largest recoverable channel here. |

The reading of "saturates above zero" is per group: in G6 we expect plateau
≥ 0.20–0.40; in G5 we expect plateau near 0.

### How to read F2

F2 plots recovery (y) against synthesizer capacity (x), one line per group.
Success shape: monotonically increasing curves that flatten — different
plateau heights per group, with G6 highest among failure groups, G5 near zero.
If all curves are flat at zero, M2 is empty and the arm should be dropped.

### Code pointers

- Producer: [diagnostics/d2_score_recovery.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d2_score_recovery.py)
- Figure: [figures/f2_score_recovery.py](../../prototypes/spatial_interaction_sdxl/figures/f2_score_recovery.py)

---

## D3 — Attention overlap predicts failure

### Hypothesis tested (H3)

Branch-wise cross-attention overlap on a small set of saved timesteps predicts
the eventual joint-correctness failure of PoE generation. Strong on G4 and G6;
weak on G5 (whose failures are not driven by spatial competition).

### Operationalization — why this metric

For each (pair, seed) at saved timesteps, take two PoE forward passes:

- **Branch A:** condition on $e_A$, capture cross-attention for the prompt-A
  subject token group.
- **Branch B:** condition on $e_B$, capture cross-attention for the prompt-B
  subject token group.

Aggregate the per-layer cross-attention maps to a single 2D map per branch at
resolution 16×16 (see [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py)
for `aggregate_branch_attention`). Compute three overlap variants
($\text{iou\_soft}, \text{js}, \text{mass}$), then Spearman-correlate against
$1 - \text{joint\_correctness\_score}$ from [scripts/eval_joint_probes.py](../../scripts/eval_joint_probes.py),
stratified by group.

Why the design choices:

- **Why branch-wise, not joint-prompt.** M3 is a hypothesis about the *PoE
  forward*, which never runs the joint prompt. If we measured overlap inside
  a joint-prompt forward, we would be measuring a different model
  (single-prompt SDXL), not the thing PoE is doing wrong. The two PoE branches
  are exactly the forwards we want to fix.
- **Why three overlap variants.** $\text{iou\_soft}$ is the tightest, mass-aware
  measure (favored as the AD-PoE loss). $\text{js}$ is distribution-shape
  sensitive — it catches cases where masses match in mass but not in spatial
  shape. $\text{mass}$ is a permissive low-floor metric that flags any
  significant co-occupation. Reporting all three lets a reader see whether the
  predictive power survives metric choice; if only one of the three correlates
  with failure, the result is fragile.
- **Why resolution 16.** SDXL's UNet has cross-attention at multiple
  resolutions (8, 16, 32, 64). Resolution 8 is too coarse to distinguish "two
  subjects competing for the center" from "two subjects on the same blob".
  Resolution 16 is the smallest spatially-meaningful resolution and the
  literature default for attention-based methods (Attend-and-Excite et al.).
  Resolution 32 is reported as an ablation in
  [diagnostics/README.md](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md).

### Predicted outcome by group

| Group | Predicted Spearman(overlap, 1 − joint correctness) | Why |
|---|---|---|
| G1, G2 | weak / noise | Failures here are rare; nothing for overlap to predict. |
| G4 | **strong positive** | Spatial competition is the dominant failure mechanism. |
| G5 | weak | Failures are M1-driven; overlap can be low and the pair still fails. |
| G6 | **strong positive** | Spatial competition is one of two dominant mechanisms (alongside M2). |

### How to read F3

F3 is an attention-overlap-vs-joint-correctness scatter, one point per
(pair, seed), G6 highlighted. Success shape: clear negative trend on G4 and G6
(high overlap → low correctness), no trend or weak trend on G5. If G5 shows
the same correlation as G4/G6, that is *evidence against* the spatial-allocation
hypothesis being specific to G4/G6 — and would call into question the regime
split in [`00_overview.md`](00_overview.md) §2.

### Code pointers

- Producer: [diagnostics/d3_attention_overlap.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d3_attention_overlap.py)
- Loss formulas / aggregation: [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py)
- Figure: [figures/f3_attention_overlap.py](../../prototypes/spatial_interaction_sdxl/figures/f3_attention_overlap.py)

---

## D4 — Operational decomposition of $g_{12,t}$

### Hypothesis tested (H0, the master hypothesis)

The omitted interaction field $g_{12,t}$ admits a meaningful split into an
M2 component (variance fraction $\alpha_{M2}$) and a spatial-direction
component (variance fraction $\alpha_{\text{spatial}}$), with the residual
$\alpha_{\text{orthogonal}} = 1 - \alpha_{M2} - \alpha_{\text{spatial}}$
attributed to M1 + non-spatial M3. This is the diagnostic that drives the
**Phase 3.5 decision gate**.

### Operationalization — why this formula

For each saved $x_t$:

```
g_total      = eps_J - eps_PoE
g_M2         = eps_synth - eps_PoE
g_residual   = g_total - g_M2
alpha_M2     = (cos(g_M2, g_total))^2
alpha_spatial = projection_fraction(grad L_att, g_residual) * (||g_residual||^2 / ||g_total||^2)
alpha_orthogonal = 1 - alpha_M2 - alpha_spatial
```

(The exact code is [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py),
which uses the gradient-attention utility from
[attention/gradient_attention.py](../../prototypes/spatial_interaction_sdxl/attention/gradient_attention.py)
to evaluate $\nabla_{x_t} \mathcal{L}_{\text{att}}$ with the graph intact.)

Why the formula:

- **$\alpha_{M2} = \cos^2(g_{M2}, g_{\text{total}})$** is the squared cosine of
  the angle between the M2 surrogate and the true field. It equals the
  fraction of $\|g_{\text{total}}\|^2$ that lies along $g_{M2}$ — a clean
  variance-fraction interpretation. It does *not* require $g_{M2}$ to have
  the right magnitude; it only requires the direction to be informative.
  This matches what a sampler can use: at sampling time we will rescale, so
  the directional fraction is what matters.
- **$\alpha_{\text{spatial}}$** measures *how much of the post-M2 residual
  aligns with the attention-overlap gradient direction*. The product form
  combines (a) the projection fraction of the residual onto the gradient
  direction with (b) the size of the residual relative to the total field —
  the "still-unexplained-and-also-spatial" share of $g_{12,t}$.
- **Why these are not orthogonal in general.** $g_{M2}$ acts at the embedding
  level, but its gradient consequences in $x_t$-space can partially align with
  the attention-overlap gradient. The decomposition is a useful budget, not a
  formal orthogonal projection. We report all three coefficients ($\alpha_{M2}$,
  $\alpha_{\text{spatial}}$, $\alpha_{\text{orthogonal}}$) and check that they
  sum to within a few percent of 1 in practice.

### Predicted outcome by group

| Group | $\alpha_{M2}$ | $\alpha_{\text{spatial}}$ | $\alpha_{\text{orthogonal}}$ |
|---|---|---|---|
| G1, G2 | small (because the field is small) | small | small |
| G4 | moderate | **large** | small |
| G5 | small | small | **large** (M1-dominated) |
| G6 | **large** | **large** | moderate |

### How to read F4 and the decision gate

F4 is a stacked bar per group, one bar per pair-seed-step or per group
aggregate, three colors for the three coefficients. The decision gate
([plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md)
Phase 3.5):

| $\alpha_{M2}$ high on failure groups | $\alpha_{\text{spatial}}$ high on failure groups | Action |
|---|---|---|
| Yes | Yes | Run combined M2+M3 (Phases 4–6). |
| Yes | No | Run M2-only (Phase 4). |
| No | Yes | Run M3-only (Phase 5). |
| No | No | Stop. Diagnostic-only paper, no method runs. |

"High" is operationalized as median ≥ 0.20 on G4 and G6 — below that the
method is unlikely to clear the joint-correctness noise floor (see
[diagnostics/README.md](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md)).

This is the single most important figure in the project. It commits the team
to one of four paths *before* method-implementation effort, which is the
cheapest place to discover that the diagnostic story does not support a
correction paper. If F4 says "no, no", we write the diagnostic suite up as a
mechanistic-characterization paper and stop.

### Code pointers

- Producer: [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py)
- Gradient utility: [attention/gradient_attention.py](../../prototypes/spatial_interaction_sdxl/attention/gradient_attention.py)
- Figure: [figures/f4_decomposition.py](../../prototypes/spatial_interaction_sdxl/figures/f4_decomposition.py)
