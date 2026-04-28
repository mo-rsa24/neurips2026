# Caveats and Limits — What This Work Will Not Claim

This file is the place where we say up front what this work *cannot* do, what
it *predicts will not work*, and what we will not let ourselves get talked
into claiming. It is the first place a reviewer hunting for overclaims should
look — and the first place we should look when writing the paper, to keep
ourselves honest.

## 1. The M1 identifiability bound

**Statement.** Given only the singleton image-conditional distributions
$p(x \mid c_1)$ and $p(x \mid c_2)$, the joint conditional $p(x \mid c_1, c_2)$
is not in general recoverable. Two different joint distributions
$p_1(x, c_1, c_2)$ and $p_2(x, c_1, c_2)$ can share identical singleton
conditionals while disagreeing on the joint. Therefore $g_{M1}$ — the part of
$g_{12,t}$ that reflects this joint-distribution information — is forbidden
to any marginal-only intervention.

This bound is the reason a "fix everything" claim is impossible under our
constraints. We do not violate it; we work around it via channels (text
encoder, UNet internals) that are not formalized as "marginals" in the bound's
statement.

**Why M2 and M3 are not violations.** The bound speaks about *image-conditional
distributions*. M2 acts on text-encoder outputs — which are trained on
natural-language joint captions, so they carry joint-distribution information
that is invisible to the image-marginal-only formalization. M3 acts inside
the UNet's attention layers — a property of the model, not of the image
distribution. Both are *gaps in the bound's framing*, not violations of the
bound. A version of the M1 bound that closed those channels would close them
by *forbidding* the use of pretrained text encoders or pretrained UNet
internals — which is not the standard PoE-diffusion setup.

We will state the bound in the paper exactly this way, with an explicit
acknowledgement of the channel-asymmetry. Anyone who reads a stronger claim
into "we recover the joint" should be redirected to this section.

## 2. The G5 negative result is a prediction, not an excuse

We predict that G5 (prior entanglement) will *not* improve under M2, M3, or
M2+M3. This is committed in advance:

- D3 should show weak attention-overlap-vs-failure correlation on G5 (because
  G5 failures are not driven by spatial competition in the first place).
- D4 should show small $\alpha_{M2}$ and small $\alpha_{\text{spatial}}$ on
  G5, with most of $g_{12,t}$ in the orthogonal residual.
- F5–F7 should show G5 method gains within seed-noise of the PoE baseline.

If G5 improves substantially against the PoE baseline, the right response is
*not* "great, our methods generalize beyond the predicted regime" — it is
"our decomposition is wrong; we need to revisit what we are claiming about
the M1 channel". G5 improvements would be evidence that one of our
'orthogonal' channels (M2 or M3-spatial) is actually picking up M1-flavored
information, which would require either:

- restating the M1 bound to acknowledge the channel that is reaching it, or
- weakening the M2/M3 claims to "these reach a non-trivial subset of M1 too".

Either way, the paper would change. Stating this in advance keeps us from
reverse-rationalizing a positive G5 result into vindication.

## 3. The G6 boundary — H5 and what it implies

We predict (Hypothesis H5) that residual G6 failures after M2+M3 correlate
with **prior insufficiency at the shared $x_T$**: the initial noise has no
two-subject mode reachable by *any* conditioning. This is the principled
limit of the method.

Phase 8 measures this directly via three signals (latent norm of $x_T$,
distance to mono-success $x_T$ states, mono's own joint-correctness at the
shared $x_T$). The deliverable from Phase 8 is *not* "we pushed G6 closer to
zero failures"; it is "we have a quantitative characterization of the part of
G6 that is unfixable from this seed under marginal-only constraints".

The honest version of the headline regime-split table in
[`00_overview.md`](00_overview.md) §2 is "M2+M3 helps G6 partially, with the
size of the residual failure characterized by H5". A version of the paper
that says "we fix G6" is overclaiming; a version that says "we partially fix
G6 and characterize the boundary" is honest and more interesting.

## 4. Sample-scale honesty

All current results are at **pilot scale**: 5 seeds × 10 pairs × 6 groups =
300 cells per method. This is enough to:

- characterize the regime split qualitatively,
- decide the Phase 3.5 decision gate,
- run statistical tests (Spearman, paired Wilcoxon) with a reasonable, but
  not overwhelming, signal.

It is *not* enough to:

- publish headline benchmark numbers ("our method achieves X% joint
  correctness on G6"),
- run a sweep over many baseline methods at confident effect sizes,
- claim per-pair rankings are stable.

The paper will be explicit that headline claims wait on the final-run
extension to ≥ 24 seeds (already deferred in
[plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md)).
At pilot scale we report per-group medians with bootstrap CIs, never per-pair
rankings, and we never claim a number significantly beats a number from
another paper.

## 5. Wall-clock cost

AD-PoE's inner loop adds **2–3× per-step overhead** at active timesteps
(those in $[0.6T, 0.9T]$), which translates to roughly **1.4–1.8× total
sampling wall-clock** vs vanilla PoE depending on the schedule. M2 in
`replace` mode adds nothing (it replaces a forward pass with a forward pass);
M2 in `correction` mode adds one extra UNet forward per active timestep.
M2+M3 combined inherits the M3 cost.

These numbers are stated in
[attention/README.md](../../prototypes/spatial_interaction_sdxl/attention/README.md)
(memory budget) and the project plan; they belong in any paper figure
caption that compares methods. A reviewer wanting "speed-aware" comparisons
will need them too.

## 6. What this work is *not* the same as

A short list of nearby work that this is not:

- **Not joint distillation.** We do not train on joint $(A, B)$ images; if
  we did, the M1 bound would be moot and the paper's mechanistic contribution
  would disappear (see [`02_history_and_motivation.md`](02_history_and_motivation.md) §5).
- **Not Attend-and-Excite.** A&E maximizes per-token attention magnitude;
  AD-PoE minimizes cross-token spatial overlap between two PoE branches.
  Different energy, different gradient target, different regime of failures
  addressed (see [`02_history_and_motivation.md`](02_history_and_motivation.md) §7).
- **Not per-region spatial supervision.** Methods that take subject-region
  boxes or masks (Boxdiff, GLIGEN, etc.) defeat the marginal-only premise by
  introducing extra control signals that PoE does not have access to. We use
  only what is computable from text + the UNet's own outputs.
- **Not cross-model.** The gradient-attention utility is SDXL-UNet-specific.
  Porting to SD3 or PixArt-style DiT backbones is feasible but out of scope
  for the pilot — and would require a separate validation of the M2/M3 split
  (which is empirical, not architectural).
- **Not an exhaustive split of $g_{12,t}$.** M2 + M3-spatial + residual is a
  *useful budget*, not a formal decomposition with theoretical orthogonality.
  The residual is real. We do not claim to recover all of $g_{12,t}$, only
  the parts that align with the two channels we are willing to use.

## 7. Synthesizer regression-to-the-mean risk

The M2 synthesizer is trained on text-encoder outputs alone, with the joint
embedding $e_J$ as supervisory target. SDXL's text encoders were themselves
trained on multimodal contrastive objectives — so the joint embedding $e_J$
encodes information learned from looking at joint $(A, B)$ images during
text-encoder training, even though *we* never look at images.

This is not a bug — it is exactly the channel we want to use. But it has a
risk: if the joint-embedding distribution we are predicting is multimodal
(different valid spatial configurations of "A and B" yield different valid
$e_J$ values), a regression-trained synthesizer will *interpolate* across
modes rather than choose one — producing an $\hat{e}_J$ that lives between
configurations and gives the UNet a smeared, ambiguous conditioning.

The visible signature of this would be M2-replace producing washed-out
two-subject images on G6 — present but indistinct, neither a clean cat-and-dog
side-by-side nor a confident hybrid. If we see this pattern, the fix is
*not* "more capacity"; it is replacing the regression objective with a
mode-aware one (e.g. flow matching on the joint-embedding distribution, or a
conditional VAE). For v1 we accept the risk and report it.

## 8. The honest version of the regime-split table

| Group | What we predict | Honest version |
|---|---|---|
| G1, G2 | M2/M3 not needed (PoE works) | "If our methods help here, it is by accident or by harmless overcorrection." |
| G3 | Variable | Genuinely mixed — do not over-interpret per-pair G3 results. |
| G4 | M3 helps reliably | Reliable in expectation; per-seed variance is real. |
| G5 | Nothing helps | If anything helps, our story is wrong. |
| G6 | M2+M3 helps partially | Bounded above by H5 (prior insufficiency); partial fix, not solved. |

The headline version of the table in [`00_overview.md`](00_overview.md) §2 is
slightly more aspirational. *This* is the version that goes into the paper's
limitations paragraph.

## 9. What a "successful pilot" looks like

To anchor "honest" against "successful", here is what a clean positive
outcome at pilot scale should look like, with the caveats baked in:

- **D1 (F1):** $\rho$ stratifies G1/G2 < G4/G5 < G6 in at least one mode.
  Median G6 $\rho \geq 0.10$ in pooled mode.
- **D2 (F2):** Recovery saturates above zero with capacity on G6 (median
  $\geq 0.20$); near zero on G5.
- **D3 (F3):** Spearman(overlap, $1-$correctness) $\geq 0.3$ on G4 and G6;
  not significant on G5.
- **D4 (F4):** Median $\alpha_{M2} + \alpha_{\text{spatial}} \geq 0.4$ on G6;
  $\alpha_{\text{orthogonal}}$ dominant on G5.
- **F5/F6/F7:** M2 helps G6 (median joint-correctness uplift $\geq 0.05$
  with non-overlapping bootstrap CIs); M3 helps G4; M2+M3 best on G6;
  G5 within noise of PoE baseline.
- **F7 + Phase 8:** residual G6 failures correlate with at least one
  prior-insufficiency signal at $\rho_{\text{Spearman}} \geq 0.3$.

If those land, we have a paper. If they do not, we have a different paper —
the diagnostic-only one — and that is a fine outcome too. The Phase 3.5
decision gate is what protects us from running methods we no longer believe
in.
