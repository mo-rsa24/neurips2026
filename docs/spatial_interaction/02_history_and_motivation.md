# History and Motivation — Why This Project Exists

This file captures the design conversation that produced the work, so the
*why* survives outside chat transcripts. If [`01_theory.md`](01_theory.md) is
the math we ended up with, this is the path we took to get there — including
the things we tried and rejected.

Audience: future-you in six months, or a collaborator who wants to know which
nearby ideas have already been considered and ruled out.

## 1. The starting point — PoE is wrong on G6

The prior pilot work in this repo characterized PoE-vs-monolithic gaps across
six canonical taxonomy groups (see [plans/00_canonical_scope_and_repo_truth.md](../../plans/00_canonical_scope_and_repo_truth.md)
for the taxonomy authority). The clean finding: **PoE works on G1–G2,
disagrees with monolithic on G4, and visibly fails on G6** (coherent collision
pairs, prototypically cat × dog) — producing omission, dominance, hybridization,
or drift in the decoded outputs (see the failure-mode language in
[plans/07_interaction_diagnostic_suite.md](../../plans/07_interaction_diagnostic_suite.md)).

The factorization in [`01_theory.md`](01_theory.md) §1 makes this expected:
$g_{12,t}$ measures exactly what PoE omits, and there is no reason it should be
zero on coherent-collision pairs. The question was *what to do about it
without abandoning PoE's marginal-only premise*.

## 2. The third-prompt failure

The first thing we tried — and the thing that, in hindsight, seems most
"obvious" — was to add the joint prompt as a third forward pass and combine it
with PoE. Several variants:

- $\varepsilon_t^{\text{PoE+J}} = \varepsilon_\theta(x_t, t, e_A) + \varepsilon_\theta(x_t, t, e_B) - \varepsilon_\theta(x_t, t, e_\emptyset) + \lambda \cdot \big(\varepsilon_\theta(x_t, t, e_J) - \varepsilon_\theta(x_t, t, e_\emptyset)\big)$
- $\varepsilon_t^{\text{Joint-only}} = \varepsilon_\theta(x_t, t, e_J)$
- Various blends and schedule-tied mixtures.

These all fail to address the actual pathology, in roughly two ways:

1. **They change the target distribution rather than fix the PoE forward.** If
   we fall back to the joint prompt, we are not doing PoE anymore — we are
   doing standard guided sampling under a single joint condition. That removes
   the marginal-only constraint that motivated PoE in the first place. It also
   inherits whatever pathologies the joint prompt has on its own (which on
   coherent-collision pairs are real: monolithic also fails on a non-trivial
   fraction of G6 seeds).
2. **Linear blends of PoE and joint do not move the spatial-allocation
   pathology.** The two subjects still compete for the same canvas region; the
   blend just trades off which one wins per pixel. The decoded-output failure
   modes (omission, hybridization) survive blending.

The conclusion was that **whatever we do has to act on the PoE forward
itself**, not on a side prompt added to it. That immediately rules out a large
family of seemingly-attractive interventions.

## 3. The embedding-gap discovery

If the intervention has to be on the PoE forward, the next question is *where
in the forward*. The PoE forward consumes three text-encoder embeddings
$(e_A, e_B, e_\emptyset)$ and produces three UNet outputs. There are two
sources of approximation: the *embeddings* the UNet is given, and the *UNet's
nonlinearity* in turning those embeddings into noise predictions.

We measured the embedding side first — it is cheap. For each of the 60
canonical pairs, we encoded $(e_A, e_B, e_\emptyset, e_J)$ through both SDXL
text encoders and computed

$$
\rho \;=\; \frac{\|d_J^\perp\|}{\|d_J\|},
$$

where $d_J = e_J - e_\emptyset$ and $d_J^\perp$ is its component orthogonal to
$\text{span}\{e_A - e_\emptyset, e_B - e_\emptyset\}$. The result was:

- $\rho$ is **not zero** — the joint embedding genuinely lives outside the
  affine span of the singletons.
- $\rho$ is **group-stratified** — small for distinct-supercategory pairs
  (G1/G2), substantially larger for same-supercategory and coherent-collision
  pairs (G4/G5/G6).

This was the first concrete pointer at a real, recoverable channel: the joint
embedding carries information that PoE *cannot in principle reach* because PoE
never uses $e_J$. The text encoder, trained on natural-language joint
captions, has already encoded some of the joint-distribution structure into
the embedding space. We can synthesize an approximation $\hat{e}_J$ from the
singletons via a small learned function and feed it back through the UNet.

That is M2. It is the discovery that turned this project from "PoE is broken"
into "here is one specific channel through which it is broken, and it is fixable
without retraining on images". The synthesizer's training-only-on-text design
falls out of this directly: see
[embeddings/README.md](../../prototypes/spatial_interaction_sdxl/embeddings/README.md).

## 4. The spatial-allocation hypothesis

M2 alone does not explain the *spatial* failure modes we see in G6. Even if
$\hat{e}_J \approx e_J$, the UNet still has to decide where in the canvas to
place each subject. On coherent-collision pairs (cat × dog) the per-token
cross-attention masses for "cat" and "dog" tend to concentrate on the same
spatial region — the canvas's center, where a single subject would normally
go. The two subjects then compete; one wins per pixel, the other gets washed
out or hybridized.

This is the well-known pathology Attend-and-Excite (Chefer et al. 2023) and
its descendants address by *increasing* per-token attention magnitude. We are
after something different: the *cross-token spatial overlap* between the
prompt-A subject's attention map and the prompt-B subject's attention map. If
we could push those apart at the right timesteps, each subject would claim its
own region of the canvas and stop fighting for the same pixels.

That is M3-spatial. The hypothesis is that the dominant non-M2 component of
$g_{12,t}$ on G4/G6 lives along $\nabla_{x_t} \mathcal{L}_{\text{att}}$, and
following $-\nabla_{x_t} \mathcal{L}_{\text{att}}$ during sampling
approximates the spatial part of the joint-conditional pull. D3 tests the
predictive half (overlap predicts failure); D4 tests the directional half
(some of $g_{12,t}$ aligns with the gradient); the AD-PoE sampler tests the
intervention half (descending the gradient improves outputs). All three have
to land for M3-spatial to be vindicated.

## 5. Why we rejected joint distillation

A natural-feeling alternative is to train the UNet (or a small adapter) on
joint $(A, B)$ images so it learns the joint conditional directly. We rejected
this for two reasons:

1. **It dissolves the marginal-only premise.** PoE's whole point is that you
   compose at inference time without ever needing joint training data. If we
   train on joint data we are no longer testing what PoE can be repaired into;
   we are training a new conditional model and the comparison becomes
   uninteresting.
2. **It would obscure the M1 identifiability bound.** The M1 bound is exactly
   the claim that joint information is not in the marginals. Training on
   joints makes that bound vacuous and the paper's mechanistic contribution
   disappears.

If you want a joint-trained baseline, that is a different paper. We
deliberately keep this one inside the marginal-only constraint so the
identifiability bound remains a real limit.

## 6. Why we landed on M2 + M3-spatial together

Three properties pushed us toward this specific pair of methods:

1. **Consistent with the marginal-only constraint.** Both intervene on
   channels (text encoder, UNet internals) that are upstream of, or downstream
   of but local to, the singleton conditionals. Neither reveals joint training
   data to the model.
2. **Mechanistically distinct, with a clean decomposition.** M2 lives in
   embedding space; M3-spatial lives in the UNet's cross-attention. The
   variance fractions $\alpha_{M2}$ and $\alpha_{\text{spatial}}$ measured by
   D4 are designed to be largely separable — one acts before the UNet's
   conditioning is applied, the other inside its attention layers. (They are
   not perfectly orthogonal — both ultimately change the UNet's noise
   prediction — but the variance accounting is informative enough to drive
   the decision gate.)
3. **They make a falsifiable per-group prediction.** G5 (prior entanglement)
   should not improve under either method, because its dominant mechanism is
   M1 — the prior itself does not place the two subjects in the same image
   distribution at all. If G5 improves substantially, our decomposition is
   wrong and we will say so. The honest version of this is in
   [`05_caveats_and_limits.md`](05_caveats_and_limits.md) §2.

## 7. What this is *not* — Attend-and-Excite

A reviewer who has read the diffusion-attention literature will reach for
Attend-and-Excite (A&E) immediately. A one-paragraph contrast:

A&E **maximizes** the *per-token attention magnitude* of subject tokens —
"make sure the word 'cat' gets attended to somewhere strongly". The energy is
$\sum_k \max_{i,j} M_k[i,j]$ over subject tokens $k$; the gradient pushes
attention into peakier maps. This addresses *omission* directly (a subject
being attended to nowhere).

We **minimize** the *cross-token spatial overlap* between two PoE branches:
$\mathcal{L}_{\text{att}}(x_t) = \text{overlap}(M_A(x_t), M_B(x_t))$ where
$M_A, M_B$ come from *different forward passes* with different prompts. The
energy is symmetric in the two subjects and operates on the cross-product, not
the diagonal. The gradient pushes the two branches' attention masses into
*disjoint regions of canvas space*. This addresses *spatial allocation*
directly (two subjects fighting over the same pixels).

The two are complementary — in principle, A&E plus AD-PoE could be combined.
We do not, because (a) A&E is single-prompt, not PoE-aware, and grafting it
onto a PoE pipeline is non-trivial; (b) the empirical finding on G6 is that
both subjects *are* attended to, just on the same region — A&E's "make them
peakier" does not solve our problem. It would solve omission on G4 cases where
one subject is genuinely missing, which is part of G4's failure profile but
not the dominant one we are after.

For the design rationale that turned this hypothesis into the actual sampler
(active range, inner steps, branch-wise tokens, gradient-attention utility),
see [`04_methods_design.md`](04_methods_design.md).

## 8. The principled-limit story (G6 prior insufficiency)

One more piece of conversation history worth preserving. Even after M2+M3, we
expect a non-trivial fraction of G6 seeds to still fail. Hypothesis H5 is that
those failures correlate with a property of the *initial noise* $x_T$:
specifically, that the prior $p(x_T)$ at this seed has no two-subject mode
reachable by any conditioning.

The intuition: SDXL's prior is single-subject-biased — typical photographs in
its training distribution have one prominent subject. Some seeds happen to
produce $x_T$ states that, when denoised under any conditioning, collapse to
single-subject layouts. No marginal-only intervention can fix this, because
the issue is in the prior we share with the unconditional denoiser, not in
how we combine conditionals.

Phase 8 of the project measures this directly (latent norm of $x_T$, distance
to mono-success $x_T$ states, mono's own joint-correctness at the shared $x_T$).
The deliverable is *not* "we fixed G6"; it is "we fixed the part of G6 that is
fixable, and we have a quantitative characterization of the part that is not".

This is the difference between a method paper that overclaims and one that
calibrates its claims to a measured boundary. The boundary lives here, in
this section, and in [`05_caveats_and_limits.md`](05_caveats_and_limits.md) §3.
