# Spatial-Interaction Repair of PoE in SDXL — Overview

This is the entry point for the `prototypes/spatial_interaction_sdxl/` work. It is
written for a reader who has not seen the conversation in which this project was
designed — every claim here is unpacked elsewhere in this `docs/spatial_interaction/`
tree, and the code lives at [prototypes/spatial_interaction_sdxl/](../../prototypes/spatial_interaction_sdxl/).

If you only have one minute, read sections 1–2.

## 1. Thesis in one paragraph

Product-of-Experts (PoE) text-to-image diffusion combines two singleton conditionals
$\varepsilon_\theta(x_t, e_A)$ and $\varepsilon_\theta(x_t, e_B)$ as a sum minus the
unconditional. This forward is exact only when the two concepts are conditionally
independent given $x_t$. In the cases that matter — same-supercategory subjects
that compete for the same canvas region (cat × dog, the *G6* group in the canonical
taxonomy) — they are not. The omitted term

$$
g_{12,t}(x_t) \;:=\; \varepsilon_\theta(x_t, t, e_J) \;-\; \varepsilon_t^{\text{PoE}}(x_t)
$$

decomposes operationally into three sources: **M1** (data-level interaction,
identifiability-bounded and irrecoverable from singleton image marginals), **M2**
(text-encoder embedding gap, recoverable via a learned synthesizer that maps
$(e_A, e_B, e_\emptyset) \to \hat{e}_J$), and **M3-spatial** (UNet score
nonlinearity localized to the cross-attention spatial-allocation pathway,
recoverable via inner-loop attention-disjointness optimization). Our contribution
is to characterize this decomposition empirically with four diagnostics (D1–D4)
and to demonstrate two partial corrections (M2 embedding repair, M3 attention
disjointness), with a *predicted regime split* that says where each method will
fail. The full derivation is in [`01_theory.md`](01_theory.md).

## 2. Headline prediction — the regime split

The decomposition makes a falsifiable per-group prediction. Below is what we
expect each method to do, by canonical taxonomy group (G1–G6 are defined in
[scripts/taxonomy_manifest.py](../../scripts/taxonomy_manifest.py)):

| Group | What it tests | Predicted dominant mechanism | M2 helps? | M3 helps? | M2+M3 |
|---|---|---|---|---|---|
| G1 (distinct supercategory, distinct region) | Easy composition baseline | Negligible $g_{12,t}$ | n/a (already works) | n/a | n/a |
| G2 (distinct supercategory, shared region) | Mild spatial competition | Mostly M2 | Yes | Marginal | Marginal over M2 |
| G3 (boundary) | Mixed | Variable | Variable | Variable | Variable |
| G4 (distinct supercategory, hard spatial) | Spatial allocation dominates | Mostly M3-spatial | Marginal | **Yes** | Best on G4 |
| G5 (prior entanglement) | M1-dominated by construction | Mostly M1 (forbidden) | **No** | **No** | **No** — predicted negative |
| G6 (coherent collision, e.g. cat × dog) | Both M2 and M3 active | M2 + M3-spatial | Partial | Partial | **Best on G6** |

Read this as a contract with the reader: G5 is *predicted not to improve*. If it
does, our decomposition is wrong, not vindicated. The honest version of this
table — including caveats — is in [`05_caveats_and_limits.md`](05_caveats_and_limits.md).

## 3. Decision tree for the reader

Where to go next depends on what you came for.

- **You want the math** → [`01_theory.md`](01_theory.md). The exact factorization,
  the score-form identity, the M1/M2/M3 operational definitions, and why they are
  the right channels to intervene on.
- **You want to know why this project exists** → [`02_history_and_motivation.md`](02_history_and_motivation.md).
  The third-prompt failure that ruled out one obvious fix, the embedding-gap
  measurement that pointed at M2, the spatial-allocation hypothesis behind M3,
  and the alternatives we rejected (joint distillation, per-region supervision).
- **You are about to run diagnostics for the first time, or read a diagnostic
  figure** → [`03_diagnostics_rationale.md`](03_diagnostics_rationale.md). Per
  diagnostic: hypothesis, metric formula and *why this formula*, expected
  per-group outcome, how to read the figure.
- **You want to extend or ablate the methods** → [`04_methods_design.md`](04_methods_design.md).
  Why M2 ships in two modes (replace and correction), why AD-PoE uses branch-wise
  tokens, the gradient-attention design, the active-range and inner-step choices.
- **You are reviewing the work and want to know what we will not claim** →
  [`05_caveats_and_limits.md`](05_caveats_and_limits.md). The M1 identifiability
  bound, the predicted G5 negative result, the G6 boundary characterization,
  pilot-scale honesty.
- **You want to reproduce one pair end-to-end before trusting the pipeline** →
  [`06_walkthrough_one_pair.md`](06_walkthrough_one_pair.md). The cat × dog G6
  pair at seed 42, every diagnostic and method run, with expected values and a
  troubleshooting line per step.
- **You hit a symbol you do not recognize** → [`07_glossary.md`](07_glossary.md).

## 4. Glossary card (the minimum)

The full table is in [`07_glossary.md`](07_glossary.md). For now:

| Symbol | Meaning |
|---|---|
| $x_t$ | Latent at diffusion timestep $t$. |
| $\varepsilon_\theta(x_t, t, e)$ | UNet noise prediction conditioned on embedding $e$. |
| $e_A, e_B, e_\emptyset, e_J$ | Text-encoder embeddings of prompts A, B, empty, joint $J = \text{"A and B"}$. |
| $\varepsilon_t^{\text{PoE}}$ | $\varepsilon_\theta(x_t, t, e_A) + \varepsilon_\theta(x_t, t, e_B) - \varepsilon_\theta(x_t, t, e_\emptyset)$. |
| $g_{12,t}(x_t)$ | Omitted interaction field $\varepsilon_\theta(x_t, t, e_J) - \varepsilon_t^{\text{PoE}}(x_t)$. |
| $\hat{e}_J$ | Synthesized joint embedding $f(e_A, e_B, e_\emptyset)$, learned. |
| $\rho$ | $\|d_J^\perp\| / \|d_J\|$, the orthogonal component of $e_J - e_\emptyset$ outside $\text{span}\{e_A - e_\emptyset, e_B - e_\emptyset\}$. |
| $\alpha_{M2}, \alpha_{\text{spatial}}$ | Variance fractions of $g_{12,t}$ explained by M2 and by the spatial direction; reported by D4. |

## 5. Where the code lives

- **Module root:** [prototypes/spatial_interaction_sdxl/](../../prototypes/spatial_interaction_sdxl/).
- **Run instructions:** [prototypes/spatial_interaction_sdxl/README.md](../../prototypes/spatial_interaction_sdxl/README.md)
  is the operational entry point. Subdirectory READMEs cover
  [embeddings/](../../prototypes/spatial_interaction_sdxl/embeddings/README.md)
  (M2), [attention/](../../prototypes/spatial_interaction_sdxl/attention/README.md)
  (M3), and [diagnostics/](../../prototypes/spatial_interaction_sdxl/diagnostics/README.md)
  (D1–D4).
- **Phase sequencing and decision gate:** [plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md).
- **Diagnostic-suite background:** [plans/07_interaction_diagnostic_suite.md](../../plans/07_interaction_diagnostic_suite.md)
  (older paper-figure-suite plan; D1–D4 here are the next-generation refinement).
- **Figure-pipeline wiring:** [FIGURE_PIPELINE.md](../../FIGURE_PIPELINE.md), Phase H2.

This `docs/spatial_interaction/` tree is the *why* layer. The READMEs and plans
above are the *how* and *what*. If you ever feel the docs are restating run
instructions, that is a bug — file it or fix it.
