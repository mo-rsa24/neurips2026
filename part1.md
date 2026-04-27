## Interaction-field view of compositional generation

We argue that the gap between semantic and logical composition is governed by an omitted interaction field in score space. The central issue is therefore not whether Product-of-Experts is simply right or wrong, but whether the missing interaction term is zero, small, structured, or too complex to recover from singleton marginals alone. This framing turns compositional failure from a loose empirical observation into a precise mathematical object, and it aligns naturally with an interaction-field analysis layer built on top of the existing SDXL pilot and prototype-corrector pipeline.   

### 1. Exact formulation

Let (x_t) denote the noisy latent at diffusion time (t), and let (c_1,c_2) be two concepts. A general dependent joint can be written as
[
p_t(x_t\mid c_1,c_2)
\propto
\frac{p_t(x_t\mid c_1),p_t(x_t\mid c_2)}{p_t(x_t)}
;\psi_{12,t}(x_t;c_1,c_2).
]

The Bayes or PoE term
[
\frac{p_t(x_t\mid c_1),p_t(x_t\mid c_2)}{p_t(x_t)}
]
is the zeroth-order composition rule. The additional factor
[
\psi_{12,t}(x_t;c_1,c_2)
]
is the interaction expert. It captures precisely the structure that singleton marginals cannot express on their own, including binding, relation, spatial exclusion, object allocation, semantic slot competition, feature-channel conflict, material or texture conflict, style-content interference, and analogous forms of interference in medical images. The real joint-free question is therefore not whether PoE can work in the abstract, but whether one can estimate or regularize (\psi_{12,t}), or equivalently its score contribution, without direct access to the true semantic joint. 

### 2. Score and energy forms

Taking gradients yields the score decomposition
[
s_{12,t}(x_t)
=============

s_{1,t}(x_t)+s_{2,t}(x_t)-s_{0,t}(x_t)+g_{12,t}(x_t),
]
where
[
s_{12,t}(x_t)=\nabla_{x_t}\log p_t(x_t\mid c_1,c_2),\qquad
s_{i,t}(x_t)=\nabla_{x_t}\log p_t(x_t\mid c_i),\qquad
s_{0,t}(x_t)=\nabla_{x_t}\log p_t(x_t),
]
and
[
g_{12,t}(x_t)=\nabla_{x_t}\log \psi_{12,t}(x_t;c_1,c_2).
]

This is the organizing equation. Raw PoE corresponds to the special case (g_{12,t}=0). Approximate PoE assumes (g_{12,t}) is negligible. Corrected composition attempts to estimate or regularize (g_{12,t}). Semantic joint prompting can be understood as giving the model implicit access to the effect of (g_{12,t}). The practical question is therefore whether this interaction field is negligible, structured enough to approximate, or fundamentally too complex to recover from marginals alone.  

The same point can be written in energy language. If
[
p_t(x_t\mid c)\propto \exp(-E_t(x_t;c)),
]
then
[
E_t(x_t;c_1,c_2)
================

E_t(x_t;c_1)+E_t(x_t;c_2)-E_t(x_t)+I_{12,t}(x_t),
]
with
[
g_{12,t}(x_t)=-\nabla_{x_t}I_{12,t}(x_t).
]
This makes clear that conditional dependence is still compatible with a product-of-experts view, but only if one allows an additional interaction expert rather than insisting on singleton experts alone. 

### 3. Correct interpretation of the interaction ratio

The interaction expert must be stated carefully. The ratio
[
\psi_{12,t}(x_t;c_1,c_2)
========================

\frac{p_t(x_t\mid c_1,c_2)}
{p_t(x_t\mid c_1)p_t(x_t\mid c_2)/p_t(x_t)}
]
is not exactly the conditional-dependence ratio in (x_t)-space. It is proportional to it:
[
\psi_{12,t}(x_t;c_1,c_2)
\propto
\frac{p_t(c_1,c_2\mid x_t)}
{p_t(c_1\mid x_t)p_t(c_2\mid x_t)}.
]
The proportionality constant is independent of (x_t) and depends only on (p(c_1),p(c_2)), and (p(c_1,c_2)). The precise consequence is that conditional independence given (x_t) implies that (\psi_{12,t}) is constant in (x_t), hence
[
g_{12,t}(x_t)=\nabla_{x_t}\log\psi_{12,t}(x_t;c_1,c_2)=0.
]
That is the correct version of the conditional-independence statement. 

### 4. Identifiability and the scope of joint-free recovery

This formulation immediately gives a negative result. Singleton marginals do not identify the dependent joint in general. There is therefore no universal operator
[
\Phi(s_1,s_2,s_0)=s_{12}
]
that can recover the correct joint score for arbitrary dependent concepts from marginal scores alone. Different joints may share the same marginals while differing in their interaction term. Exact recovery without assumptions is therefore impossible in general. Any successful joint-free method must inject additional structure through representation constraints, spatial priors, retrieval priors, sequential structure, acceptance criteria, or learned surrogates. This is the right impossibility statement: not that joint-free composition never works, but that assumption-free exact recovery is non-identifiable.  

A related caution follows from this. One should not claim that the true interaction ratio (\psi_{12,t}) can be estimated without joint samples, a joint prompt, or equivalent joint signal. That claim is too strong. What can be claimed is weaker and more defensible: one may attempt to estimate a surrogate (\hat\psi_{12,t}), or directly a surrogate interaction field (\hat g_{12,t}), from marginal geometry, retrieval priors, paired positives, or representation structure. 

### 5. Sequential and autoregressive formulations

The autoregressive question is naturally absorbed by this framework. A correct sequential factorization is
[
p_t(x_t\mid c_1,c_2)\propto p_t(x_t\mid c_1),p_t(c_2\mid x_t,c_1).
]
Relative to Bayes or PoE,
[
p_t(x_t\mid c_1,c_2)
\propto
\frac{p_t(x_t\mid c_1)p_t(x_t\mid c_2)}{p_t(x_t)}
\cdot
\frac{p_t(c_2\mid x_t,c_1)}{p_t(c_2\mid x_t)}.
]
Thus sequential or autoregressive composition does not eliminate the interaction term; it re-expresses it as a conditional compatibility ratio,
[
\psi_{12,t}(x_t;c_1,c_2)\propto \frac{p_t(c_2\mid x_t,c_1)}{p_t(c_2\mid x_t)}.
]
This is conceptually important because it shows that the interaction never disappears. Different composition paradigms differ mainly in how they parameterize or approximate it. 

### 6. A three-part view of the field

This yields a more precise decomposition of the literature. One should distinguish among three settings:
[
\text{semantic joint},\qquad \text{raw PoE},\qquad \text{interaction-corrected PoE}.
]
Semantic joint methods directly approximate (p_t(x_t\mid c_1,c_2)). Raw PoE assumes (g_{12,t}=0). Interaction-corrected PoE retains the marginal base term and attempts to estimate or regularize the omitted interaction field. This third category is the scientifically interesting one because it isolates the missing object rather than hiding it inside a full joint prompt. 

### 7. Regimes of interaction

At the theoretical level, the framework naturally induces three regimes.

If (g_{12,t}\approx 0), interaction is negligible and PoE should already be close to semantic composition. If (g_{12,t}\neq 0) but is simple or low-dimensional, interaction is structured and a well-designed corrector may recover much of the joint without an explicit joint prompt. If (g_{12,t}) is highly nonlinear or semantically entangled, then joint-free recovery becomes implausible without stronger assumptions or semantic guidance. 

The interaction-field figure plan refines this theoretical picture into empirical interaction categories that sit on top of the existing six-group paper taxonomy. These are: negligible interaction, structured spatial interaction, structured feature interaction, role or scene allocation interaction, and complex or hard-to-recover interaction. The document is explicit that these categories do not replace the paper taxonomy; they form a second explanatory axis for why the composability gap appears. 

### 8. Co-occurrence and representation claims

Two related claims should be handled carefully. High co-occurrence is not a theorem that (g_{12,t}) is small. Frequent co-occurrence can also reflect strong dependence. At most, co-occurrence should be treated as a proxy for learnability, stability, or reachability of the joint attractor under the trained model, and possibly as a predictor of smaller empirical semantic-vs-PoE gaps. It is not equivalent to conditional independence. 

Likewise, the claim that better representation implies simpler (g_{12,t}) is appealing, but it is not theorem-level unless formal conditions are stated. A defensible condition would involve approximate separation of concept-specific score Jacobians or weak cross-coupling between concept subspaces. Without such a condition, the representation claim should be treated as a motivating hypothesis rather than a proved implication. 

### 9. Positioning CO3

CO3 fits neatly into this framing, but it must be positioned precisely. The method makes the idea of a corrective factor explicit by proposing a corrected distribution that suppresses overlap between the joint prompt distribution and individual concept distributions, and it implements that idea in Tweedie space under specific weight constraints. However, it still uses the full joint prompt (C) in the numerator. It is therefore not a pure joint-free composition method. It is a semantic-guided corrector. That makes it evidence that corrective factors matter, but not evidence that singleton marginals alone suffice.   

### 10. What can be done with this formulation

This formulation supports four concrete research moves.

First, it supports a limitation result: marginals alone do not identify the joint, so exact assumption-free recovery is impossible in general. Second, it supports the definition of restricted success regimes in which (g_{12,t}) is small or structured, such as disjoint spatial occupancy, approximately orthogonal feature subspaces, style-content decomposition, anatomically separated pathologies, or factorized latent structure. Third, it supports algorithm design by replacing raw PoE with
[
\tilde s_{12,t}(x_t)=s_{1,t}(x_t)+s_{2,t}(x_t)-s_{0,t}(x_t)+\hat g_{12,t}(x_t),
]
where (\hat g_{12,t}) is a surrogate interaction field. Fourth, it turns the composability gap into a measurable scientific object. 

The candidate estimator families should be stated explicitly. A geometry-based interaction corrector uses disagreement between marginals, such as cosine conflict, norm imbalance, directional opposition, or Jacobian disagreement, to estimate repulsion from collision modes. A latent-partitioned interaction model applies PoE only where composition is safe and applies the interaction correction on a shared or conflict subspace, making direct contact with representation factorization hypotheses. A gated composition model replaces fixed score addition with state-dependent weights and an additional corrective component. An acceptance or MCMC-style correction uses PoE to propose samples and then accepts, rejects, or reweights them based on joint-consistency criteria, rather than attempting to reconstruct the exact score field directly. These are distinct modeling directions and should not be collapsed into a single vague “corrector” category. 

### 11. Measurement program

The framework becomes scientifically useful once the interaction field is turned into a measurable object. Define the semantic-vs-PoE gap
[
\Delta_t(x_t)
=============

## s^{\mathrm{sem}}_{12,t}(x_t)

\big(s_{1,t}(x_t)+s_{2,t}(x_t)-s_{0,t}(x_t)\big),
]
and the interaction-strength summary
[
\Gamma_t=\mathbb E\big[|\Delta_t(x_t)|^2\big].
]
When the semantic joint is available only for evaluation, (\Delta_t) and (\Gamma_t) provide an empirical proxy for the missing interaction field. This yields a diagnostic, a theory object, an evaluation metric, and a way to compare concept-pair types and representations. The pasted note explicitly identifies this as the most actionable next experiment, and the interaction-field figure plan operationalizes it via disagreement AUC, peak disagreement, peak timestep, early-step AUC, endpoint distance to monolithic, and semantic deltas versus PoE.   

### 12. Experimental program and figure pipeline placement

The interaction-field figure plan already specifies how this analysis should fit into the existing paper workflow. It introduces two additional analysis waves. Wave 1.75 is a seed-42, representative-pair, figure-first diagnostic pass. Wave 2.5 is a groupwise quantification pass over more pairs and seeds. Both waves are designed to consume the same canonical pair directories as the existing pipeline while keeping prototype outputs isolated under the prototype directory. The plan explicitly states that it is a companion note, not a replacement for the canonical figure pipeline. 

The experimental program is divided into three families. Descriptive diagnostics compare `prompt_a`, `prompt_b`, `monolithic`, `poe`, and prototype correction outputs such as `gradient_penalty`, `co3_balance`, `two_region_split`, and `proto_mask_layout`. Predictor analysis tests whether semantic-vs-PoE failure is predictable from marginal-only signals such as Tweedie disagreement energy, early-step AUC, peak disagreement time, singleton saliency overlap, proto-mask separation, activation norm imbalance, and conflict concentration. Correction experiments evaluate whether simple structured surrogates for the missing interaction term reduce artifacts or move samples toward monolithic behavior. The plan is explicit that the main questions are whether disagreement peaks early or persists, whether failures cluster by taxonomy group, whether correction methods truly reduce conflict, and whether improvements are semantic rather than merely visual. 

### 13. Metrics and figures

The figure plan prioritizes a Tier 1 metric slate: `tweedie_disagreement_auc`, `tweedie_disagreement_peak`, `tweedie_disagreement_t_peak`, `tweedie_disagreement_early_auc`, `singleton_saliency_overlap`, `proto_mask_separation`, `endpoint_distance_to_monolithic`, `endpoint_distance_to_poe`, `joint_probe_delta_vs_poe`, and `blip_vqa_delta_vs_poe`. It also lists optional follow-on metrics such as score-space cosine disagreement, Jacobian disagreement or curvature proxies, cross-attention overlap, CLIP distance to monolithic, and detector-based separation metrics. These details should be preserved because they make the measurement program concrete and prevent the theory from floating above the implementation. 

The figure slate should also be preserved as written: a representative correction panel, a disagreement trajectory grid, groupwise interaction-strength distributions, predictor-vs-gap scatter plots, method benefit by group, and a single-pair interaction explainer. The staged execution plan matters as well: Stage A is the representative-pair feasibility pass at seed 42, Stage B is the representative-pair robustness pass across pilot seeds, and Stage C is full taxonomy quantification, first at seed 42 and then across seeds if affordable. 

### 14. Operational constraints and validation logic

Several operational constraints from the plan are worth preserving because they determine how the analysis should be run. The interaction-field work is analysis-only and should not require changes to canonical paper assets. Prototype outputs are expected to include corrected images, flat trajectories, `metrics.json`, `prototype_assets.json`, and comparison panels. The plan recommends expanding `metrics.json` into a richer interaction-summary bundle in the future, but it explicitly requires that prototype outputs remain isolated from canonical `grid_assets.json`, mainline pair directories, and paper-run metrics files. These are not incidental implementation details; they are part of keeping the analysis layer modular and auditable. 

The validation checklist should also remain intact in substance. Representative-pair figures should use the same seed and pair ordering as the main figure pipeline. Groupwise plots should aggregate by the existing six paper groups. Every correction method should be evaluated relative to PoE, not merely in absolute terms. Claimed improvements should be supported by at least one semantic or probe-based metric rather than visual inspection alone. Low-interaction groups should exhibit lower disagreement summaries than coherent-collision groups, and early-step disagreement should be explicitly checked for structured spatial conflicts. 

### 15. Paper-ready scope and future-work boundary

The merged framing is strong enough to support a paper if it is kept careful. What should be claimed now is the characterization of the composability gap as an omitted interaction field, the identifiability limit, the measurable gap (\Delta_t), the interaction-regime taxonomy, and the diagnostic-predictive-corrective experimental program. What should be treated more cautiously are fully general claims about recovering (\psi_{12,t}) without joint signal, and practical estimator families that have not yet been instantiated and tested. Those belong either in a proposed-method section if a concrete estimator exists, or in future work if they remain conceptual directions. This distinction was explicit in the pasted critique and should remain explicit here. 

### 16. Final thesis

The cleanest statement is the following:

> The gap between semantic and logical composition is governed by an omitted interaction field (g_{12,t}) in score space. Raw PoE is the special case (g_{12,t}=0). Joint-free composition should therefore be understood not as naive score addition, but as the problem of estimating or regularizing the interaction field from additional structure, priors, or representation constraints. The proper empirical program is to diagnose this gap, test whether it is predictable from marginal-only signals, and evaluate structured surrogates that reduce it under clearly defined interaction regimes.  

This stricter version preserves the main equation, the careful caveats, the autoregressive reformulation, the estimator menu, the measurement program, the exact figure-plan structure, and the operational constraints, while removing commentary that is not part of the scientific argument.
