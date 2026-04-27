# Scientific Narrative

This document defines the actual paper story to write, the claims to emphasize, and the phrases to avoid.

## Core Thesis

The paper should be written around one sentence:

> Semantic prompting and PoE share the same Bayes composition base term, but raw PoE fails when it omits an interaction field `g_{12,t}` that the semantic joint implicitly supplies.

Everything else should serve this thesis.

## Contribution Hierarchy

### Primary Contribution

- Exact reformulation of semantic-vs-logical composition through an interaction-field decomposition.
- Careful statement of the identifiability limit: singleton marginals do not determine the dependent joint.
- Empirical characterization of where the semantic-vs-PoE gap is small, structured, or severe across the SDXL six-group taxonomy.

### Secondary Contribution

- Pair-type-aware output-level evidence showing that joint correctness, not marginal cue presence, is the right image-level diagnostic.
- Oracle-vs-PoE diagnostics as mechanistic evidence that the omitted interaction term is not uniform across cases.

### Appendix-Only Contribution

- `p*` / SD-IPC reachability as a secondary question about recoverability from language.

## Title Directions

Use titles that foreground the formal object and the failure characterization rather than general compositional generation claims.

Candidate titles:

1. `Semantic and Logical Composition Share a Bayes Base Term: Characterizing the Missing Interaction Field in Diffusion Models`
2. `The Missing Interaction Field in Diffusion Composition`
3. `From Product of Experts to Semantic Composition: An Interaction-Field View of Diffusion Failure`
4. `Why Product of Experts Fails: Interaction Fields in Semantic Composition`

Preferred direction:

- Title 3 if the paper wants a broader, reader-friendly framing.
- Title 2 if the paper wants the sharpest technical identity.

## Abstract Skeleton

### Sentence 1: Problem

State that semantic joint prompting and score-level PoE are often treated as distinct composition mechanisms, but their relationship is usually framed too loosely.

### Sentence 2: Formal Reframing

State the exact dependent-joint factorization and the induced score decomposition with interaction field `g_{12,t}`.

### Sentence 3: Main Theoretical Point

State that raw PoE is the special case `g_{12,t}=0`, and that singleton marginals do not identify the dependent joint in general.

### Sentence 4: Empirical Program

State that the paper studies the semantic-vs-PoE gap in SDXL under shared noise across a six-group taxonomy of concept-pair interactions.

### Sentence 5: Main Empirical Result

State that the gap is structured across the taxonomy and is better captured by joint-correctness probes and oracle-vs-PoE diagnostics than by marginal cue-presence scores alone.

### Sentence 6: Scope Boundary

State that the paper characterizes the missing interaction field and PoE failure modes; it does not claim general interaction recovery from singleton marginals alone.

## Exact Claim Wording

Use wording close to the following.

### Main Claim

> We show that semantic prompting and PoE share the same Bayes composition base term, and that their discrepancy is governed by an omitted interaction field in score space.

### Failure Claim

> PoE failure is therefore not best understood as a binary success-or-failure property of score addition, but as a question of whether the interaction field is negligible, structured, or too complex to recover from singleton marginals alone.

### Identifiability Claim

> Because different dependent joints can share the same singleton marginals, there is no universal marginal-only operator that recovers the correct joint score in full generality.

### Empirical Claim

> In SDXL, the semantic-vs-PoE gap is structured across the six-group taxonomy and is reflected both in output-level joint correctness and in oracle-vs-PoE trajectory diagnostics.

### Theory-To-Taxonomy Claim

> The formal theory yields three abstract interaction regimes, while the six-group taxonomy refines those regimes into distinct empirical subclasses chosen to separate different observable mechanisms of interaction failure.

## Section Order

### 1. Introduction

- Open with the mismatch between semantic prompting and logical score composition.
- Immediately reframe the problem as omitted interaction structure.
- Do not begin with benchmark survey material or reachability.

### 2. Formal Framework

- Present the exact dependent-joint factorization.
- Derive the score decomposition and energy form.
- State the three paper-safe results:
  - raw PoE is `g_{12,t}=0`
  - conditional independence given `x_t` implies zero interaction score contribution
  - singleton marginals do not identify the dependent joint

### 3. Interaction Regimes

- Introduce negligible, structured, and complex interaction as the theory-level regimes.
- Explain that the six empirical groups are an interpretive overlay, not a theorem-generated partition.
- State explicitly that the six groups refine the three abstract regimes into distinct observable mechanisms, especially by unpacking the otherwise too-broad structured-interaction regime.
- Answer “why six?” directly: six is not claimed to be mathematically unique, but it is the smallest practical refinement in this study that separates supported co-occurrence, factorization, role allocation, unsupported dual-object staging, prior entanglement, and hard coherent collision.

### 4. Experimental Design

- Define the SDXL shared-noise pilot and the six-group taxonomy from the manifest.
- Introduce the representative-pair qualitative figures.

### 5. Output-Level Failure Characterization

- Put pair-type-aware joint probes first.
- Use BLIP-VQA only as supportive marginal evidence.

### 6. Mechanistic Failure Characterization

- Introduce oracle-vs-PoE diagnostics as the closest implemented bridge from theory to evidence.
- Keep the scope careful if aggregation remains partial.

### 7. Discussion

- Emphasize what is now supported.
- Separate supported conclusions from future estimator directions.

### Appendix

- Reachability.
- Extra qualitative panels.
- Any prototype-only correction content if retained at all.

## Do Not Overclaim

- Do not claim that semantic prompting “recovers the true interaction field” in a theorem-strength sense.
- Do not claim that the six taxonomy groups are a formal partition of the three interaction regimes.
- Do not claim that the repo already supports general interaction estimation or correction benchmarking.
- Do not write as if 24-seed final-run evidence already exists.
- Do not let BLIP-VQA stand in for joint correctness when the pair-aware probe is available.
- Do not let `p*` reachability dominate the narrative order.

## Preferred Framing Moves

- Prefer “omitted interaction field” over “PoE is wrong.”
- Prefer “characterize failure regimes” over “solve composition.”
- Prefer “pair-type-aware joint correctness” over “semantic score” unless the metric is precisely defined.
- Prefer “pilot-first evidence” over “final benchmark.”
- Prefer “oracle-vs-PoE diagnostic” over “oracle proof,” because the current implementation is still an empirical diagnostic.
- Prefer “empirical refinement of the theory” over “taxonomy derived from the theorem.”

## Required Bridge Paragraph

The rewritten paper should contain one short paragraph, either at the end of the formal framework section or at the start of the experimental design section, with content close to this:

> The theory identifies three abstract interaction regimes: negligible, structured, and complex interaction. These regimes are too coarse to serve directly as an evaluation taxonomy, because the broad structured-interaction regime contains several distinct empirical failure mechanisms. We therefore refine the theory into a six-group taxonomy that separates supported co-occurrence, feature factorization, role allocation, unsupported dual-object staging, prior entanglement, and hard coherent collision. The six groups are not claimed to be mathematically unique; they are the smallest practical refinement in this study that preserves mechanism-level interpretability.

## Recommended Mapping Table

The paper should include, in prose or table form, the following dominant-mechanism mapping.

| Theory-level regime | Taxonomy groups | Dominant mechanism |
| --- | --- | --- |
| Negligible interaction | G1 Co-occurrence, G2 Factorization | Supported joint mode or approximate factorization |
| Structured interaction | G3 Object-Scene, G4 Dual-Object, G5 Prior Entanglement | Role allocation, unsupported staging, or prior hijack |
| Complex interaction | G6 Coherent Collision | Hard same-slot competition / identity conflict |

## Paper-Safe Future Work Sentences

- “A natural next step is to test whether marginal-only predictors can forecast oracle-gap severity across the taxonomy.”
- “Another next step is to determine whether structured surrogates for the interaction field can reduce failure in regimes with spatial or feature-level conflict.”
- “These directions require analysis tooling beyond the current paper’s evidence stack and are therefore left to future work.”
