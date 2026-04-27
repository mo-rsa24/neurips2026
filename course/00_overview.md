# 00 Overview

## Topic

What this repository is actually trying to do.

## Why It Matters In This Repo

This repo is easy to misread as "a bunch of diffusion experiments." The canonical plan says otherwise: the main project is an SDXL-first, theory-first, diagnosis-first study of why semantic joint prompting and score-level PoE differ, and how that gap varies across a six-group interaction taxonomy.

If you miss that framing, you will misclassify major parts of the repo:

- the taxonomy will look like a dataset rather than a measurement design
- the figures will look like ad hoc visualization rather than claim-bearing evidence
- the oracle and Tweedie folders will look equally central even though they are not
- pilot outputs will look incomplete rather than intentionally bounded evidence

## Key Files To Read

- [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)
- [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md)
- [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md)
- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)
- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)

## Key Concepts To Learn

- semantic prompting versus logical score composition
- Bayes base term versus omitted interaction structure
- pilot-first evidence discipline
- taxonomy as empirical refinement of theory
- difference between main-text claims, appendix evidence, and future work

## Example Anchors

- Semantic prompting versus logical score composition:
  In [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex), the semantic route is the joint condition `s_t(x_t \mid c_1, c_2)`, while the logical route is approximated by `s_t(x_t \mid c_1) + s_t(x_t \mid c_2) - s_t(x_t)`. In code, the PoE-style construction appears as `eps_a + eps_b - eps_uncond` in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py).
- Bayes base term versus omitted interaction structure:
  Equation `s_t(x_t \mid c_1, c_2) = s_t(x_t \mid c_1) + s_t(x_t \mid c_2) - s_t(x_t) + g_{12,t}(x_t)` in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) is the backbone of the whole repo. The oracle prototype uses `oracle_residual = eps_joint - eps_poe` as an operational proxy for the missing `g_{12,t}`.
- Pilot-first evidence discipline:
  The 5-seed, 60-pair, 300-record scope is stated in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md) and is reflected in bundle outputs like [results/sdxl_pilot_bundle/metrics/run_config.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/run_config.json).
- Taxonomy as empirical refinement of theory:
  The three abstract regimes in the paper are refined into six empirical groups in [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py). The representative pairs there feed directly into figure renderers like [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py).
- Main text versus appendix versus future work:
  [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md) labels items as `supported`, `partial`, or `missing`. That is the practical rulebook for deciding whether a figure belongs in the main text, appendix, or nowhere yet.

## Concept Map

The repo has one central question: when do singleton experts suffice for composition, and when does dependent interaction matter?

The theory answers that at the level of score decomposition.

The taxonomy answers that at the level of observable failure mechanisms.

The pilot generation stack creates controlled shared-noise comparisons.

The metric stack measures output-level and mechanistic consequences.

The figure stack compresses those measurements into paper-facing evidence.

The plan documents decide which of those pieces are currently strong enough to support claims.

## Suggested Exercises

1. Read the "Canonical Defaults," "Allowed Main-Text Claims," and "Forbidden Or Demoted Claims" sections in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md). Rewrite them in your own words without looking.
2. In [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex), identify which sections are about theory, which are about experiment design, and which are about claim-bounding.
3. Write a one-paragraph answer to: "Why is this not mainly a correction-method paper?"

## Signs Of Mastery

- You can explain the repo in one sentence without mentioning implementation details first.
- You can name the canonical model family, evidence tier, taxonomy source, and appendix boundary from memory.
- You can tell which folders are core to the current paper story and which are secondary.
