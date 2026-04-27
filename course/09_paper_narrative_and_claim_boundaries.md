# 09 Paper Narrative And Claim Boundaries

## Topic

How the repo turns technical results into paper-safe claims without overreaching.

## Why It Matters In This Repo

This repo is full of plausible but unsafe claims. The planning documents exist to stop the paper from outrunning the evidence. Learning those boundaries is part of understanding the project.

## Key Files To Read

- [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)
- [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md)
- [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md)
- [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md)
- [plans/05_execution_sequence.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/05_execution_sequence.md)
- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)

## The Repo's Main Claim Envelope

Allowed:

- PoE is the zero-interaction special case.
- singleton marginals do not identify the joint
- the six-group taxonomy is an empirical refinement for mechanism separation
- semantic and PoE gaps are structured across the taxonomy
- pair-aware joint correctness is better than marginal presence for output-level diagnosis
- oracle diagnostics show the omitted interaction term is not uniformly negligible

Forbidden or demoted:

- universal interaction recovery from marginals alone
- fully validated correction benchmarking
- treating 24-seed evidence as already available
- merging SD3.5 quantitative infrastructure into the main SDXL story
- letting reachability dominate the paper

## Example Anchors

- Paper-safe theory claim:
  "PoE is the zero-interaction special case" is explicitly stated in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) and justified by the score decomposition equation.
- Paper-safe empirical claim:
  "Pair-aware joint correctness is the main output-level diagnostic" is enforced by [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md), which places joint probes ahead of BLIP-VQA.
- Bounded mechanistic claim:
  Oracle diagnostics are allowed as evidence that interaction is not uniformly negligible, but [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md) marks taxonomy-wide aggregation as only partial.
- Forbidden claim example:
  [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md) forbids claiming that 24-seed full-study evidence already exists.
- Demoted infrastructure example:
  [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py) still exists, but the main-paper bundle is built by [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py), which is the SDXL-native route.

## Why This Module Matters Pedagogically

A deep understanding of the repo includes learning how to say "this result is not yet supported." That is as important as knowing how a metric is computed.

## Suggested Exercises

1. Compare [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md) with [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex). Identify places where the TeX still carries older framing or stronger language.
2. For each section listed in [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md), write one sentence stating the claim and one sentence stating the evidence boundary.
3. Write your own "do not overclaim" checklist for this repo.

## Signs Of Mastery

- You can audit a claim against available evidence.
- You can explain why pilot-first wording is scientifically necessary here.
- You can separate formal results, empirical refinements, prototype evidence, and future work.
