# Plans

This directory is the implementation-grade planning suite for rewriting the paper around a theory-first SDXL narrative.

## Purpose

The planning suite fixes the paper backbone before any large rewrite of [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex). The central choice is to treat semantic joint prompting and PoE as sharing the same Bayes base term, with PoE failing when the interaction field `g_{12,t}` is omitted.

The suite also freezes the current paper scope:

- Main-paper backbone: SDXL only.
- Evidence tier: current 5-seed pilot first.
- Canonical taxonomy source: [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py).
- Main contribution: formalization plus failure characterization.
- Secondary evidence only: `p*` / SD-IPC reachability.
- Out of scope for main text: broad correction-method comparisons.

## Reading Order

1. [00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)
2. [01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md)
3. [02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md)
4. [03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md)
5. [04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md)
6. [05_execution_sequence.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/05_execution_sequence.md)
7. [06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md)

## Paper Spine

The intended paper order is:

1. Introduction: composition failure is interaction omission.
2. Formal framework: exact dependent-joint factorization, score decomposition, energy form, and identifiability limit.
3. Interaction regimes: negligible, structured, and complex interaction.
4. Experimental design: SDXL shared-noise pilot on the six-group taxonomy.
5. Output-level failure characterization: joint probe first, BLIP-VQA second.
6. Mechanistic failure characterization: oracle-vs-PoE diagnostics as the bridge from theory to evidence.
7. Discussion: what the current pilot supports, and what remains future work.
8. Appendix: reachability and other secondary evidence.

## How To Use These Docs

- Use `00` as the source of truth for any scope, seed-count, model-family, or taxonomy question.
- Use `01` to rewrite the abstract, introduction, section headings, and claim language.
- Use `02` to make sure every section has one primary claim and one bounded evidence path.
- Use `03` to reorder figures away from the current pipeline order and toward a theory-first narrative.
- Use `04` before making any claim that depends on a metric, figure, or prototype output.
- Use `05` as the execution checklist when moving from planning into paper edits or analysis work.
- Use `06` when deciding which plots should carry the main paper claims, which existing scripts already support them, and which additions would most strengthen the theory-to-evidence bridge.
