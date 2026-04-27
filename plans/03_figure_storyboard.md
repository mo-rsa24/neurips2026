# Figure Storyboard

This document reorders the current figure inventory into a theory-first paper sequence. The order is pedagogical, not historical. It starts from the existing pipeline assets but does not preserve the current figure order when that order weakens the scientific narrative.

## Main Text Order

### Figure 1: Interaction-Field Schematic

- Purpose: introduce the exact story before any dataset-specific figure appears.
- Content: Bayes base term on one side, omitted interaction field `g_{12,t}` on the other, with the three abstract regimes beneath it and a visible refinement arrow into the six empirical groups.
- Asset source: hand-authored schematic; no renderer currently exists.
- Status: supported as a planned author figure.
- Paper role: anchors the formal framework section.

This figure should make the bridge explicit:

- top level: theory object `g_{12,t}`
- middle level: negligible / structured / complex interaction
- bottom level: G1 through G6 as empirical subclasses

The figure should visually answer “why six?” by showing that six groups are used to refine the broad structured-interaction middle regime into separate observable mechanisms.

### Figure 2: Six-Group Trajectory Overview

- Purpose: show that the semantic-vs-PoE discrepancy has visible latent-trajectory structure under shared noise.
- Preferred asset: `paper/figures/trajectory_3x2_sdxl.png`
- Renderer: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)
- Status: supported, pending manifest-aligned roster check.
- Paper role: first empirical figure after the theory.

### Figure 3: Representative Endpoints

- Purpose: make the trajectory differences legible at the image level for the same six representative pairs.
- Preferred asset: `paper/figures/representative_endpoints_3x2.png`
- Renderer: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)
- Status: supported.
- Paper role: closes the loop between latent geometry and decoded behavior.

### Figure 4: Seed Robustness Sheet

- Purpose: show that the group-level qualitative behaviors are not just single-seed anecdotes.
- Preferred asset: `paper/figures/representative_seed_sheet_poe.png`
- Renderer: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)
- Status: supported.
- Paper role: finishes the experimental design section before moving to metrics.

### Figure 5: Representative Joint-Probe Explainer

- Purpose: make `joint_correctness_score` legible before the reader sees groupwise summaries.
- Preferred asset: `paper/figures/joint_probe_explainer_mono_vs_poe.png`
- Renderer: [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py)
- Status: supported.
- Paper role: first output-level figure and explicit method-demo figure.

### Figure 6: Groupwise Joint-Probe Summary

- Purpose: summarize output-level semantic-vs-PoE failure across the taxonomy.
- Preferred asset: `paper/figures/joint_probe_grouped_bar.png`
- Renderer: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- Status: supported.
- Paper role: primary quantitative image-level comparison.

### Figure 7: Groupwise Semantic-Balance Summary

- Purpose: decompose semantic failure into joint coverage and dominance.
- Preferred asset: `paper/figures/plot_joint_balance_grouped_bar.png`
- Renderer: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- Status: supported.
- Paper role: bridge figure between joint probes and BLIP-VQA.

### Figure 8: BLIP-VQA Grouped Bar

- Purpose: retain marginal cue-presence information without letting it define success.
- Preferred asset: `paper/figures/blip_vqa_grouped_bar.png`
- Renderer: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- Status: supported.
- Paper role: supporting figure inside the same section as Figures 6 and 7.

### Figure 9: Representative Oracle-vs-PoE Diagnostic

- Purpose: bridge the theory and empirical sections by directly showing the oracle residual over time for one or a few representative cases.
- Preferred content:
  - one projected PoE-vs-oracle trajectory comparison
  - one oracle-residual timeline
  - one peak heatmap or peak-step indicator
- Asset source: [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py) outputs
- Status: supported for representative cases.
- Paper role: centerpiece of the mechanistic section.

### Figure 10: Groupwise Oracle Summary

- Purpose: show peak residual, onset step, and proxy-oracle alignment across groups if that aggregation is implemented.
- Asset source: new analysis derived from oracle prototype outputs.
- Status: partial.
- Paper role: optional main-text figure if the aggregation is implemented; otherwise appendix or omitted.

## Appendix Order

### Appendix Figure A1: SD-IPC Trajectory Variant

- Preferred asset: `paper/figures/trajectory_3x2_sdxl_sdipc.png`
- Role: qualitative appendix evidence for reachability.

### Appendix Figure A2: SD-IPC Endpoint Variant

- Preferred asset: `paper/figures/representative_endpoints_3x2_sdipc.png`
- Role: decoded-image appendix companion to A1.

### Appendix Figure A3: Reachability Distribution Plot

- Candidate assets: `plot_17_pstar_strip_groupwise.png`, `plot_20_ecdf_groupwise.png`, or similar.
- Role: only if the paper keeps a short appendix reachability subsection.
- Constraint: clearly secondary to the main theory-plus-diagnostics story.

## Figure Ordering Rules

- The first empirical figure must come after the formal interaction-field framing, not before it.
- Joint-probe figures must precede BLIP-VQA grouped summaries.
- Pair-specific semantic figures must explicitly say they are representative-pair-only.
- Groupwise semantic figures must explicitly say they are groupwise summaries.
- Oracle diagnostic figures must appear before any appendix reachability figures.
- Reachability figures must never interrupt the main semantic-vs-PoE argument.
- Correction-method figures do not belong in the main text under the current scope.
