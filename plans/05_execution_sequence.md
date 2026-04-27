# Execution Sequence

This is the ordered roadmap for moving from planning into implementation. The sequence is designed to preserve the theory-first SDXL scope and to prevent the paper rewrite from outrunning the actual evidence stack.

## Phase 1: Canonicalization

1. Audit all paper-facing docs against [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md).
2. Remove or rewrite any paper language that assumes 24-seed final-run evidence already exists.
3. Reconcile representative-pair usage with [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py), especially the canonical hard-collision G6 roster.
4. Remove SD3.5 quantitative-gap claims from the main-paper path.

Exit criterion:

- One canonical scope document governs model family, taxonomy, representative pairs, seed count, and appendix boundaries.

## Phase 2: Paper Skeleton Rewrite

1. Rewrite the title, abstract, and introduction around the interaction-field thesis from [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md).
2. Replace the current problem setup with the exact dependent-joint factorization, score decomposition, energy form, and identifiability boundary.
3. Add the three interaction regimes as theory-level framing, while keeping the six-group taxonomy empirical.
4. Demote reachability to the appendix section order defined in [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md).

Exit criterion:

- The TeX section order matches the theory-first narrative, even before any new figures are added.

## Phase 3: Main-Text Figure Alignment

1. Confirm that the qualitative SDXL figures use the canonical representative roster.
2. Keep or rerender:
   - `trajectory_3x2_sdxl.png`
   - `representative_endpoints_3x2.png`
   - `representative_seed_sheet_poe.png`
3. Replace the hybrid semantic panel with a paired Monolithic-vs-PoE probe explainer for one representative pair.
4. Keep `joint_probe_grouped_bar.png` as the primary taxonomy-level semantic result.
5. Add `plot_joint_balance_grouped_bar.png` as the semantic decomposition figure for joint coverage and dominance.
6. Keep BLIP-VQA figures only as supportive marginal evidence in the same section.
7. Add one hand-authored interaction-field schematic.

Exit criterion:

- The main-text figures follow the order in [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md) and match the scope audit in [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md).

## Phase 4: Mechanistic Section Build-Out

1. Promote the oracle-vs-PoE prototype outputs into a paper-facing representative diagnostic figure.
2. Decide whether the mechanistic section stays representative-case only or receives a new grouped aggregation implementation.
3. If grouped aggregation is implemented, add a paper-facing oracle summary figure with:
   - peak residual by group
   - onset step by group
   - proxy-oracle alignment summary
4. If grouped aggregation is not implemented, explicitly bound the section to representative-case diagnostics.

Exit criterion:

- The mechanistic section contains no broader claim than the implemented oracle evidence supports.

## Phase 5: Appendix Assembly

1. Move `p*` / SD-IPC reachability figures and discussion into the appendix.
2. Keep appendix text short and clearly secondary.
3. Remove any correction-method comparison from the main text.
4. If correction prototypes are mentioned at all, describe them only as future work or isolated prototype evidence.

Exit criterion:

- The main text can stand on its own without reachability or correction-method evidence.

## Phase 6: Final Validation

1. Check every claim in the rewritten TeX against [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md).
2. Check every figure and metric against [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md).
3. Verify that all model-family statements say SDXL in the main text.
4. Verify that all seed-count statements are pilot-first unless explicitly marked as future final-run work.
5. Verify that G6 representative-pair language matches the manifest and uses the canonical hard-collision representative.
6. Verify that reachability is clearly appendix-only.
7. Verify that no correction-method benchmarking claim appears in the main text.

Exit criterion:

- Every main-text claim is defensible with the current SDXL pilot evidence stack alone.
