# 12 Capstone Reproduction And Extension

## Topic

How to prove to yourself that you now understand the repo deeply.

## Why It Matters In This Repo

The end state of this course is not familiarity. It is the ability to explain, critique, reproduce, and extend the project from first principles.

## Capstone Goals

Reproduction:

- restate the canonical scientific question
- reproduce the taxonomy logic
- describe the pilot generation contract
- reproduce the semantic metric hierarchy
- explain the mechanistic oracle diagnostic
- map figures to claims and claims to evidence

Critique:

- identify which claims are strong, partial, or unsupported
- explain where proxy metrics can fail
- explain what evidence is still representative-only
- explain what a stronger grouped mechanistic stack would need

Extension:

- propose one new groupwise oracle aggregation analysis
- propose one new semantic metric or sanity check
- propose one future correction experiment while keeping it outside the current main claim

## Example Anchors

- Reproduction target:
  Recreate the reasoning behind the score decomposition in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex), then trace its operational echo in `poe_eps(...)` and `oracle_residual` in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py).
- Critique target:
  Use [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md) to argue why a visually appealing figure might still be only `partial` support.
- Extension target:
  Use [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md) as the design spec for a future `scripts/eval_interaction_gap_offline.py`, grounded in saved `trajectory_flat_poe.npy` states rather than fresh sampling.

## Suggested Mini-Projects

1. Write a five-page "independent understanding" memo that reconstructs the project without quoting the plans.
2. Build your own evidence map from [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) to scripts, metrics, and figure files.
3. Audit one group end-to-end:
   choose G1 through G6, read its representative pair, expected mechanism, semantic metrics, qualitative figure, and any oracle evidence.
4. Draft a proposal for `scripts/eval_interaction_gap_offline.py` based on [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md).

## Concrete Signs Of Final Mastery

- You can teach the project to another researcher without opening the repo.
- You can say which pieces are canonical, prototype-only, stale, appendix-only, or future work.
- You can reproduce the conceptual dependency graph from memory.
- You can defend why the current paper should be SDXL-first, theory-first, and diagnosis-first.
- You can propose extensions that respect the current evidence boundary instead of erasing it.
