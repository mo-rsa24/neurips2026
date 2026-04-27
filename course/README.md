# Repository Course

Executive summary: study this repo in layers, not file order. First learn diffusion composition and the interaction-field framing; then learn the six-group taxonomy and the SDXL 5-seed pilot design; then learn how the repo turns pilot outputs into semantic metrics, mechanistic diagnostics, figures, and paper claims; only after that should you study appendix-only reachability and prototype correction threads.

## Recommended Order

Read these files in sequence:

1. [00_overview.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/00_overview.md)
2. [01_prerequisites.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/01_prerequisites.md)
3. [02_diffusion_and_composition_basics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/02_diffusion_and_composition_basics.md)
4. [03_interaction_field_theory.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/03_interaction_field_theory.md)
5. [04_taxonomy_and_failure_regimes.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/04_taxonomy_and_failure_regimes.md)
6. [05_generation_pipeline_and_artifacts.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/05_generation_pipeline_and_artifacts.md)
7. [06_semantic_evaluation_and_metrics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/06_semantic_evaluation_and_metrics.md)
8. [07_mechanistic_diagnostics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/07_mechanistic_diagnostics.md)
9. [08_quantitative_bundle_and_figure_stack.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/08_quantitative_bundle_and_figure_stack.md)
10. [09_paper_narrative_and_claim_boundaries.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/09_paper_narrative_and_claim_boundaries.md)
11. [10_reproducibility_and_repo_operations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/10_reproducibility_and_repo_operations.md)
12. [11_failed_outdated_and_secondary_threads.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/11_failed_outdated_and_secondary_threads.md)
13. [12_capstone_reproduction_and_extension.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/12_capstone_reproduction_and_extension.md)

## Learning Path

The course is built around the repo's canonical scope in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md):

- main model family: SDXL
- current main evidence tier: 5-seed pilot
- taxonomy authority: [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)
- narrative mode: theory-first, diagnosis-first
- main-text exclusions: correction methods
- appendix-only or secondary: `p*` / SD-IPC reachability

That means the course is not a generic diffusion course and not a repository tour. It is a path to understanding one specific scientific program: why semantic prompting and PoE differ, how the repo operationalizes that difference, and what evidence is currently strong versus prototype-only.

## Concept Dependency Graph In Prose

Start with diffusion basics before reading the theory sections. You need to understand noisy latents, denoising schedules, score guidance, and what a conditional expert means before the PoE-vs-semantic distinction is meaningful.

Learn composition basics before the interaction-field theory. The core formal move in this repo is not "PoE is bad"; it is "PoE is the zero-interaction special case of a more general dependent-joint decomposition." That only lands if you already understand why one might try score addition in the first place.

Learn the interaction-field theory before the taxonomy. The three abstract regimes, and the non-identifiability of the joint from singleton marginals, explain why the repo needs an empirical taxonomy at all.

Learn the taxonomy before the experiments. [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py) is the experimental design object. It determines groups, representative pairs, colors, pilot counts, and how qualitative and quantitative results should be interpreted.

Learn the generation pipeline before the metrics. The semantics stack and the plotting stack only make sense once you know what assets the pilot writes: decoded images, trajectory flats, `grid_assets.json`, and pair/seed structure.

Learn semantic evaluation before mechanistic diagnostics. The repo's current strongest quantitative claims are output-level: joint correctness, CLIP semantic gap, semantic balance, and BLIP-VQA as support. Oracle diagnostics are important, but still partly prototype-local.

Learn quantitative bundling and plotting after both generation and metrics. The figures are not independent content; they compress outputs from [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py), semantic evaluation scripts, and prototype diagnostics into paper-facing evidence.

Learn paper narrative and claim boundaries after the full technical stack. This repo contains tensions: SDXL versus SD3.5 traces, pilot versus future final-run language, corrected versus superseded probe figures, and appendix-only reachability. You need the technical stack first so that claim demotions make sense.

Study outdated, conflicting, and prototype-only material near the end. Historical branches are useful once you know what is canonical, otherwise they create the wrong mental model.

## What Counts As Foundational Versus Repo-Specific

Foundational background from outside the repo:

- diffusion-model denoising and score guidance
- classifier-free guidance and conditional/unconditional prediction
- probabilistic factorization and conditional independence
- representation metrics such as cosine similarity and clustering
- experimental design basics: controls, seeds, pilot-versus-final evidence

Repo-specific core knowledge:

- interaction-field framing and the `g_{12,t}` decomposition
- the three abstract interaction regimes and their six-group empirical refinement
- the SDXL shared-noise 5-seed pilot
- the six-group taxonomy manifest and canonical representative pairs
- pair-type-aware joint probes
- CLIP semantic gap, semantic balance, variance, and basin metrics
- oracle-vs-PoE diagnostics as mechanistic evidence

Current experiment stack:

- pilot generation via [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py) and [slurm_scripts/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts)
- semantic scoring via [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py), [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py), and [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py)
- SDXL-native bundling via [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py)
- paper figures via [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py), [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py), and [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)

## Failed, Outdated, Conflicting, Or Demoted Threads

- SD3.5-centered [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py) for the main paper path
- 24-seed language in places that outruns current evidence
- legacy taxonomy aliases and subgroup remnants inside [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)
- old joint-probe plots superseded by corrected pair-type-aware versions
- latent-MSE-as-primary-semantic-evidence framing
- prototype-local correction work in [prototypes/tweedie_disagreement_sdxl/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/tweedie_disagreement_sdxl)

## Experimental Stack Map

Generation pipeline:
[scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py) and [slurm_scripts/run_pilot.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot.sh), [slurm_scripts/run_pilot_g6.sh](/home-mscluster/mmolefe/Playground/PhD/neurips2026/slurm_scripts/run_pilot_g6.sh)

Taxonomy design:
[scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)

Semantic evaluation:
[scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py), [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py), [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py), [scripts/eval_semantic_variance.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_semantic_variance.py), [scripts/eval_basin_entropy.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_basin_entropy.py)

Mechanistic diagnostics:
[prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py) and [plans/07_interaction_diagnostic_suite.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/07_interaction_diagnostic_suite.md)

Quantitative bundle construction:
[scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py) and [results/sdxl_pilot_bundle/metrics/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics)

Plotting and visualization:
[scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py), [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py), [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py), [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures)

Paper integration:
[plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md), [plans/02_section_evidence_map.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/02_section_evidence_map.md), [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md), [plans/04_analysis_gap_matrix.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/04_analysis_gap_matrix.md), [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md), [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)

## Suggested Schedule

Week 1:

- Lessons 00-03
- goal: understand the scientific question and the formal framing

Week 2:

- Lessons 04-05
- goal: understand the taxonomy, pilot design, and generated artifacts

Week 3:

- Lessons 06-08
- goal: understand metrics, diagnostics, bundle construction, and figure logic

Week 4:

- Lessons 09-12
- goal: understand claim boundaries, reproducibility, stale branches, and end-to-end reproduction

## If I Only Had 2 Weeks, What Should I Study First?

Prioritize these files:

1. [00_overview.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/00_overview.md)
2. [02_diffusion_and_composition_basics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/02_diffusion_and_composition_basics.md)
3. [03_interaction_field_theory.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/03_interaction_field_theory.md)
4. [04_taxonomy_and_failure_regimes.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/04_taxonomy_and_failure_regimes.md)
5. [05_generation_pipeline_and_artifacts.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/05_generation_pipeline_and_artifacts.md)
6. [06_semantic_evaluation_and_metrics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/06_semantic_evaluation_and_metrics.md)
7. [07_mechanistic_diagnostics.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/07_mechanistic_diagnostics.md)
8. [09_paper_narrative_and_claim_boundaries.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/09_paper_narrative_and_claim_boundaries.md)

If time remains, add [08_quantitative_bundle_and_figure_stack.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/08_quantitative_bundle_and_figure_stack.md) and [11_failed_outdated_and_secondary_threads.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/11_failed_outdated_and_secondary_threads.md). That combination gives you the highest-leverage understanding of the repo's real scientific core without getting lost in historical branches.
