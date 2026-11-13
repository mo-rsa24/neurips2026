# Canonical Scope And Repo Truth

This document freezes the authoritative choices for the paper rewrite and makes current repo discrepancies explicit. Nothing in the paper plan should silently contradict this file.

## Canonical Defaults

| Decision | Canonical choice | Why |
| --- | --- | --- |
| Main model family | SDXL | The qualitative pipeline, output probes, and oracle prototype already live on SDXL. |
| Evidence tier | Local 6 groups × 3 pairs × 3 seeds = 54 records pilot first; cluster 5-seed × 10-pair × 6-group scope preserved at git tag `cluster-pilot-5seeds-baseline` | The repo has a pilot-ready SDXL story now; the local 6×3×3 tier is the current working evidence under `$NEURIPS_ROOT/experiments/pilot_6x3x3`, and the paper must not speak as if the broader 24-seed final run already exists. |
| Canonical taxonomy source | `scripts/taxonomy_manifest.py` | This is the most explicit and machine-readable taxonomy definition in the repo. |
| Paper mode | Theory-first, diagnosis-first | The strongest differentiator is the formal interaction-field framing, not a broad methods benchmark. |
| Main-text correction methods | Excluded | Current correction code is prototype-local and not yet aggregated into paper-grade evidence. |
| Reachability (`p*` / SD-IPC) | Appendix / secondary evidence only | It is useful, but it is not the core contribution and currently pulls the story away from the main thesis. |
| Main claim | Semantic prompting and PoE share the same Bayes base term; semantic prompting implicitly supplies the interaction field that raw PoE omits. | This is the careful, mathematically defensible formulation. |

## Repo Truths To Preserve

### SDXL Pilot Scope

[FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) declares two pilot tiers:

Local pilot (current default):

- 3 seeds (`42 1 2`)
- 3 pairs per group (top 3 ranked from the manifest, representative pair guaranteed)
- 6 groups
- 54 pair-seed records total
- Manifest: `manifests/sdxl_paper_roster_pilot_6x3x3.json`
- Launcher: `scripts/run_pilot_local.sh`
- Output root: `$NEURIPS_ROOT/experiments/pilot_6x3x3`

Cluster pilot (preserved at git tag `cluster-pilot-5seeds-baseline`):

- 5 seeds
- 10 pairs per group
- 6 groups
- 300 pair-seed records total

The local 6×3×3 tier is the current main-paper evidence tier. Any paper text that speaks in terms of 24 seeds, the broader 5-seed cluster pilot, or the 60-pair final-run target must be treated as forward-looking or outdated until that run actually exists.

### Canonical Six-Group Taxonomy

[scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py) defines the canonical group structure, labels, colors, and representative pairs. The representative pairs to use in the rewritten paper plan are:

| Group | Canonical representative pair |
| --- | --- |
| G1 Co-occurrence | `a butterfly` × `a flower meadow` |
| G2 Factorization | `a dog` × `oil painting style` |
| G3 Object-Scene | `a picnic table` × `a snowstorm` |
| G4 Dual-Object | `a typewriter` × `a cactus` |
| G5 Prior Entanglement | `fluffy` × `a stone` |
| G6 Coherent Collision | `a cat` × `a dog` |

These should be treated as canonical unless and until the manifest is deliberately changed.

### Current Supported SDXL Analysis Stack

The repo already supports:

- qualitative SDXL trajectory and endpoint figures via [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py)
- BLIP-VQA image scoring via [scripts/eval_blip_vqa.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_blip_vqa.py)
- pair-type-aware joint probes via [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py)
- paper-facing semantic figures via [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py) and grouped semantic summaries via [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py)
- pair-specific hybrid probe figures for appendix/debug use via [scripts/render_group_probe_endpoint_hybrid.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_group_probe_endpoint_hybrid.py)
- oracle-vs-PoE prototype diagnostics via [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py)

The repo does not yet support a fully aggregated, paper-grade correction-method benchmark or a unified SDXL replacement for the current SD3.5 gap-analysis stack.

## Explicit Conflict Reconciliation

### Conflict 1: Local 6×3×3 Pilot vs 5-Seed Cluster Pilot vs 24-Seed Paper Language

Current state:

- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md) now declares the local 6 groups × 3 pairs × 3 seeds pilot as the current evidence tier.
- The 5-seed × 10-pair cluster pilot is preserved at git tag `cluster-pilot-5seeds-baseline` and remains the cluster target.
- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) repeatedly describes a 24-seed study.

Resolution:

- Main-text paper language must describe the current local-pilot evidence truthfully (54 records).
- Any 5-seed cluster framing is demoted to "cluster-tier extension" language until that run exists in the working evidence stack.
- Any 24-seed framing is demoted to "final-run extension" language until that run exists.
- No section should imply that 5-seed × 10-pair or 24-seed evidence is already available.

### Conflict 2: Historical G6 Roster Drift

Current state:

- Older roster artifacts and screening manifests preserved a more semantically compatible G6 list containing pairs such as `a fox` × `a wolf`.
- The paper-facing pilot root and operational G6 launcher use the harder collision roster with pairs such as `a_cat__x__a_dog`, `a_cat__x__a_horse`, and `a_lion__x__a_horse`.
- Existing prototype assets under `experiments/prototypes/` also include `a_cat__x__a_dog` diagnostics.

Resolution:

- The hard-collision roster wins.
- G6 is defined by destructive coherent collision, where PoE often forces one concept to dominate or produces an implausible hybrid.
- `a cat` × `a dog` is the canonical G6 representative because it is visually legible and exhibits the intended failure mode.
- Pairs like `a fox` × `a wolf` are scientifically useful nearby-concept baselines, but they are too compositionally compatible to serve as the canonical G6 representative for this paper.

### Conflict 3: SDXL Main Story vs SD3.5 Quantitative Gap Run

Current state:

- The qualitative SDXL pipeline and oracle diagnostics are SDXL-based.
- [scripts/measure_composability_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/measure_composability_gap.py) currently drives the heavier quantitative gap run in an SD3.5-centered workflow.

Resolution:

- The rewritten main paper uses SDXL only.
- SD3.5 quantitative assets are not part of the main-paper evidentiary backbone.
- Any claim that depends on the SD3.5 run must be removed from the main text or demoted to appendix/future work.

### Conflict 4: Reachability Weight In The Current Draft

Current state:

- The current TeX draft devotes major space to `p*` / SD-IPC reachability.
- The stated scientific contribution is about the equivalence between PoE and semantic composition at the Bayes base term, plus characterization of PoE failure.

Resolution:

- Reachability stays in the appendix or as clearly secondary evidence.
- It must not define the paper’s central narrative order or title-level contribution.

## Allowed Main-Text Claims

- Raw PoE is the `g_{12,t}=0` special case of the exact dependent-joint factorization.
- Conditional independence given `x_t` implies zero interaction score contribution.
- Singleton marginals do not identify the dependent joint in general.
- The theory yields three abstract interaction regimes: negligible, structured, and complex interaction.
- The six-group taxonomy is an empirical refinement of those three abstract regimes into distinct observable failure mechanisms, not a theorem-generated partition.
- The six-group taxonomy is used to study where the semantic-vs-PoE gap is small, structured in different ways, or severe.
- Output-level failures should be judged primarily by pair-aware joint correctness, not by marginal cue presence alone.
- Oracle-vs-PoE diagnostics provide mechanistic evidence that the missing interaction field is not uniformly negligible.

## Forbidden Or Demoted Claims

- Any claim that broad correction methods are already validated across the taxonomy.
- Any claim that the current repo already supports universal interaction estimation from marginals alone.
- Any claim that 24-seed full-study evidence already exists.
- Any claim that SD3.5 quantitative runs and SDXL qualitative/oracle runs form one already unified evidence stack.
- Any theorem-strength mapping from the three interaction regimes directly onto the six empirical groups.

## Validation Rules

- Every seed count in the paper plan must agree with this file.
- Every representative pair list in the paper plan must agree with the manifest defaults recorded here.
- Every mention of reachability must be clearly secondary.
- Every mention of correction methods must be either excluded from the main text or explicitly labeled future work / appendix material.

## Theory-To-Taxonomy Bridge

The paper must state the relationship between the theory and the taxonomy in the following order.

1. The formal framework introduces the hidden object of interest: the interaction field `g_{12,t}`.
2. The formal framework suggests three abstract regimes:
   - negligible interaction
   - structured interaction
   - complex interaction
3. Those three regimes are too coarse for empirical analysis because the middle regime, structured interaction, contains several visibly different and scientifically different failure mechanisms.
4. The six-group taxonomy is therefore a measurement design that refines the abstract regimes into distinct observable subclasses.

The paper should be explicit that the taxonomy is justified by mechanism separation, not by a claim that the mathematics uniquely implies six groups.

## Why Six?

The paper should answer “why six?” directly.

- Two groups would collapse the story into easy versus hard and lose mechanism.
- Three groups would mirror the abstract theory, but would turn structured interaction into one broad bucket.
- Six groups are the smallest practical refinement in the current study that separates the main distinct empirical manifestations of interaction:
  - supported co-occurrence
  - feature-space factorization
  - role allocation under strain
  - unsupported dual-object staging
  - prior hijack / entanglement
  - same-slot collision

This justification should appear in the experimental design section or in the transition from the formal framework to the taxonomy.

## Dominant-Mechanism Mapping

This mapping is the intended narrative bridge. It is a dominant-mechanism interpretation, not a theorem.

| Theory-level regime | Taxonomy groups | Why they are separated empirically |
| --- | --- | --- |
| Negligible interaction | G1 Co-occurrence, G2 Factorization | Both are expected to exhibit small interaction fields, but for different reasons: supported joint modes in G1 and approximate feature orthogonality in G2. |
| Structured interaction | G3 Object-Scene, G4 Dual-Object, G5 Prior Entanglement | All require nonzero interaction structure, but the missing structure differs: role allocation in G3, unsupported staging in G4, and prior hijack in G5. |
| Complex interaction | G6 Coherent Collision | The dominant issue is same-slot or same-identity competition, where joint-free recovery is least plausible. |

The rewritten paper should include this bridge in prose or table form so a reviewer can move in either direction:

- from the math to the taxonomy: abstract regime to observable subclass
- from the taxonomy to the math: empirical failure type to expected interaction complexity
