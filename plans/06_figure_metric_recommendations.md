# Figure And Metric Recommendations

This document turns the current scientific narrative into a concrete paper-facing figure and metric plan. It is designed to answer four questions:

1. Which metrics best match the interaction-field story?
2. Which visualizations should carry the main claims?
3. Which existing scripts already support those figures?
4. What needs to be added to the codebase before stronger claims are made?

The central recommendation is:

- treat latent MDS as a **shared-noise path-geometry illustration**
- treat direct PoE-vs-monolithic divergence as the **main mechanistic metric**
- treat pair-type-aware joint probes as the **main semantic/output-level metric**
- treat groupwise noise-floor-normalized distributional plots as the **main regime-level quantitative evidence**

## Division Of Labor

The figure suite should make a clean division of labor across evidence types.

- Latent trajectory geometry answers: **when and how PoE departs from semantic composition**.
- Semantic probes and semantic feature-space views answer: **whether the decoded outputs are actually semantically equivalent**.
- Groupwise distributional summaries answer: **whether the semantic-vs-PoE gap follows the expected six-group taxonomy ordering at scale**.

This division is important because no single figure should be asked to do all three jobs at once.

## Principles

### Principle 1: Separate path geometry from semantic correctness

The MDS figures from [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) should not be used to argue that semantically equivalent outputs must co-locate. They are projections of denoising trajectories in latent space under shared noise, so they reflect path variation as well as endpoint similarity.

In the paper, MDS should be described explicitly as a **shared-noise path-geometry visualization**, not as a semantic-equivalence test.

Use them to show:

- early or persistent shared-noise trajectory divergence
- whether conditions appear to separate into different latent basins
- how representative pairs differ qualitatively across the six groups

Do not use them to show:

- semantic identity
- semantic equivalence
- successful composition by endpoint co-location alone

### Principle 2: Make PoE-vs-monolithic divergence explicit

The main mechanistic quantity should be the semantic-vs-PoE gap itself, not only indirect presentation figures. In the current stack, the most natural quantity is the per-step distance from the logical anchor:

\[
\Delta_t^{\mathrm{PoE}\leftrightarrow\mathrm{mono}} \equiv d_t^{\mathrm{mono}}
\]

when PoE is the active logical anchor. This is already the quantity summarized by the trajectory-distance stack.

### Principle 3: Use pair-aware semantics, not only marginal cue presence

BLIP-VQA is useful but secondary. The paper’s main output-level semantic metric should be the pair-type-aware joint probe, because it better captures:

- distinct co-instantiation
- anti-collapse behavior
- factor preservation
- failure to realize the joint correctly

### Principle 4: Use the six groups to separate failure mechanisms, not just difficulty

The figures should make visible that:

- G1 and G2 are both low-interaction regimes, but for different reasons
- G3, G4, and G5 are all structured-interaction regimes, but with different failure mechanisms
- G6 is the clearest complex-interaction regime

## ⚠️ Critical Update (2026-04-20): Latent MSE Metrics Are Unreliable

**Finding:** The within-PoE noise floor (seed-to-seed MSE for the same pair, same condition) exceeds the mono-PoE gap for **every group** (SNR < 1: G1=0.37, G2=0.38, G3=0.43, G4=0.54, G5=0.57, G6=0.49). Normalising by the noise floor does not help — the floor is inflated by PoE’s own instability in hard groups. Furthermore, G6 has *lower* latent MSE than G4/G5, inverting the expected semantic ordering. Direct inspection confirms this: two semantically completely different failure modes (concept dominance vs chimera) can produce nearly identical latent MSE because shared texture and background statistics dominate the pixel-level distance.

**Consequence for metric tiers:**

| Metric | Previous status | Updated status | Reason |
| --- | --- | --- | --- |
| `d_T_mono` terminal latent MSE | Tier A | **Demoted — not reliable for group ordering** | SNR < 1 for all groups; inverts G4/G5/G6 ordering |
| ECDF of terminal distances by group (plot_20) | Tier A | **Demoted — drop from main text** | ECDF of noise-dominated values adds no semantic ordering |
| Jeffrey’s divergence heatmap (plot_21) | Tier A | **Demoted — drop from main text** | Measures latent distribution separation, not semantic ordering |
| plot_06 stacked temporal bar | Figure R5 | **Demoted to appendix or dropped** | Sub-noise-floor; cannot support semantic ordering claim |
| plot_11 noise floor | Figure R7 | **Keep but reframe** | Correctly *motivates* move to image-space; caption: "latent MSE is noise-dominated (SNR < 1 for all groups), confirming semantic gap characterisation requires image-space evaluation" |
| CLIP semantic gap `1 − cos(mono, PoE)` | Tier C | **Promoted to Tier A** | Image-space; directly encodes semantic divergence between methods; rises with interaction complexity; fair across all group types |
| CLIP solo coverage `(sim_c1 + sim_c2) / 2` | missing | **New Tier A** | Group-agnostic; works for style (G2), entanglement (G5), collision (G6) |
| Pair-type-aware joint probe score | Tier A | **Tier A — now with correct pair types** | Re-run with G2=factorized, G3–G5=overlap, G6=collision; multi-seed |

## Recommended Metrics

### Tier A: Main paper metrics (updated)

| Metric | What it means | Current support | Notes |
| --- | --- | --- | --- |
| CLIP semantic gap: `1 − cos(mono_decoded, PoE_decoded)` | How semantically different the two methods’ outputs are — operationalises ‖g_{12,t}‖ in image space | **supported** — `results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json`, plot via `--plot clip_semantic_gap` | Primary groupwise semantic evidence. Expected to rise G1→G6. |
| CLIP solo coverage: `(sim_c1 + sim_c2) / 2` | How well a composed output preserves both individual concepts | **supported** — same JSON file and plot | Fair across all group types. PoE expected to drop in G4/G5/G6. |
| Pair-type-aware joint probe score (corrected) | Output-level joint correctness with group-appropriate probes | **supported** — re-run `eval_joint_probes.py`, plot via `--plot joint_probes_corrected` | G2: factorized probes. G6: collision probes (dominance_failure, hybrid_object). |
| Within-anchor / within-AND noise floor | Motivates move to image-space metrics by showing latent MSE is noise-dominated | supported | Keep as methodology figure (plot_11), not main semantic evidence. |
| BLIP-VQA concept presence | Marginal cue presence | supported | Secondary only — cannot distinguish chimera from correct co-occurrence. |

### Tier B: Supporting mechanistic evidence

| Metric | What it would add | Current support | What needs to be added |
| --- | --- | --- | --- |
| `d_t_mono` latent trajectory curves (plot_direct_gap_curves) | When PoE diverges from semantic joint during denoising | partial | Valid as path-geometry figure; caption must note sub-noise-floor limitation |
| Groupwise oracle residual peak / onset | Direct empirical estimate of ‖g_{12,t}‖ in score space | partial | Oracle prototype outputs; requires groupwise aggregation |
| Regime summary heatmap | Single-panel synopsis combining CLIP gap, probe scores, oracle | partial | New renderer combining updated Tier A metrics |

### Tier C: Optional semantic geometry additions

These can help presentation but are not needed for the main claim.

| Metric / embedding | Use | Current support | What needs to be added |
| --- | --- | --- | --- |
| CLIP endpoint embedding map | 2D view of semantic endpoint similarity rather than latent path similarity | missing | Endpoint image embedding extraction plus PCA / UMAP / t-SNE rendering. |
| DINOv2 endpoint embedding map | Robustness-check semantic endpoint geometry | missing | Endpoint image embedding extraction plus PCA / UMAP / t-SNE rendering with a DINOv2 backbone. |
| Milestone-step CLIP trajectory snapshots | Semantic evolution at a few decoded steps | missing | Decoding milestone latents and embedding them. |

Recommendation:

- Use CLIP first if one semantic 2D endpoint map is added.
- Use DINOv2 only as an optional robustness check.
- Keep these endpoint-only. Do not let semantic endpoint maps replace latent trajectory analysis.

## Recommended Main-Text Figure Set

This is the recommended paper-facing figure suite under the current narrative.

### Figure R1: Interaction-field bridge schematic

- Role: define the formal object and visually connect `g_{12,t}` to the three abstract regimes and six empirical groups.
- Main claim: the taxonomy is a refinement of the theory, not an arbitrary list of examples.
- Existing support: none needed; author-drawn.
- Status: supported as a hand-authored figure.

### Figure R2: Six-group representative trajectory geometry

- Asset: `trajectory_3x2_sdxl.png`
- Script: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) with `--mode figure1`
- Main claim: under shared noise, the semantic and logical branches can follow visibly different latent paths across taxonomy groups.
- Important caption rule: say explicitly that this is a path-geometry figure, not a semantic embedding.
- Status: supported

### Figure R3: Six-group representative decoded endpoints

- Asset: `representative_endpoints_3x2.png`
- Script: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) with `--mode figure1_endpoints`
- Main claim: the taxonomy corresponds to visibly different output-level failure patterns.
- Status: supported

### Figure R4: Seed robustness sheet

- Asset: `representative_seed_sheet_poe.png`
- Script: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) with `--mode figure_seed_sheet`
- Main claim: representative group-level behaviors are not single-seed anecdotes.
- Status: supported

### Figure R5: CLIP Semantic Gap Between Methods (PRIMARY — replaces plot_06 as main groupwise evidence)

- Asset: `plot_clip_semantic_gap_groupwise.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot clip_semantic_gap --taxonomy-view groupwise`
- Data: `results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json` (generated by `scripts/eval_clip_semantic_gap.py`)
- Main claim: as interaction-field complexity grows (G1→G6), the semantic gap between PoE and monolithic outputs in image space grows; this operationalises ‖g_{12,t}‖.
- Left panel: `1 − CLIP_cos(mono, PoE)` per group — monotonically expected to rise G1→G6.
- Right panel: CLIP solo coverage `(sim_c1 + sim_c2)/2` per group per condition — PoE expected to drop in G4/G5/G6.
- Status: **supported** (2026-04-20)
- Note: group-agnostic metric — same formula applies to G2 style+content and G6 identity collision.

### Figure R5b (formerly R5): Groupwise temporal divergence — DEMOTED

- Asset: `plot_06_stacked_bar_groupwise.png`
- Status: **demoted — cannot support semantic group ordering claim** (SNR < 1 for all groups; G6 latent MSE lower than G4/G5 despite being semantically hardest).
- Retain in appendix only as path-geometry illustration. Caption must read: "Latent-space MSE trajectories are below the within-PoE stochastic noise floor for all groups; they are shown here as path-geometry context only, not as semantic evidence."

### Figure R6: Groupwise direct divergence-over-time curves — PATH GEOMETRY ONLY

- Preferred content: mean `d_t_mono` over step with confidence band.
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot direct_gap_curves`
- Status: supported as path-geometry figure. Caption must note the sub-noise-floor limitation.
- Do NOT use to argue semantic ordering.

### Figure R7: Groupwise noise-floor validation — REFRAMED

- Asset: `plot_11_within_and_noise_floor_groupwise.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot 11 --taxonomy-view groupwise`
- Previous claim: "observed terminal gaps exceed the within-anchor noise floor."
- Updated claim: **"The latent MSE gap is dominated by stochastic variation (SNR < 1 for all groups), confirming that semantic gap characterisation requires image-space evaluation."**
- Status: keep; reframed as methodology-motivation figure, not main evidence.

### Figure R8: Representative paired probe explainer

- Asset: `joint_probe_explainer_mono_vs_poe.png`
- Script: [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py) with `--conditions monolithic poe`
- Main claim: the reader can see exactly how pair-type-aware probe questions roll up into the semantic interpretation used in the paper.
- Status: supported
- Usage rule: representative pair only; title and caption must say so explicitly.

### Figure R9: Groupwise joint-probe summary — CORRECTED (PRIMARY)

- Asset: `plot_joint_probe_corrected_groupwise.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot joint_probes_corrected`
- Data: re-run `scripts/eval_joint_probes.py` against full pilot to fix pair_type bug (previously all groups used `object_object`; now G2=factorized, G3–G5=overlap, G6=collision).
- Main claim: pair-type-aware joint correctness is the primary output-level signal of PoE success or failure; G6 collision probes (dominance_failure, hybrid_object) directly detect the failure mode.
- Status: **supported after re-run** (2026-04-20)

### Figure R9b (formerly R9): Old joint-probe summary — SUPERSEDED

- Asset: `joint_probe_grouped_bar.png` (generated from buggy `object_object`-for-all data)
- Status: **superseded** — use `plot_joint_probe_corrected_groupwise.png` instead.

### Figure R10: Groupwise semantic-balance summary

- Asset: `plot_joint_balance_grouped_bar.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot joint_balance`
- Main claim: semantic failure can be decomposed into low joint coverage and high dominance.
- Status: supported

### Figure R11: BLIP-VQA grouped summary

- Asset: `blip_vqa_grouped_bar.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot blip_vqa`
- Main claim: marginal cue presence can stay high even when joint composition fails.
- Status: supported
- Usage rule: supporting evidence only

### Figure R12: Groupwise ECDF of terminal distances

- Asset: `plot_20_ecdf_groupwise.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot 20 --taxonomy-view groupwise`
- Main claim: taxonomy groups differ not only in mean gap but in full terminal-distance distribution relative to the noise floor.
- Status: supported

### Figure R13: Groupwise Jeffrey’s divergence heatmap

- Asset: `plot_21_jeffreys_heatmap_groupwise.png`
- Script: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot 21 --taxonomy-view groupwise`
- Main claim: the conditions separate differently by group at the full-distribution level.
- Status: supported

### Figure R14: Representative oracle-vs-PoE mechanistic panel

- Preferred content:
  - one projected PoE vs oracle trajectory comparison
  - one oracle residual timeline
  - one peak residual heatmap or peak-step indicator
- Script source: [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py)
- Main claim: the omitted interaction term is visibly non-negligible in representative failure cases.
- Status: supported for representative cases

### Figure R15: Groupwise oracle summary

- Preferred content: groupwise peak oracle residual, onset step, and proxy-oracle alignment.
- Existing script support: [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py) now exposes `--mode groupwise`, and [prototypes/oracle_gap_sdxl/figures.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/figures.py) renders `plot_oracle_gap_groupwise.png`.
- Script source: [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py), [prototypes/oracle_gap_sdxl/run_diagnostics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/run_diagnostics.py)
- Main claim: the missing interaction-field burden varies systematically across groups.
- Status: supported
- Recommendation: promote to main text only when grouped coverage is broad enough across all six groups; otherwise keep oracle evidence representative-case only.

## Appendix / Optional Figures

### Appendix A1: SD-IPC trajectory variant

- Asset: `trajectory_3x2_sdxl_sdipc.png`
- Script: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) with `--mode figure2`
- Role: reachability appendix only
- Status: supported

### Appendix A2: SD-IPC endpoint variant

- Asset: `representative_endpoints_3x2_sdipc.png`
- Script: [scripts/render_taxonomy_paper_figure.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_taxonomy_paper_figure.py) with the `custom` condition list from the pipeline
- Role: reachability appendix only
- Status: supported

### Appendix A3: CLIP endpoint semantic map

- Preferred content: embed representative decoded endpoints or groupwise endpoints in CLIP image space and project to 2D.
- Existing script support: [scripts/plot_gap_analysis.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plot_gap_analysis.py) with `--plot clip_endpoint_map`
- Role: clarify semantic similarity among endpoints without confusing it with latent-path geometry
- Status: supported
- Recommendation: useful if the paper wants one semantic 2D figure, but still secondary to probe-based evidence.

## Best Current Figures By Claim Type

| Claim type | Strongest current figure(s) | Why |
| --- | --- | --- |
| Shared-noise path divergence exists | `trajectory_3x2_sdxl.png` | Best visual intuition for path geometry under shared noise. |
| Gap is structural, not noise | `plot_11_within_and_noise_floor_groupwise.png` | Explicitly normalizes against within-anchor variability. |
| Failure appears at different denoising phases by group | `plot_06_stacked_bar_groupwise.png` | Already summarizes temporal accumulation by group. |
| Output-level correctness differs by group | `joint_probe_grouped_bar.png`, `plot_joint_balance_grouped_bar.png`, `joint_probe_explainer_mono_vs_poe.png` | Separates taxonomy-level failure from one representative explanation of what the score means. |
| Marginal cue presence is insufficient | `blip_vqa_grouped_bar.png` plus joint-probe figures | Shows why BLIP-VQA alone is not enough. |
| Full terminal-distance distributions differ by group | `plot_20_ecdf_groupwise.png`, `plot_21_jeffreys_heatmap_groupwise.png` | Best nonparametric and distributional summaries. |
| Interaction burden is non-negligible in representative failures | oracle prototype timeline / heatmap outputs | Closest implemented bridge to the interaction-field story. |

## Groupwise Interpretation Guide

This table clarifies which current figures are most informative for each group and where MDS is most likely to mislead if overinterpreted.

| Group | Expected interaction type | Best current evidence | What MDS can obscure |
| --- | --- | --- | --- |
| G1 Co-occurrence | Negligible or small interaction under supported joint modes | `plot_11_within_and_noise_floor_groupwise.png`, `joint_probe_grouped_bar.png`, `plot_20_ecdf_groupwise.png` | Path separation can persist even when endpoint semantics are effectively correct. |
| G2 Factorization | Negligible or small interaction under approximate feature separation | `joint_probe_grouped_bar.png`, `blip_vqa_grouped_bar.png`, `plot_20_ecdf_groupwise.png` | Stylistic or factorized path variation can look larger than the semantic difference. |
| G3 Object-Scene | Structured interaction via role or scene allocation | `plot_06_stacked_bar_groupwise.png`, representative endpoints, oracle representative diagnostics | MDS does not tell the reader whether separation reflects true semantic mismatch or just different scene instantiations. |
| G4 Dual-Object | Structured interaction via unsupported spatial staging | `joint_probe_grouped_bar.png`, `plot_06_stacked_bar_groupwise.png`, `plot_11_within_and_noise_floor_groupwise.png` | MDS does not isolate whether failure is omission, overlap, or asymmetric allocation. |
| G5 Prior Entanglement | Structured interaction via prior hijack or feature conflict | `joint_probe_grouped_bar.png`, `plot_20_ecdf_groupwise.png`, representative endpoints | Feature conflict can appear as generic path drift rather than a specific semantic mechanism. |
| G6 Coherent Collision | Complex interaction via hard same-slot competition or identity conflict | representative MDS, `plot_11_within_and_noise_floor_groupwise.png`, `plot_20_ecdf_groupwise.png`, oracle representative diagnostics | MDS shows catastrophic divergence well, but not whether the endpoint is a hybrid, a dominant singleton, or another semantically displaced basin. |

## What The Current Suite Captures Well Vs Poorly

### Captures well

- G1 vs G6 regime extremes
- whether terminal gaps exceed the noise floor
- whether output-level joint correctness collapses even when marginals look present
- whether groupwise terminal-distance distributions separate
- whether representative semantic and logical branches visibly diverge in latent path geometry

### Captures poorly

- direct semantic-vs-PoE divergence-over-time curves
- explicit onset-step summaries
- one compact regime summary across all groups and metrics
- semantic 2D endpoint geometry that is less sensitive to latent path variation than MDS

## Additions Recommended To The Codebase

These are the highest-value additions, ordered by importance.

### Add 1: Direct groupwise `d_t_mono` line plot

- Purpose: plot the monolithic-vs-PoE divergence itself over time by taxonomy group
- Inputs: existing trajectory-distance records from `measure_composability_gap.py`
- Suggested file: add a new renderer alongside [scripts/plots/groupwise.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/plots/groupwise.py)
- Suggested output: `plot_direct_gap_curves_groupwise.png`
- Status after implementation: this should become the main mechanistic figure

### Add 2: Onset and AUC summary computation

- Purpose: convert the temporal gap into compact regime-level summaries
- Inputs: existing `d_t_mono` series plus within-anchor statistics
- Suggested outputs:
  - `temporal_gap_summary.json`
  - optional `plot_temporal_gap_summary_heatmap.png`
- Suggested metrics:
  - onset step above within-anchor band
  - early AUC
  - full AUC

### Add 2b: Derived semantic-balance summaries from existing probes

- Purpose: distinguish balanced joint realization from one-concept dominance
- Inputs: existing BLIP-VQA outputs or pair-aware probe scores
- Suggested derived metrics:
  - `joint_coverage = min(score_A, score_B)`
  - `dominance = |score_A - score_B|`
- Use case: especially helpful for G4 Dual-Object and G6 Coherent Collision
- Priority: lower than direct temporal-gap curves and onset/AUC summaries

### Add 3: Groupwise oracle aggregation

- Purpose: move oracle evidence from representative-only to grouped paper evidence
- Inputs: `oracle_gap_summary.json` files from the oracle prototype
- Suggested outputs:
  - `oracle_gap_groupwise_summary.json`
  - `plot_oracle_gap_groupwise.png`
- Suggested metrics:
  - oracle residual peak
  - oracle onset
  - proxy-oracle correlation

### Add 4: Regime summary heatmap

- Purpose: a single-panel figure tying together mechanistic, semantic, and distributional evidence
- Suggested columns:
  - terminal gap / noise floor
  - onset step
  - early AUC
  - joint probe gap
  - BLIP-VQA gap
  - oracle peak if available
- Suggested output: `plot_regime_summary_heatmap.png`

### Add 5: CLIP endpoint semantic map

- Purpose: one optional 2D endpoint semantic map that is easier to interpret than latent MDS
- Inputs: decoded endpoint images
- Suggested output: `plot_clip_endpoint_map.png`
- Priority: lower than the temporal gap additions

### Add 5b: Reachability closure ratio

- Purpose: normalize `p*` recovery performance by the original semantic-vs-PoE gap
- Inputs: existing terminal `p*` gap plus semantic-vs-PoE terminal gap
- Suggested derived quantity:
  - a closure ratio comparing the `p*` terminal residual to the original PoE-vs-monolithic terminal gap
- Use case: appendix-level reachability interpretation
- Priority: lower than the main-text mechanistic additions

## Recommended Paper Messaging

Use language close to the following.

### For MDS figures

> These projections visualize shared-noise trajectory geometry in latent space. They are useful for showing divergence of denoising paths, but they are not semantic embeddings and should not be interpreted as a direct measure of output-level semantic equivalence.

### For temporal gap figures

> Because PoE is the logical anchor in the current stack, the monolithic trajectory distance directly measures the semantic-vs-PoE gap over denoising time.

### For taxonomy-level figures

> The six groups are intended to separate distinct empirical manifestations of interaction burden, so the most informative groupwise figures are those that preserve timing, semantic correctness, and noise-floor-normalized distance structure.

## Recommended Priority Order

If only a small amount of new work is feasible, do this:

1. Keep the existing representative MDS and endpoint figures, but narrow the MDS interpretation.
2. Keep plots 06, 11, 20, and 21 as the main quantitative regime figures.
3. Make joint-probe figures primary and BLIP-VQA secondary.
4. Add a direct groupwise `d_t_mono` line plot.
5. Add onset / AUC summaries.
6. Only then consider CLIP endpoint embedding or grouped oracle aggregation.

Pair-specific versus groupwise interpretation rule:

- pair-specific figures must say “representative pair only”
- groupwise figures must say “groupwise summary”
- hybrid endpoint figures should not mix representative images with aggregated bars in main text unless the caption states that distinction explicitly

If no new implementation is feasible, the strongest current paper-facing suite is:

- `trajectory_3x2_sdxl.png`
- `representative_endpoints_3x2.png`
- `representative_seed_sheet_poe.png`
- `plot_06_stacked_bar_groupwise.png`
- `plot_11_within_and_noise_floor_groupwise.png`
- `joint_probe_explainer_mono_vs_poe.png`
- `joint_probe_grouped_bar.png`
- `plot_joint_balance_grouped_bar.png`
- `blip_vqa_grouped_bar.png`
- `plot_20_ecdf_groupwise.png`
- `plot_21_jeffreys_heatmap_groupwise.png`
- representative oracle prototype panel

That suite already supports a strong paper if the claims are calibrated correctly.
