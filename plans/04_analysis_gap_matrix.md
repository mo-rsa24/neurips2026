# Analysis Gap Matrix

This document is the strict support audit for the rewritten paper. Every metric or visualization that enters the paper must be labeled `supported`, `partial`, or `missing`, and must have an explicit implementation or demotion rule.

## Visualizations

| Item | Intended use | Status | Why | Required action |
| --- | --- | --- | --- | --- |
| `trajectory_3x2_sdxl.png` | Main-text six-group latent overview | supported | Existing SDXL qualitative figure path is already defined in the pipeline. | Keep in main text after verifying manifest-aligned representatives. |
| `representative_endpoints_3x2.png` | Main-text decoded endpoint comparison | supported | Existing SDXL qualitative figure path is already defined in the pipeline. | Keep in main text. |
| `representative_seed_sheet_poe.png` | Main-text seed robustness | supported | Existing renderer and pipeline step already exist. | Keep in main text with pilot-aware captioning. |
| `joint_probe_explainer_mono_vs_poe.png` | Main-text representative semantic explainer | supported | The paired explainer path is the clearest way to show what `joint_correctness_score` means on an actual pair. | Keep in main text as the first semantic figure. |
| `joint_probe_endpoint_hybrid_3x2.png` | Appendix / supporting pair-level hybrid diagnostic | supported | Existing renderer and probe stack already exist, but the mixed bars-plus-images layout is too ambiguous for the primary paper role. | Demote to appendix or explicitly pair-specific supporting use. |
| `joint_probe_grouped_bar.png` | Main-text grouped output-level summary | supported | Existing grouped plot support already exists. | Keep in main text. |
| `plot_joint_balance_grouped_bar.png` | Main-text supporting semantic decomposition | supported | Existing grouped plot support now exposes joint coverage and dominance from the joint-probe stack. | Keep in main text after the grouped joint-probe summary. |
| `blip_vqa_grouped_bar.png` | Supportive marginal diagnostic | supported | Existing BLIP scoring and grouped plot support already exist. | Keep as support only, not as primary success metric. |
| Hand-authored interaction-field schematic | Main-text formal framework anchor | supported | No code dependency; author-generated figure is sufficient. | Draw it manually during paper rewrite. |
| Hand-authored three-regime schematic | Main-text interpretation aid | supported | No code dependency; author-generated figure is sufficient. | Draw it manually if helpful; otherwise collapse into prose. |
| Representative oracle trajectory comparison | Main-text mechanistic bridge | supported | Oracle prototype already writes representative-case trajectory assets. | Keep as representative evidence. |
| Oracle residual timeline / heatmap panel | Main-text mechanistic bridge | supported | Oracle prototype already writes timeline and heatmap figures. | Keep as representative evidence. |
| Groupwise oracle summary figure | Main-text mechanistic aggregation | supported | Oracle prototype now exposes grouped aggregation code, but promotion still depends on broad enough group coverage. | Promote only when all six groups are covered with enough pair summaries; otherwise keep secondary. |
| `trajectory_3x2_sdxl_sdipc.png` | Appendix reachability qualitative figure | supported | Existing pipeline supports the SD-IPC qualitative variant. | Use only in appendix. |
| `representative_endpoints_3x2_sdipc.png` | Appendix reachability endpoint figure | supported | Existing pipeline supports the SD-IPC endpoint variant. | Use only in appendix. |
| Groupwise reachability plots from `plot_gap_analysis.py` | Appendix quantitative reachability | partial | Current reachability stack is tied to the broader SD3.5-centered gap workflow rather than a clean SDXL-only main-paper path. | Keep appendix-only and clearly label as secondary, or omit. |
| Correction-method benefit by group | Main-text or appendix correction benchmark | missing | No aggregated correction-method figure stack exists. | Do not claim; future work only. |
| Predictor-vs-gap scatter plots from the interaction-field note | Main-text predictor analysis | missing | The wider predictor menu is still conceptual and not wired into a paper-grade pipeline. | Do not claim; future work only. |

## Metrics

| Metric | Intended use | Status | Why | Required action |
| --- | --- | --- | --- | --- |
| Pair-type-aware joint probe score | Primary output-level metric | supported | Implemented and aligned with the paper’s notion of joint correctness. | Use as the main image-level metric. |
| BLIP-VQA cue presence | Secondary output-level metric | supported | Implemented but only measures marginal cue presence. | Use only as supportive evidence. |
| Oracle residual peak value | Mechanistic diagnostic | supported | Implemented in the oracle prototype summary. | Safe for representative-case reporting. |
| Oracle onset step | Mechanistic diagnostic | supported | Implemented in the oracle prototype summary. | Safe for representative-case reporting. |
| Proxy-oracle within-seed correlation | Mechanistic diagnostic | supported | Implemented in the oracle prototype summary. | Use carefully; do not overinterpret from one case. |
| Groupwise oracle peak / onset aggregates | Mechanistic grouped metric | partial | Prototype computes the pieces, but not a polished grouped analysis path. | Implement grouped aggregation or keep out of main text. |
| `tweedie_disagreement_auc` and related predictor family | Predictor analysis | missing | Named in the interaction-field note, but not yet integrated into a validated paper-wide analysis stack. | Future work only. |
| `singleton_saliency_overlap` | Predictor analysis | missing | Conceptual metric only at current paper scope. | Future work only. |
| `proto_mask_separation` | Predictor / corrector analysis | missing | Tied to prototype-corrector directions, not the current main paper. | Future work only. |
| `endpoint_distance_to_monolithic` for correction methods | Corrector evaluation | missing | No aggregated corrector benchmark stack exists. | Future work only. |
| `joint_probe_delta_vs_poe` for correction methods | Corrector evaluation | missing | No aggregated correction-method evaluation exists. | Future work only. |
| SDXL-wide reachability closure metrics | Appendix reachability | partial | Reachability infrastructure exists, but the clean SDXL-only main-paper path is not unified. | Appendix-only or omit. |

## Demotion Rules

- `supported`: allowed in the main text if its caption and prose match the pilot-first SDXL scope.
- `partial`: allowed only with a narrow claim and an explicit implementation-needed note in working docs.
- `missing`: cannot support a paper claim in the current rewrite; keep as future work or remove.

## Hard Rules

- No main-text section may rely on a `missing` item.
- A `partial` item cannot justify a taxonomy-wide claim unless the missing aggregation step is actually implemented.
- Reachability items remain secondary even when technically supported.
- Correction-method items remain out of scope even when a prototype example exists.
