# Plan 08 — Spatial-Interaction Project Plan

This document is the in-repo, team-facing companion to the project plan in
`/home/molefe/.claude/plans/write-a-comprehensive-project-fluttering-patterson.md`.
It captures the minimal context a reviewer needs to follow the
`prototypes/spatial_interaction_sdxl/` work without leaving the repo.

## Thesis

`g_{12,t}(x_t) = eps_theta(x_t, e_J) − eps_PoE(x_t)` decomposes operationally
into three sources:

- **M1** — data-level interaction `R(x)` from the dependent-joint
  factorization. Forbidden by identifiability from singleton marginals.
- **M2** — text-encoder embedding gap. `e_J` carries information outside the
  span of `{e_A, e_B, e_empty}`; recoverable from text alone via a synthesizer
  `f(e_A, e_B, e_empty) → e_hat_J`.
- **M3** — UNet score nonlinearity. The spatial-allocation sub-component is
  defined operationally as the projection of `g_{12,t}` onto the gradient
  direction of a branch-wise cross-attention overlap loss; recoverable via
  inner-loop x_t optimization (Attend-and-Excite-style).

Contribution: characterize the decomposition empirically and demonstrate a
partial correction targeted at M2 and M3-spatial — sufficient to reduce many
G6 (cat × dog) failures, with a principled regime split that predicts where
the methods will fail (G5).

## Hypotheses

- **H1** — M2 exists. `‖d_J^perp‖ / ‖d_J‖` is non-trivial and stratifies
  across the taxonomy (small for G1/G2, larger for G4/G5/G6).
- **H2** — M2 partial recovery. A learned `f` recovers a measurable fraction
  of `g_{12,t}` in score space; recovery saturates above zero with capacity.
- **H3** — M3 spatial signal. Branch-wise cross-attention overlap predicts
  PoE failure on G4/G6; weak on G5.
- **H4** — AD-PoE works on spatial conflict. Inner-loop attention
  disjointness reduces overlap and improves joint correctness on G4 reliably,
  G6 partially, G5 negligibly.
- **H5** — G6 boundary. Residual G6 failures after M2+M3 correlate with prior
  insufficiency at the shared `x_T` (no two-subject mode reachable).

## Diagnostics → methods → evaluation

```
Phase 0 — scaffolding (done in this commit)
Phase 1 — D1, D3 (no synthesizer required)
Phase 2 — Train embedding synthesizer (text-only)
Phase 3 — D2, D4 (require synthesizer)
Phase 3.5 — DECISION GATE: F1–F4 + alpha_M2 / alpha_spatial table
Phase 4 — M2 inference (replace and correction modes)
Phase 5 — M3 inference (gradient_attention + overlap_loss + adpoe_sampler)
Phase 6 — M2+M3 combined
Phase 7 — Evaluation: scripts/eval_joint_probes.py, scripts/eval_blip_vqa.py
Phase 8 — G6 boundary characterization (prior insufficiency at x_T)
```

The gate at Phase 3.5 is the single most important step. It prevents
implementing methods if the diagnostic phase reveals that marginal-only
correction is hopeless on the failure groups we care about.

| `alpha_M2` high | `alpha_spatial` high | Action |
|---|---|---|
| Yes | Yes | Combined M2+M3 (Phases 4–6). |
| Yes | No | M2-only (Phase 4). |
| No | Yes | M3-only (Phase 5). |
| No | No | Diagnostic-only paper. Skip Phases 4–6. |

## Figures

| Fig | Producer | Reads |
|---|---|---|
| F1 | `figures/f1_orthogonality.py` | `metrics/d1_rho.json` |
| F2 | `figures/f2_score_recovery.py` | `metrics/d2_recovery_per_step.json` |
| F3 | `figures/f3_attention_overlap.py` | `metrics/d3_overlap.json` + `joint_probe_scores.json` |
| F4 | `figures/f4_decomposition.py` | `metrics/d4_split.json` |
| F5 | `figures/f5_m2_results.py` | aggregated method scores |
| F6 | `figures/f6_m3_results.py` | aggregated + per-step overlap |
| F7 | `figures/f7_combined.py` | aggregated + Phase 8 outputs |
| F8 | `figures/f8_qualitative_grid.py` | per-method PNGs |

## Reuse map

The prototype reuses, without reimplementation:

- [prototypes/oracle_gap_sdxl/runtime.py](../prototypes/oracle_gap_sdxl/runtime.py): `load_sdxl_models`, `load_ddim_scheduler`, `encode_prompt_sdxl`, `LatentTrajectoryCollector`.
- [prototypes/oracle_gap_sdxl/metrics.py](../prototypes/oracle_gap_sdxl/metrics.py): `guided_eps`, `poe_eps`, `tweedie_mean`, `ddim_prev_from_x0_eps`.
- [prototypes/tweedie_disagreement_sdxl/sampler.py](../prototypes/tweedie_disagreement_sdxl/sampler.py): autograd-through-UNet template (the AD-PoE inner loop is its descendant).
- [attention_utils.py](../attention_utils.py): `SDXLAttentionStore`, `SDXLAttnProcessor`, `register_hooks`, `restore_processors`, `aggregate_cross_attn`, `get_token_groups`.
- [scripts/taxonomy_manifest.py](../scripts/taxonomy_manifest.py): canonical 6 groups × 10 pairs × 5 seeds.
- [scripts/eval_joint_probes.py](../scripts/eval_joint_probes.py) and [scripts/eval_blip_vqa.py](../scripts/eval_blip_vqa.py): outcome scoring.

## Decisions committed

1. Project location: `prototypes/spatial_interaction_sdxl/` (not a sibling repo).
2. Synthesizer default: `residual_mlp`. Ablation: `gated_attn`, `linear`.
3. Joint template default: `"{a} and {b}"`.
4. Attention resolution default: 16. Ablation: 32.
5. Token groups for AD-PoE: branch-wise (each PoE branch's own prompt), not joint-prompt.
6. M2 deployment: ship both `replace` and `correction` modes; default `replace` for headline.
7. AD-PoE active range: `t ∈ [0.6T, 0.9T]`, inner steps = 2, skip-if-overlap-small gate.

## Limitations to state up front in any paper

- Targets only the spatial co-occurrence sub-component of `g_{12,t}`.
- Synthesizer trained on text alone may regress to the mean of multimodal joint embeddings.
- AD-PoE inner loop adds 2–3× wall-clock vs vanilla PoE.
- Predicted to help G4 reliably, G6 partially, G5 negligibly. The regime split is a feature, not a weakness.
- M1 identifiability bound stands: no claim of universal joint-distribution recovery from singleton image-conditional distributions.
- Pilot-scale results. Final-run extension required for any headline benchmark numbers.

## Pointer to the design document

The full design (with the deeper M1/M2/M3 derivation, alternatives considered,
and rejected paths) lives at
`/home/molefe/.claude/plans/write-a-comprehensive-project-fluttering-patterson.md`.
