# Diagnostics D1–D4

Four diagnostics that gate the entire project. Run **D1, D3** first (no
synthesizer required), train the synthesizer, then **D2, D4**. Read F1–F4
together against the decision table below before any method run.

## D1 — Embedding orthogonality (tests H1)

Computes `rho = ||d_J^perp|| / ||d_J||` per pair-per-encoder-mode where
`d_J^perp` is the component of `e_J - e_empty` orthogonal to
`span{e_A - e_empty, e_B - e_empty}`.

Three operationalizations:

| Mode | Object | Notes |
|---|---|---|
| `pooled` | OpenCLIP-G pooled (1280-d) | Loses sequence info but cheap and clean. |
| `seq_mean` | Token-mean of the 77×2048 concat sequence | Bridge between pooled and full sequence. |
| `seq_frob` | Frobenius decomposition of the full sequence matrix | Fullest signal; treats matrices as flattened vectors for least-squares projection. |

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality \
  --output-run-name d1
```

Outputs `metrics/d1_rho.json`, `metrics/d1_rho_summary.json` →
**F1** producer reads both.

## D2 — Score recovery from synthesizer (tests H2)

For each saved x_t in the pilot, compute four UNet forwards on conditioning
`{e_A, e_B, e_J, ê_J}` and report:

```
recovery_t = 1 - ||r_oracle - r_synth||^2 / ||r_oracle||^2
cos(r_oracle, r_synth)
proj_fraction(r_synth -> r_oracle)
```

Capacity sweep: pass multiple checkpoints to compare `linear`,
`residual_mlp`, `gated_attn`. Saturation level is the M2 ceiling per group.

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d2_score_recovery \
  --pilot-dir "$PILOT_DIR" \
  --synthesizer linear:.../linear/best.pt \
                 residual_mlp:.../residual_mlp/best.pt \
                 gated_attn:.../gated_attn/best.pt
```

Outputs → **F2**.

## D3 — Attention overlap predicts failure (tests H3)

For each pair-seed at a small set of saved timesteps, capture branch-wise
cross-attention maps for the subject token of each branch. Compute
`iou_soft`, `js`, `mass`. Spearman-correlate with
`1 - joint_correctness_score` from the existing `joint_probe_scores.json`,
stratified by group.

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d3_attention_overlap \
  --pilot-dir "$PILOT_DIR" --resolutions 16 32
```

Outputs → **F3**.

## D4 — Operational decomposition of g_{12,t} (tests H0)

Computes the M2 + spatial split:

```
g_total      = eps_J - eps_PoE
g_M2         = eps_synth - eps_PoE
g_residual   = g_total - g_M2
alpha_M2     = (cos(g_M2, g_total))^2
alpha_spatial = projection_fraction(grad L_att, g_residual) * (||g_residual||^2 / ||g_total||^2)
alpha_orthogonal = 1 - alpha_M2 - alpha_spatial
```

`grad L_att` is the autograd gradient of the branch-wise IoU-soft attention
overlap loss with respect to `x_t`, computed via the
`GradientAttentionContext` defined in
[`../attention/gradient_attention.py`](../attention/gradient_attention.py).

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d4_decomposition \
  --pilot-dir "$PILOT_DIR" --synthesizer-path .../residual_mlp/best.pt
```

Outputs → **F4**.

## Decision gate

| `alpha_M2` high | `alpha_spatial` high | Action |
|---|---|---|
| Yes | Yes | Combined M2+M3. |
| Yes | No  | M2-only. |
| No  | Yes | M3-only. |
| No  | No  | Diagnostic-only paper; no method runs. |

Numbers we treat as "high": median ≥ 0.20 on the failure groups (G4, G6).
Below that, the method is unlikely to clear the joint-correctness noise
floor and we should not commit to a method paper.
