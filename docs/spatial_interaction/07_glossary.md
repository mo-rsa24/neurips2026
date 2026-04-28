# Glossary — Symbols, Acronyms, and Where They Live

Quick reference. Symbols and acronyms used anywhere in
[`01_theory.md`](01_theory.md) through [`06_walkthrough_one_pair.md`](06_walkthrough_one_pair.md)
should appear here. If you find one that does not, that is a bug — please add
it.

## 1. Symbols

| Symbol | Meaning | Computed in |
|---|---|---|
| $x_t$ | Latent at diffusion timestep $t$ (noised image latent). | Sampler-managed; saved as `trajectory_flat_poe.npy` in pilot bundles. |
| $T$ | Total number of denoising steps in the schedule. | Set by `--num-inference-steps`. |
| $\sigma_t$ | Noise schedule standard deviation at $t$. | Read from the DDIM scheduler ([oracle_gap_sdxl/runtime.py](../../prototypes/oracle_gap_sdxl/runtime.py) `load_ddim_scheduler`). |
| $c_1, c_2$ | Singleton text conditions (e.g. "a cat", "a dog"). | User input to the sampler. |
| $c_J$ | Joint text condition ("$c_1$ and $c_2$"). | Constructed via the joint template (default `"{a} and {b}"`). |
| $e_A, e_B$ | Text-encoder embeddings of $c_1$ and $c_2$. | [oracle_gap_sdxl/runtime.py](../../prototypes/oracle_gap_sdxl/runtime.py) `encode_prompt_sdxl`. |
| $e_\emptyset$ | Empty / unconditional text embedding. | `encode_prompt_sdxl("")`. |
| $e_J$ | Joint-prompt text embedding. | `encode_prompt_sdxl(c_J)`. |
| $\hat{e}_J$ | Synthesized joint embedding: $f_\phi(e_A, e_B, e_\emptyset)$. | [embeddings/synthesizer.py](../../prototypes/spatial_interaction_sdxl/embeddings/synthesizer.py); applied via [embeddings/infer.py](../../prototypes/spatial_interaction_sdxl/embeddings/infer.py) `synthesize_joint`. |
| $\varepsilon_\theta(x_t, t, e)$ | UNet noise prediction conditioned on embedding $e$. | [oracle_gap_sdxl/metrics.py](../../prototypes/oracle_gap_sdxl/metrics.py) `guided_eps`. |
| $\varepsilon_t^{\text{PoE}}$ | $\varepsilon_\theta(x_t, t, e_A) + \varepsilon_\theta(x_t, t, e_B) - \varepsilon_\theta(x_t, t, e_\emptyset)$. | [oracle_gap_sdxl/metrics.py](../../prototypes/oracle_gap_sdxl/metrics.py) `poe_eps`. |
| $g_{12,t}(x_t)$ | Omitted interaction field: $\varepsilon_\theta(x_t, t, e_J) - \varepsilon_t^{\text{PoE}}(x_t)$. | Computed inside [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py) (and as `g_total` there). |
| $g_{M2}(x_t)$ | M2 surrogate: $\varepsilon_\theta(x_t, t, \hat{e}_J) - \varepsilon_t^{\text{PoE}}(x_t)$. | [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py) (`g_M2`). |
| $g_{M3\text{-spatial}}(x_t)$ | Projection of $(g_{12,t} - g_{M2})$ onto $\nabla_{x_t} \mathcal{L}_{\text{att}}$. | [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py). |
| $g_{M1\text{-residual}}$ | What remains after $g_{M2}$ and $g_{M3\text{-spatial}}$. | Implicit; reported as `alpha_orthogonal`. |
| $R(x)$ | Joint-vs-product ratio $p(c_1, c_2 \mid x) / [p(c_1 \mid x)\, p(c_2 \mid x)]$. | Theoretical only; not computed directly. |
| $\rho$ | Embedding orthogonality $\|d_J^\perp\| / \|d_J\|$ where $d_J = e_J - e_\emptyset$. | [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py). |
| $d_J$ | $e_J - e_\emptyset$ (joint direction relative to unconditional anchor). | [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py). |
| $d_J^\perp$ | Component of $d_J$ orthogonal to $\text{span}\{e_A - e_\emptyset, e_B - e_\emptyset\}$. | [diagnostics/d1_orthogonality.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d1_orthogonality.py). |
| $f_\phi$ | The learned synthesizer mapping $(e_A, e_B, e_\emptyset) \to \hat{e}_J$. Variants: `linear`, `residual_mlp` (default), `gated_attn`. | [embeddings/synthesizer.py](../../prototypes/spatial_interaction_sdxl/embeddings/synthesizer.py). |
| $\mathcal{L}_{\text{att}}(x_t)$ | Branch-wise cross-attention overlap loss between $M_A(x_t)$ and $M_B(x_t)$. | [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py) `AttentionOverlapLoss`. |
| $M_A(x_t), M_B(x_t)$ | Per-branch aggregated cross-attention maps for prompt-A / prompt-B subject token groups, at res=16. | [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py) `aggregate_branch_attention`. |
| $\nabla_{x_t} \mathcal{L}_{\text{att}}$ | Autograd gradient of overlap loss wrt the latent at $t$, computed with the cross-attention graph retained. | [attention/gradient_attention.py](../../prototypes/spatial_interaction_sdxl/attention/gradient_attention.py). |
| $\alpha_{M2}$ | Variance fraction of $g_{12,t}$ along $g_{M2}$: $\cos^2(g_{M2}, g_{12,t})$. | [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py). |
| $\alpha_{\text{spatial}}$ | Variance fraction of $g_{12,t}$ in the residual $\times$ projection onto $\nabla \mathcal{L}_{\text{att}}$. | [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py). |
| $\alpha_{\text{orthogonal}}$ | $1 - \alpha_{M2} - \alpha_{\text{spatial}}$ (the unexplained residual). | [diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py). |
| $\lambda$ | M2 `correction`-mode strength multiplier on the synthesizer term. | [methods/m2_run_repair.py](../../prototypes/spatial_interaction_sdxl/methods/m2_run_repair.py) `--correction-strength`. |
| $K$ | AD-PoE inner-step count (default 2). | [methods/m3_run_adpoe.py](../../prototypes/spatial_interaction_sdxl/methods/m3_run_adpoe.py) `--inner-steps`. |
| Active range $[0.6T, 0.9T]$ | Timesteps at which AD-PoE inner loop is applied. | [methods/m3_run_adpoe.py](../../prototypes/spatial_interaction_sdxl/methods/m3_run_adpoe.py) `--active-lo` / `--active-hi`. |
| recovery$_t$ | $1 - \|g_{12,t} - g_{M2}\|^2 / \|g_{12,t}\|^2$. | [diagnostics/d2_score_recovery.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d2_score_recovery.py). |
| iou_soft, js, mass | Three overlap variants between $M_A$ and $M_B$. | [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py). |

## 2. Acronyms

| Acronym | Expansion |
|---|---|
| PoE | Product of Experts (the noise-prediction sum $\varepsilon_t^{\text{PoE}}$). |
| AD-PoE | Attention-Disjointness PoE (the M3 sampler). |
| SDXL | Stable Diffusion XL — the underlying T2I model. |
| UNet | The denoising U-Net inside SDXL. |
| DDIM | Denoising Diffusion Implicit Models — the sampling scheduler. |
| M1 | Data-level interaction (identifiability-bounded; not recoverable from singleton image marginals). |
| M2 | Text-encoder embedding gap (recoverable via the synthesizer). |
| M3 / M3-spatial | UNet score nonlinearity / its spatial-allocation sub-component (recoverable via AD-PoE). |
| D1 | Diagnostic 1 — embedding orthogonality. |
| D2 | Diagnostic 2 — score recovery from synthesizer. |
| D3 | Diagnostic 3 — attention overlap predicts failure. |
| D4 | Diagnostic 4 — operational decomposition of $g_{12,t}$. |
| F1–F8 | The eight paper figures (see [plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md)). |
| H1–H5 | The five hypotheses operationalized by D1–D4 and Phase 8. |
| G1–G6 | Canonical taxonomy groups (see [scripts/taxonomy_manifest.py](../../scripts/taxonomy_manifest.py)). |
| G6 | "Coherent Collision" — same-supercategory subjects competing for canvas (cat × dog, etc.). |
| BLIP-VQA | Bootstrapping Language-Image Pretraining VQA — joint-correctness scorer ([scripts/eval_blip_vqa.py](../../scripts/eval_blip_vqa.py)). |
| CLIP | Contrastive Language–Image Pretraining — used in the SDXL text encoders and as a similarity metric. |
| MLP | Multi-Layer Perceptron — the default synthesizer architecture (`residual_mlp`). |

## 3. Group taxonomy reference

Authoritative definitions in [scripts/taxonomy_manifest.py](../../scripts/taxonomy_manifest.py).
Short forms used throughout this doc tree:

| Group | Short label | Spirit |
|---|---|---|
| G1 | distinct-supercategory, distinct-region | Easy compositional baseline. |
| G2 | distinct-supercategory, shared-region | Mild spatial competition. |
| G3 | boundary | Mixed by construction. |
| G4 | distinct-supercategory, hard-spatial | Spatial allocation dominates. |
| G5 | prior entanglement | M1-dominated by construction (predicted not to improve). |
| G6 | coherent collision | Same-supercategory competing subjects (cat × dog, etc.). |

## 4. Output paths

| Variable | Default | Used in |
|---|---|---|
| `$PILOT_DIR` | `/datasets/mmolefe/neurips2026/pilot_5seeds` (or fallback in [prototypes/spatial_interaction_sdxl/README.md](../../prototypes/spatial_interaction_sdxl/README.md)) | Reads pre-computed PoE trajectories and decoded baselines. |
| `$SPATIAL_INTERACTION_OUT` | `/home/molefe/PhD/neurips2026/experiments/prototypes/spatial_interaction_sdxl` | Writes all diagnostic, method, and figure outputs. |

Per-run outputs live at
`$SPATIAL_INTERACTION_OUT/<run_name>/{metrics,figures,pairs,...}`.
