# Attention-Disjointness PoE (M3-spatial)

Inner-loop x_t optimization against a branch-wise cross-attention overlap
loss, used as a structured surrogate for the spatial-allocation component
of `g_{12,t}`.

## Files

- `gradient_attention.py` — *the technically novel utility*. A drop-in
  replacement for `attention_utils.SDXLAttnProcessor` that retains the
  autograd graph through cross-attention only (self-attention falls
  through to fused SDPA, no grad). Exposed as a context manager
  `GradientAttentionContext` with a `restore_processors` finally-cleanup.
- `overlap_loss.py` — three overlap variants (`iou_soft`, `js`, `mass`),
  the composite `AttentionOverlapLoss` (with coverage and anchor terms),
  and helpers for token-group selection (`select_subject_token_groups`)
  and aggregation (`aggregate_branch_attention`).
- `adpoe_sampler.py` — the AD-PoE sampler (Phase 5b).

## Memory budget

Cross-attention at SDXL res=16 (256 tokens × 77 keys × `H` heads) is
small. Retaining the graph through cross-attn for ~70 layers under
fp32 attention math is feasible at batch=1 on a 24 GB GPU. Overhead vs
no-grad capture: ≈1.4–1.8× per UNet forward. Self-attention is *not*
materialized (it stays at fused SDPA, no-grad) which is what makes the
whole construction fit.

## Why a separate processor?

The existing `attention_utils.SDXLAttnProcessor` calls `.detach()` before
storing attention maps so that downstream aggregation does not pin the
graph. Beautiful for diagnostics; impossible for AD-PoE. Rather than
fork-and-modify the existing processor, we keep it intact for D3 (which
only needs to *read* attention) and define a sister processor here that
preserves the graph. This separation also makes the gradient path
explicit and auditable.

## Usage pattern

```python
from prototypes.spatial_interaction_sdxl.attention.gradient_attention import (
    GradientAttentionContext,
)
from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    AttentionOverlapLoss,
    aggregate_branch_attention,
    select_subject_token_groups,
)

groups_a = select_subject_token_groups(tokenizer, prompt_a)
groups_b = select_subject_token_groups(tokenizer, prompt_b)
loss_fn = AttentionOverlapLoss(overlap="iou_soft", coverage_weight=0.05, anchor_weight=1.0)

x_t = x_t.detach().clone().requires_grad_(True)
with GradientAttentionContext(unet) as ctx:
    unet(scheduler.scale_model_input(x_t, t), t, ...).sample
    store_a = ctx.collect_attention()
    ctx.clear_step_store()
    unet(scheduler.scale_model_input(x_t, t), t, ...).sample
    store_b = ctx.collect_attention()
M_A = aggregate_branch_attention(store_a, token_groups=groups_a, res=16)
M_B = aggregate_branch_attention(store_b, token_groups=groups_b, res=16)
L = loss_fn(M_A, M_B, latents=x_t, latents_orig=x_t_orig, sigma_t=sigma_t)
g = torch.autograd.grad(L, x_t)[0]
x_t = (x_t - inner_lr * g / g.flatten().norm()).detach()
```

The AD-PoE sampler iterates this for `inner_steps` and then takes a
normal PoE denoise step from the optimized `x_t`.
