"""Branch-wise cross-attention overlap losses + token-group selection.

Three overlap variants are provided:

- ``iou_soft(M_A, M_B)`` — soft intersection-over-union on positive maps.
- ``js_divergence(M_A, M_B)`` — Jensen-Shannon divergence between
  spatially-softmaxed maps.
- ``mass_overlap(M_A, M_B)`` — element-wise minimum mass overlap.

All three accept maps of shape ``(B, H, W)`` or ``(H, W)``. They return a
scalar in ``[0, 1]`` (lower = better disjoint), differentiable when input
maps require grad.

A composite ``AttentionOverlapLoss`` adds:

- a coverage penalty ``-(H(M_A) + H(M_B))`` to prevent collapse;
- an anchor term ``mu * ‖x_t - x_t_orig‖^2`` to keep the inner loop near
  the diffusion marginal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


def _ensure_2d_or_3d(m: torch.Tensor) -> torch.Tensor:
    if m.ndim == 2:
        return m.unsqueeze(0)
    if m.ndim == 3:
        return m
    raise ValueError(f"Attention map expected 2D or 3D, got shape {tuple(m.shape)}")


def _normalize_positive_l1(m: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Clamp to >=0 and normalize each (H, W) map to sum to 1 spatially."""
    m = m.clamp_min(0.0)
    flat = m.flatten(start_dim=-2)
    s = flat.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (flat / s).reshape_as(m)


def _spatial_softmax(m: torch.Tensor) -> torch.Tensor:
    """Softmax across the (H, W) plane."""
    flat = m.flatten(start_dim=-2)
    out = F.softmax(flat, dim=-1)
    return out.reshape_as(m)


def iou_soft(M_A: torch.Tensor, M_B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Soft IoU on non-negative maps (no per-map normalization to support raw scale)."""
    a = _ensure_2d_or_3d(M_A).clamp_min(0.0)
    b = _ensure_2d_or_3d(M_B).clamp_min(0.0)
    inter = (a * b).sum(dim=(-2, -1))
    union = (a + b - a * b).sum(dim=(-2, -1))
    return (inter / (union + eps)).mean()


def js_divergence(M_A: torch.Tensor, M_B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence in [0, 1] (base-2). Smaller = more disjoint.

    Uses spatial softmax to obtain probability maps so this is well defined.
    Returns 1 - JS so the loss matches the "minimize-overlap" convention.
    """
    a = _spatial_softmax(_ensure_2d_or_3d(M_A))
    b = _spatial_softmax(_ensure_2d_or_3d(M_B))
    m = 0.5 * (a + b) + eps

    def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return (p * (torch.log(p + eps) - torch.log(q))).flatten(start_dim=-2).sum(dim=-1)

    js = 0.5 * (_kl(a, m) + _kl(b, m))
    # Convert nat-base JS to overlap signal in [0, 1]
    overlap = torch.exp(-js)
    return overlap.mean()


def mass_overlap(M_A: torch.Tensor, M_B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mass-overlap: ``sum min(M_A, M_B) / min(sum M_A, sum M_B)`` on l1-normalized maps."""
    a = _normalize_positive_l1(_ensure_2d_or_3d(M_A))
    b = _normalize_positive_l1(_ensure_2d_or_3d(M_B))
    inter = torch.minimum(a, b).sum(dim=(-2, -1))
    denom = torch.minimum(a.sum(dim=(-2, -1)), b.sum(dim=(-2, -1))).clamp_min(eps)
    return (inter / denom).mean()


OVERLAP_FNS = {
    "iou_soft": iou_soft,
    "js": js_divergence,
    "mass": mass_overlap,
}


def coverage_penalty(M: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative spatial entropy (so minimizing it = maximizing entropy = full coverage).

    Uses ``M`` softmaxed spatially. Returns a scalar in
    ``[-log(H*W), 0]`` (we negate later in the composite loss).
    """
    p = _spatial_softmax(_ensure_2d_or_3d(M))
    flat = p.flatten(start_dim=-2)
    H = -(flat * (flat + eps).log()).sum(dim=-1)
    return -H.mean()  # we want to *minimize* this (i.e. maximize H)


@dataclass
class AttentionOverlapLoss:
    """Composite loss used by AD-PoE inner loop."""

    overlap: str = "iou_soft"
    coverage_weight: float = 0.05
    anchor_weight: float = 1.0
    anchor_schedule: str = "sigma_t"  # sigma_t | constant

    def __call__(
        self,
        M_A: torch.Tensor,
        M_B: torch.Tensor,
        *,
        latents: torch.Tensor | None = None,
        latents_orig: torch.Tensor | None = None,
        sigma_t: float = 1.0,
    ) -> torch.Tensor:
        fn = OVERLAP_FNS[self.overlap]
        loss = fn(M_A, M_B)
        if self.coverage_weight > 0:
            loss = loss + self.coverage_weight * (coverage_penalty(M_A) + coverage_penalty(M_B))
        if (
            self.anchor_weight > 0
            and latents is not None
            and latents_orig is not None
        ):
            mu = self.anchor_weight
            if self.anchor_schedule == "sigma_t":
                mu = mu * float(sigma_t)
            loss = loss + mu * (latents - latents_orig).pow(2).mean()
        return loss


def overlap_scalar(M_A: torch.Tensor, M_B: torch.Tensor, *, kind: str = "iou_soft") -> float:
    """Convenience: compute a single overlap scalar without grad."""
    with torch.no_grad():
        return float(OVERLAP_FNS[kind](M_A, M_B).item())


def select_subject_token_groups(
    tokenizer,
    prompt: str,
    *,
    fallback_phrase: str | None = None,
) -> list[int]:
    """Pick a single subject-token group (1-based positions) from ``prompt``.

    Strategy:

    1. If the prompt starts with "a ", "an ", or "the ", drop that article and
       use the remainder as the subject phrase.
    2. Otherwise, use the entire prompt.
    3. Resolve the token span via ``attention_utils.get_token_groups``.
    4. If empty and ``fallback_phrase`` is given, retry on that phrase.
    """
    from attention_utils import get_token_groups

    prompt_lower = prompt.lower().strip()
    subject = prompt
    for prefix in ("a ", "an ", "the "):
        if prompt_lower.startswith(prefix):
            subject = prompt[len(prefix):]
            break

    groups = get_token_groups(tokenizer, prompt, [subject])
    span = groups[0] if groups else []
    if not span and fallback_phrase:
        groups = get_token_groups(tokenizer, prompt, [fallback_phrase])
        span = groups[0] if groups else []
    return span


def aggregate_branch_attention(
    store,
    *,
    token_groups: Sequence[int],
    res: int,
) -> torch.Tensor:
    """Aggregate cross-attention over the subject-token group at ``res``.

    Returns shape ``(res, res)``. Uses the existing aggregate_cross_attn
    helper; if ``token_groups`` is empty, returns zeros.
    """
    from attention_utils import aggregate_cross_attn

    full_map = aggregate_cross_attn(store, res=res)  # (res, res, seq_len)
    if not token_groups:
        return torch.zeros(res, res, dtype=full_map.dtype, device=full_map.device)
    valid = [int(idx) for idx in token_groups if 0 < int(idx) < full_map.shape[2]]
    if not valid:
        return torch.zeros(res, res, dtype=full_map.dtype, device=full_map.device)
    return full_map[:, :, valid].mean(dim=2)
