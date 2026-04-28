"""Sanity contracts for the overlap-loss family."""

from __future__ import annotations

import torch

from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    AttentionOverlapLoss,
    coverage_penalty,
    iou_soft,
    js_divergence,
    mass_overlap,
)


def test_iou_identity_one() -> None:
    m = torch.rand(8, 8) + 0.1
    assert torch.isclose(iou_soft(m, m), torch.tensor(1.0), atol=1e-3)


def test_iou_disjoint_zero() -> None:
    a = torch.zeros(8, 8)
    a[:4, :] = 1.0
    b = torch.zeros(8, 8)
    b[4:, :] = 1.0
    assert iou_soft(a, b).item() < 1e-3


def test_overlap_grad_flows() -> None:
    a = torch.rand(8, 8, requires_grad=True)
    b = torch.rand(8, 8, requires_grad=True)
    loss = iou_soft(a, b)
    loss.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()


def test_js_in_unit_interval() -> None:
    a = torch.rand(8, 8)
    b = torch.rand(8, 8)
    val = js_divergence(a, b)
    assert 0.0 <= val.item() <= 1.0 + 1e-4


def test_mass_overlap_identity_one() -> None:
    m = torch.rand(8, 8) + 0.1
    assert mass_overlap(m, m).item() > 0.99


def test_coverage_penalty_negative_or_zero_for_uniform() -> None:
    """Uniform map has *highest* entropy, so penalty (= -entropy) is most negative."""
    uniform = torch.full((8, 8), 1.0 / 64)
    peaked = torch.zeros(8, 8)
    peaked[0, 0] = 1.0
    assert coverage_penalty(uniform).item() < coverage_penalty(peaked).item()


def test_composite_loss_callable() -> None:
    fn = AttentionOverlapLoss(overlap="iou_soft", coverage_weight=0.05, anchor_weight=0.1)
    a = torch.rand(8, 8, requires_grad=True)
    b = torch.rand(8, 8, requires_grad=True)
    latents = torch.randn(1, 4, 8, 8, requires_grad=True)
    latents_orig = latents.detach().clone()
    loss = fn(a, b, latents=latents, latents_orig=latents_orig, sigma_t=0.5)
    loss.backward()
    assert torch.isfinite(loss).item()
