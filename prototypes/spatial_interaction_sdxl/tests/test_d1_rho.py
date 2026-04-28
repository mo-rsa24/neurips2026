"""Unit tests for D1 orthogonality math (no SDXL needed)."""

from __future__ import annotations

import torch

from prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality import (
    _frob_orthogonality,
    _pooled_orthogonality,
    _project_orthogonal_residual,
)


def test_in_span_residual_is_zero() -> None:
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0])
    target = a + b  # in span
    residual = _project_orthogonal_residual(target, [a, b])
    assert residual.norm().item() < 1e-4


def test_orthogonal_residual_is_target() -> None:
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0])
    target = torch.tensor([0.0, 0.0, 1.0])  # orthogonal to span
    residual = _project_orthogonal_residual(target, [a, b])
    assert torch.allclose(residual, target, atol=1e-4)


def test_pooled_orthogonality_in_span_zero() -> None:
    d_a = torch.tensor([1.0, 0.0])
    d_b = torch.tensor([0.0, 1.0])
    d_J = d_a + d_b
    assert _pooled_orthogonality(d_J, d_a, d_b) < 1e-3


def test_pooled_orthogonality_full_one() -> None:
    d_a = torch.tensor([1.0, 0.0, 0.0])
    d_b = torch.tensor([0.0, 1.0, 0.0])
    d_J = torch.tensor([0.0, 0.0, 1.0])
    rho = _pooled_orthogonality(d_J, d_a, d_b)
    assert abs(rho - 1.0) < 1e-3


def test_frob_orthogonality_full_one_for_orthogonal_matrices() -> None:
    a = torch.zeros(4, 8)
    a[0, 0] = 1.0
    b = torch.zeros(4, 8)
    b[1, 1] = 1.0
    j = torch.zeros(4, 8)
    j[2, 2] = 1.0  # orthogonal to a, b
    rho = _frob_orthogonality(j, [a, b])
    assert abs(rho - 1.0) < 1e-3
