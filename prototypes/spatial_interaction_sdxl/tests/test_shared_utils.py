"""Unit tests for diagnostics/shared.py helpers."""

from __future__ import annotations

import torch

from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    cosine,
    group_short_label,
    projection_fraction,
    variance_explained,
)


def test_cosine_self_one() -> None:
    a = torch.tensor([1.0, 2.0, 3.0])
    assert abs(cosine(a, a) - 1.0) < 1e-5


def test_cosine_opposite_minus_one() -> None:
    a = torch.tensor([1.0, 2.0, 3.0])
    assert abs(cosine(a, -a) + 1.0) < 1e-5


def test_variance_explained_self_one() -> None:
    a = torch.randn(10)
    assert abs(variance_explained(a, a) - 1.0) < 1e-5


def test_variance_explained_zero() -> None:
    a = torch.randn(10)
    assert abs(variance_explained(a, torch.zeros_like(a))) < 1e-5


def test_projection_fraction_in_range() -> None:
    d = torch.randn(20)
    t = torch.randn(20)
    val = projection_fraction(d, t)
    assert 0.0 <= val <= 1.0


def test_group_short_label_known_keys() -> None:
    assert group_short_label("group6_coherent_collision") == "G6"
    assert group_short_label("group1_cooccurrence") == "G1"
    assert group_short_label("group4_dual_object_composition") == "G4"
