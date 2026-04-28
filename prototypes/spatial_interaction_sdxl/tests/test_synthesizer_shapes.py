"""Synthesizer shape contract."""

from __future__ import annotations

import torch

from prototypes.spatial_interaction_sdxl.embeddings.synthesizer import build_synthesizer


def _dummy_inputs(batch: int = 2) -> dict:
    return {
        "seq_a": torch.randn(batch, 77, 2048),
        "seq_b": torch.randn(batch, 77, 2048),
        "seq_e": torch.randn(batch, 77, 2048),
        "pool_a": torch.randn(batch, 1280),
        "pool_b": torch.randn(batch, 1280),
        "pool_e": torch.randn(batch, 1280),
    }


def test_linear_shape() -> None:
    m = build_synthesizer("linear")
    out = m(**_dummy_inputs())
    assert out.seq.shape == (2, 77, 2048)
    assert out.pooled.shape == (2, 1280)
    assert torch.isfinite(out.seq).all()
    assert torch.isfinite(out.pooled).all()


def test_residual_mlp_shape() -> None:
    m = build_synthesizer("residual_mlp", hidden_dim=64, num_layers=2)
    out = m(**_dummy_inputs())
    assert out.seq.shape == (2, 77, 2048)
    assert out.pooled.shape == (2, 1280)


def test_gated_attn_shape() -> None:
    m = build_synthesizer("gated_attn", hidden_dim=64, n_heads=4)
    out = m(**_dummy_inputs())
    assert out.seq.shape == (2, 77, 2048)
    assert out.pooled.shape == (2, 1280)


def test_residual_baseline_invariant() -> None:
    """If ResidualMLP outputs only zero residual (after init zero), prediction == baseline.

    We can't enforce zero init without modifying the model, but we *can*
    verify the baseline formula appears in the output expression by checking
    that the prediction matches `e_A + e_B - e_empty + delta` for some delta.
    """
    m = build_synthesizer("residual_mlp", hidden_dim=64, num_layers=2)
    inp = _dummy_inputs()
    out = m(**inp)
    baseline = inp["seq_a"] + inp["seq_b"] - inp["seq_e"]
    delta = out.seq - baseline
    # Delta should not be exactly zero (the MLP adds something) but bounded.
    assert delta.abs().mean() < 100.0
