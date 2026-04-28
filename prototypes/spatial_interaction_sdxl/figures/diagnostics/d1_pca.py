"""D1 PCA — visualize where ``e_J`` sits relative to ``span(e_A, e_B, e_empty)``.

Loads SDXL text encoders, encodes a small set of canonical pairs, and
projects the four directions ``d_A = e_A - e_empty``, ``d_B = e_B - e_empty``,
``d_J = e_J - e_empty``, ``d_PoE = d_A + d_B`` into a 2D plane built from
``(d_A, d_B)``. The orthogonal ``d_J`` component is added on a third axis
(annotated as a separate point per pair).

Used as a qualitative companion to F1: F1 reports the scalar fraction
``rho``; this figure shows the geometry that produces it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.figures._common import (
    GROUP_COLORS,
    GROUP_ORDER,
    save_fig,
    short_label,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_sdxl_models,
)
from scripts.taxonomy_manifest import GROUP_SPECS


@dataclass
class PairProjection:
    pair_slug: str
    pair: tuple[str, str]
    taxonomy_group_key: str
    coord_a: tuple[float, float]
    coord_b: tuple[float, float]
    coord_j: tuple[float, float]
    coord_poe: tuple[float, float]
    rho_pooled: float


def _project_into_basis(d: torch.Tensor, basis_a: torch.Tensor, basis_b: torch.Tensor, eps: float = 1e-8) -> tuple[float, float, float]:
    """Project ``d`` onto an orthonormalized 2D basis built from ``(basis_a, basis_b)``.

    Returns (x, y, residual_norm) where residual_norm is the magnitude of the
    component orthogonal to the 2D plane.
    """
    a = basis_a.float().flatten()
    b = basis_b.float().flatten()
    x_dir = a / (a.norm() + eps)
    # Gram–Schmidt for the second axis
    b_perp = b - (b @ x_dir) * x_dir
    y_dir = b_perp / (b_perp.norm() + eps)
    d_flat = d.float().flatten()
    x = float(d_flat @ x_dir)
    y = float(d_flat @ y_dir)
    proj = x * x_dir + y * y_dir
    residual = float((d_flat - proj).norm())
    return x, y, residual


@torch.no_grad()
def _compute_projection(
    *,
    prompt_a: str,
    prompt_b: str,
    template: str,
    models: dict,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], float, float]:
    seq_a, _ = encode_prompt_sdxl(prompt_a, models=models, device=device, dtype=dtype)
    seq_b, _ = encode_prompt_sdxl(prompt_b, models=models, device=device, dtype=dtype)
    seq_e, _ = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)
    seq_j, _ = encode_prompt_sdxl(joint_prompt(prompt_a, prompt_b, template), models=models, device=device, dtype=dtype)
    seq_a, seq_b, seq_e, seq_j = (s.squeeze(0) for s in (seq_a, seq_b, seq_e, seq_j))

    d_a = (seq_a - seq_e).mean(dim=0)  # average over tokens for visualization
    d_b = (seq_b - seq_e).mean(dim=0)
    d_j = (seq_j - seq_e).mean(dim=0)
    d_poe = d_a + d_b

    a_x, a_y, _ = _project_into_basis(d_a, d_a, d_b)
    b_x, b_y, _ = _project_into_basis(d_b, d_a, d_b)
    j_x, j_y, j_perp = _project_into_basis(d_j, d_a, d_b)
    p_x, p_y, _ = _project_into_basis(d_poe, d_a, d_b)
    rho = float(j_perp / (d_j.float().norm().item() + 1e-8))
    j_perp_value = float(j_perp)
    return (a_x, a_y), (b_x, b_y), (j_x, j_y), (p_x, p_y), rho, j_perp_value


def main() -> None:
    parser = argparse.ArgumentParser(description="D1 PCA — embedding-space geometry")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--template", default=None)
    parser.add_argument("--representative-only", action="store_true", help="Only plot one representative pair per group.")
    args = parser.parse_args()

    cfg = RunConfig()
    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype or cfg.dtype, device)
    template = args.template or cfg.synth.joint_template
    models = load_sdxl_models(model_id=args.model_id or cfg.model_id, device=device, dtype=dtype)

    projections: list[PairProjection] = []
    for spec in GROUP_SPECS:
        pairs = [spec["representative_pair"]] if args.representative_only else spec["pairs"]
        for pair in pairs:
            from scripts.taxonomy_manifest import pair_slug

            ca, cb, cj, cp, rho, _ = _compute_projection(
                prompt_a=pair[0], prompt_b=pair[1], template=template, models=models, device=device, dtype=dtype
            )
            projections.append(
                PairProjection(
                    pair_slug=pair_slug(*pair),
                    pair=tuple(pair),
                    taxonomy_group_key=spec["key"],
                    coord_a=ca,
                    coord_b=cb,
                    coord_j=cj,
                    coord_poe=cp,
                    rho_pooled=rho,
                )
            )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Left: 2D plane of (d_A, d_B) span — one pair shown via arrows + d_J markers.
    ax = axes[0]
    for proj in projections:
        color = GROUP_COLORS.get(proj.taxonomy_group_key, "gray")
        # arrow d_A
        ax.annotate("", xy=proj.coord_a, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, alpha=0.4, lw=1.0))
        # arrow d_B
        ax.annotate("", xy=proj.coord_b, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, alpha=0.4, lw=1.0))
        # d_J position (the interesting one)
        ax.scatter(*proj.coord_j, color=color, s=40, edgecolors="black", linewidths=0.5)
        # d_PoE position (small dot)
        ax.scatter(*proj.coord_poe, color=color, s=20, marker="x", alpha=0.7)

    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.axvline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("axis along $d_A$")
    ax.set_ylabel(r"axis along $d_B^{\perp d_A}$")
    ax.set_title(r"D1 PCA — $d_J$ (filled) vs $d_{PoE} = d_A + d_B$ (×)")
    # Legend: one entry per group
    for key in GROUP_ORDER:
        ax.scatter([], [], color=GROUP_COLORS.get(key), label=short_label(key), edgecolors="black")
    ax.legend(loc="best", fontsize=8)

    # Right: bar of rho per pair, sorted within group
    ax = axes[1]
    by_group: dict[str, list[PairProjection]] = {}
    for p in projections:
        by_group.setdefault(p.taxonomy_group_key, []).append(p)
    xs: list[int] = []
    rhos: list[float] = []
    colors: list[str] = []
    labels: list[str] = []
    cursor = 0
    for key in GROUP_ORDER:
        group_projs = sorted(by_group.get(key, []), key=lambda p: p.rho_pooled)
        for p in group_projs:
            xs.append(cursor)
            rhos.append(p.rho_pooled)
            colors.append(GROUP_COLORS.get(key, "gray"))
            labels.append(p.pair_slug)
            cursor += 1
        cursor += 1  # gap
    ax.bar(xs, rhos, color=colors)
    ax.set_xticks([])
    ax.set_ylabel(r"per-pair $\rho_{seq\_mean}$")
    ax.set_title("Per-pair orthogonality fraction (sorted within group)")
    ax.set_ylim(0, 1)

    fig.suptitle("D1 diagnostic — embedding-space geometry under joint template")
    save_fig(fig, Path(args.output))
    print(f"[d1_pca] wrote {args.output}")


if __name__ == "__main__":
    main()
