"""Shared helpers for the F1-F8 figure scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from prototypes.spatial_interaction_sdxl.diagnostics.shared import group_short_label

GROUP_ORDER = [
    "group1_cooccurrence",
    "group2_factorization",
    "group3_role_separable_object_scene",
    "group4_dual_object_composition",
    "group5_concept_prior_entanglement",
    "group6_coherent_collision",
]

GROUP_COLORS = {
    "group1_cooccurrence": "#4878CF",
    "group2_factorization": "#6ACC65",
    "group3_role_separable_object_scene": "#4BAE73",
    "group4_dual_object_composition": "#F5A623",
    "group5_concept_prior_entanglement": "#B279A2",
    "group6_coherent_collision": "#D7191C",
}


def short_label(group_key: str) -> str:
    return group_short_label(group_key)


def save_fig(fig: plt.Figure, path: Path, *, dpi: int = 200) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
