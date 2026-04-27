"""Lightweight semantic-audit plots.

These are supporting utilities for the legacy semantic_* routes in
`plot_gap_analysis.py`. They are intentionally lightweight and rely on the
joint-probe audit already present in the bundle.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from semantic_baseline_common import build_audit_from_joint_probe_file, resolve_joint_probe_path
except ImportError:
    from scripts.semantic_baseline_common import build_audit_from_joint_probe_file, resolve_joint_probe_path

try:
    from taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER
except ImportError:
    from scripts.taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER

try:
    from plots.utils import hide_top_right, save_fig
except ImportError:
    from utils import hide_top_right, save_fig


def _load_audit(data_dir: Path) -> dict:
    path = resolve_joint_probe_path(data_dir)
    if not path.exists():
        return {"pair_summaries": [], "seed_summaries": []}
    return build_audit_from_joint_probe_file(path)


def _placeholder(out_path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, transform=ax.transAxes)
    save_fig(fig, out_path)


def plot_monolithic_semantic_audit(data_dir: Path, out_dir: Path) -> None:
    audit = _load_audit(data_dir)
    pair_rows = audit.get("pair_summaries", [])
    if not pair_rows:
        _placeholder(out_dir / "semantic_audit_monolithic.png", "Monolithic semantic audit", "No joint-probe audit found.")
        return
    df = pd.DataFrame(pair_rows)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    grouped = (
        df.groupby("taxonomy_group_key")["semantic_pass_rate"]
        .mean()
        .reindex([g for g in GROUP_ORDER if g in df["taxonomy_group_key"].values])
    )
    ax.bar(range(len(grouped)), grouped.values, color="#4E79A7", alpha=0.85)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([GROUP_LABEL_BY_KEY.get(k, k) for k in grouped.index], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Monolithic semantic pass rate", fontsize=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Monolithic semantic audit by taxonomy group", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    hide_top_right(ax)
    fig.tight_layout()
    save_fig(fig, out_dir / "semantic_audit_monolithic.png")


def plot_pair_retention_summary(data_dir: Path, out_dir: Path) -> None:
    audit = _load_audit(data_dir)
    pair_rows = audit.get("pair_summaries", [])
    if not pair_rows:
        _placeholder(out_dir / "semantic_pair_retention_summary.png", "Pair retention summary", "No joint-probe audit found.")
        return
    df = pd.DataFrame(pair_rows)
    retained = int((df["semantic_pass_rate"] >= 0.75).sum())
    total = int(len(df))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.axis("off")
    ax.set_title("Semantic pair retention summary", fontsize=12, fontweight="bold")
    ax.text(0.5, 0.62, f"{retained} / {total}", ha="center", va="center", fontsize=24, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.38, "pairs pass the monolithic semantic gate", ha="center", va="center", fontsize=11, transform=ax.transAxes)
    save_fig(fig, out_dir / "semantic_pair_retention_summary.png")


def plot_semantic_pass_rate_comparison(data_dir: Path, out_dir: Path) -> None:
    path = resolve_joint_probe_path(data_dir)
    if not path.exists():
        _placeholder(out_dir / "semantic_pass_rate_comparison.png", "Semantic pass-rate comparison", "No joint-probe audit found.")
        return
    payload = json.loads(path.read_text())
    image_scores = payload.get("image_scores", []) if isinstance(payload, dict) else payload
    df = pd.DataFrame(image_scores)
    if df.empty or "condition" not in df.columns:
        _placeholder(out_dir / "semantic_pass_rate_comparison.png", "Semantic pass-rate comparison", "Joint-probe image scores are unavailable.")
        return
    mono = df[df["condition"] == "mono"].groupby("pair_slug")["semantic_pass"].mean()
    poe = df[df["condition"] == "poe"].groupby("pair_slug")["semantic_pass"].mean()
    shared = sorted(set(mono.index) & set(poe.index))
    if not shared:
        _placeholder(out_dir / "semantic_pass_rate_comparison.png", "Semantic pass-rate comparison", "Need both mono and PoE image scores.")
        return
    mono_mean = float(mono.loc[shared].mean())
    poe_mean = float(poe.loc[shared].mean())
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.bar([0, 1], [mono_mean, poe_mean], color=["#E15759", "#F28E2B"], alpha=0.88)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Monolithic", "PoE"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Semantic pass rate", fontsize=10)
    ax.set_title("Monolithic vs PoE semantic pass rate", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    hide_top_right(ax)
    fig.tight_layout()
    save_fig(fig, out_dir / "semantic_pass_rate_comparison.png")


def plot_group34_boundary_audit(data_dir: Path, out_dir: Path) -> None:
    audit = _load_audit(data_dir)
    pair_rows = audit.get("pair_summaries", [])
    if not pair_rows:
        _placeholder(out_dir / "semantic_group34_boundary_audit.png", "Group 3 vs Group 4 boundary audit", "No joint-probe audit found.")
        return
    df = pd.DataFrame(pair_rows)
    keep = df[df["taxonomy_group_key"].isin(["group3_role_separable_object_scene", "group4_dual_object_composition"])]
    if keep.empty:
        _placeholder(out_dir / "semantic_group34_boundary_audit.png", "Group 3 vs Group 4 boundary audit", "No Group 3/4 rows found.")
        return
    grouped = keep.groupby("taxonomy_group_key")["semantic_pass_rate"].mean()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(range(len(grouped)), grouped.values, color=["#4BAE73", "#F5A623"], alpha=0.88)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([GROUP_LABEL_BY_KEY.get(k, k) for k in grouped.index], rotation=10, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Monolithic semantic pass rate", fontsize=10)
    ax.set_title("Group 3 vs Group 4 semantic boundary audit", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    hide_top_right(ax)
    fig.tight_layout()
    save_fig(fig, out_dir / "semantic_group34_boundary_audit.png")


def plot_semantic_filter_robustness(df_term_full, df_traj_full, df_term_qualified, df_traj_qualified, out_dir: Path) -> None:
    full_gap = float(df_term_full["d_T_mono"].mean()) if not df_term_full.empty else np.nan
    qual_gap = float(df_term_qualified["d_T_mono"].mean()) if not df_term_qualified.empty else np.nan
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.bar([0, 1], [full_gap, qual_gap], color=["#9AA0A6", "#E15759"], alpha=0.88)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Full", "Qualified"])
    ax.set_ylabel("Mean $d_T^{mono}$", fontsize=10)
    ax.set_title("Semantic filter robustness", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    hide_top_right(ax)
    fig.tight_layout()
    save_fig(fig, out_dir / "semantic_filter_robustness.png")
