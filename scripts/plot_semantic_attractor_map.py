#!/usr/bin/env python3
"""Empirical semantic attractor map: four-variant composite figure.

Variants
--------
A  2D UMAP scatter of CLIP embeddings with KDE mono-basin overlay and
   per-seed displacement lines connecting mono to PoE endpoints.
B  Per-group fraction of PoE endpoints falling inside the mono KDE basin.
C  Per-step CLIP cosine distance between mono and PoE over denoising (G1/G4/G6).
D  Terminal CLIP cosine distance violin + jitter per group.

Bottom strip: representative endpoint images (mono / PoE, seed 42, all 6 groups).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import umap

# Local imports — scripts dir must be on path first
sys.path.insert(0, str(Path(__file__).parent))

from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
)
from plot_interaction_gap_figure_chain import (
    _add_endpoint_rows,
    _find_endpoint,
    _imshow_bordered,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Old G6 pair slugs from a superseded experiment — excluded everywhere.
# The paper's G6 uses: a_cat__x__a_dog, a_cat__x__a_horse, a_cat__x__a_lion,
# a_cow__x__a_horse, a_dog__x__a_horse, a_lion__x__a_dog, a_lion__x__a_horse,
# a_mug__x__a_wine_glass, a_tiger__x__a_dog, a_wolf__x__a_horse
_OLD_G6_SLUGS = frozenset([
    "a_convertible__x__a_roadster", "a_coupe__x__a_sedan", "a_fox__x__a_wolf",
    "a_goose__x__a_swan", "a_leopard__x__a_cheetah", "a_lion__x__a_leopard",
    "a_pickup_truck__x__an_suv", "a_raven__x__a_crow", "a_sedan__x__an_suv",
    "a_wolf__x__a_husky",
])

REGIME_BOUNDARIES = [1.5, 3.5]
REGIME_LABEL_MIDPOINTS = [0.5, 2.5, 4.5]
REGIME_LABELS = ["Regime A\n(negligible)", "Regime B\n(structured)", "Regime C\n(complex)"]
REGIME_DIVIDER_KW = dict(color="#CCCCCC", linewidth=1.4, linestyle="--", zorder=0)

MONO_MARKER = "*"
MONO_SIZE = 90
POE_MARKER = "o"
POE_SIZE = 22
DISPLACEMENT_ALPHA = 0.22
DISPLACEMENT_LW = 0.55
KDE_FILL_COLOR = "#AAAAAA"
KDE_FILL_ALPHA = 0.22
KDE_LINE_COLOR = "#666666"
KDE_LINE_WIDTH = 1.2

VARIANT_C_GROUPS = [
    "group1_cooccurrence",
    "group4_dual_object_composition",
    "group6_coherent_collision",
]

FIGURE_CAPTION = (
    "Empirical semantic attractor map for PoE multi-concept generation failure. "
    "\\textbf{(A)} 2D UMAP projection (cosine metric, $n_{\\mathrm{neighbors}}=30$) of "
    "CLIP ViT-B/32 embeddings of all mono-condition and PoE-condition terminal images "
    "across six taxonomy groups (300 each). "
    "Star markers (\\large★) denote monolithic endpoints; circles (\\bullet) denote PoE. "
    "Coloured lines show displacement from mono to PoE for each matched pair-seed. "
    "The grey filled region is the 80th-percentile KDE confidence basin of monolithic "
    "endpoints, representing semantically successful joint generation. "
    "G1--G2 (Regime A) cluster inside the basin; G5--G6 (Regime C) disperse outward. "
    "\\textbf{(B)} Fraction of PoE endpoints inside the mono KDE basin per group, "
    "averaged over pairs; error bars = s.d. across pairs. "
    "\\textbf{(C)} Per-step CLIP cosine distance between matched mono and PoE Tweedie "
    "estimates over 50 denoising steps for G1, G4, and G6. "
    "\\textbf{(D)} Terminal CLIP cosine distance (mono vs PoE) per group. "
    "Bottom: representative mono (top) and PoE (bottom) endpoints at seed 42."
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings-npy",   required=True,
                   help="clip_embeddings.npy — shape (1500, 768) float32")
    p.add_argument("--embeddings-index", required=True,
                   help="clip_embeddings_index.json — 1500 index records")
    p.add_argument("--pair-summary",     required=True,
                   help="reference_gap_pair_summary.json — 300 records with pair_dir")
    p.add_argument("--pilot-dir",        required=True,
                   help="Root of pilot_5seeds/ for endpoint images")
    p.add_argument("--interaction-dir",  required=True,
                   help="Root of pilot_5seeds_interaction/ for traj_cosdist_*.npy")
    p.add_argument("--output-dir",       required=True,
                   help="Directory to write output PNGs")
    p.add_argument("--seed",   type=int, default=42,
                   help="Seed used for the endpoint image strip (default: 42)")
    p.add_argument("--kde-pct", type=float, default=80.0,
                   help="Percentile for in-basin KDE threshold (default: 80)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_embeddings(
    npy_path: Path,
    index_path: Path,
) -> tuple[np.ndarray, list[dict]]:
    """Load pre-computed CLIP embeddings and their index."""
    embeddings = np.load(str(npy_path))
    records: list[dict] = json.loads(index_path.read_text())
    assert embeddings.shape[0] == len(records), (
        f"Shape mismatch: {embeddings.shape[0]} embeddings vs {len(records)} index records"
    )
    # Filter out old G6 slugs — they are from a superseded experiment
    records = [r for r in records if r["pair_slug"] not in _OLD_G6_SLUGS]
    return embeddings, records


def load_pair_summary(json_path: Path) -> list[dict]:
    records = json.loads(json_path.read_text())
    return [r for r in records if r["pair_slug"] not in _OLD_G6_SLUGS]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def umap_2d(matrix: np.ndarray) -> np.ndarray:
    """Project N x D matrix to N x 2 via UMAP with cosine metric.

    Fitted on all 1500 embeddings so all conditions share one projection space.
    Fixed random_state=42 for reproducibility.
    """
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
        low_memory=False,
    )
    coords = reducer.fit_transform(matrix)
    return coords.astype(np.float32)


def build_kde_basin(
    mono_coords: np.ndarray,
    pct: float = 80.0,
) -> tuple[gaussian_kde, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit KDE on mono 2D coords and build meshgrid for contourf.

    Returns (kde, threshold, xx, yy, zz).
    A point is 'in-basin' iff kde(point) >= threshold,
    which means ~pct% of mono training points satisfy this by construction.
    """
    kde = gaussian_kde(mono_coords.T)
    density_at_mono = kde(mono_coords.T)
    threshold = float(np.percentile(density_at_mono, 100.0 - pct))

    margin = 0.5
    x0, x1 = mono_coords[:, 0].min() - margin, mono_coords[:, 0].max() + margin
    y0, y1 = mono_coords[:, 1].min() - margin, mono_coords[:, 1].max() + margin
    xx, yy = np.meshgrid(np.linspace(x0, x1, 80), np.linspace(y0, y1, 80))
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return kde, threshold, xx, yy, zz


def in_basin_mask(
    kde: gaussian_kde,
    threshold: float,
    query_coords: np.ndarray,
) -> np.ndarray:
    """Boolean mask: True if kde density at query point >= threshold."""
    return kde(query_coords.T) >= threshold


# ---------------------------------------------------------------------------
# Shared annotation helper
# ---------------------------------------------------------------------------

def _add_regime_dividers(
    ax: plt.Axes,
    draw_labels: bool = True,
    fontsize: int = 8,
) -> None:
    """Draw dashed vertical regime-boundary lines and optional text labels."""
    for x in REGIME_BOUNDARIES:
        ax.axvline(x=x, **REGIME_DIVIDER_KW)
    if draw_labels:
        y_top = ax.get_ylim()[1]
        for xm, lbl in zip(REGIME_LABEL_MIDPOINTS, REGIME_LABELS):
            ax.text(
                xm, y_top * 0.97, lbl,
                ha="center", va="top",
                fontsize=fontsize, color="#999999",
                style="italic",
            )


# ---------------------------------------------------------------------------
# Variant A — Displacement-coloured semantic attractor map
# ---------------------------------------------------------------------------

def render_variant_A(
    ax: plt.Axes,
    fig: plt.Figure,
    all_coords: np.ndarray,
    embeddings: np.ndarray,
    records: list[dict],
) -> None:
    """Colour every PoE point by its cosine distance from its matched mono endpoint.

    Mono points are grey anchors. PoE points are coloured on a blue→red
    continuous scale (blue = near mono = success, red = far = failure).
    Thin grey lines connect each matched (mono, PoE) pair.
    The success/failure threshold is the 75th percentile of G1 distances
    (the empirical noise floor from our easiest group).
    """
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize

    lookup: dict[tuple, int] = {
        (r["pair_slug"], r["seed"], r["condition"]): r["row"]
        for r in records
    }

    # Compute cosine distances and collect matched pairs
    mono_recs = [r for r in records if r["condition"] == "mono"]
    pairs = []   # (mono_row, poe_row, cosine_dist, group_key, pair_slug, seed)
    for r in mono_recs:
        poe_key = (r["pair_slug"], r["seed"], "poe")
        if poe_key not in lookup:
            continue
        sim = float(np.dot(embeddings[r["row"]], embeddings[lookup[poe_key]]))
        pairs.append((r["row"], lookup[poe_key],
                      1.0 - sim, r["taxonomy_group_key"],
                      r["pair_slug"], r["seed"]))

    dists = np.array([p[2] for p in pairs], dtype=np.float32)

    # Success threshold: 75th pct of G1 distances (empirical noise floor)
    g1_dists = [p[2] for p in pairs if p[3] == "group1_cooccurrence"]
    success_threshold = float(np.percentile(g1_dists, 75)) if g1_dists else 0.15

    # Colormap: blue (0) → white (threshold) → red (max)
    cmap = cm.RdYlBu_r
    norm = Normalize(vmin=0.0, vmax=float(np.percentile(dists, 98)))

    # Build shared meshgrid spanning all mono points
    margin = 1.0
    grid_n = 80
    all_mono_coords = all_coords[[r["row"] for r in mono_recs]]
    x0 = all_mono_coords[:, 0].min() - margin
    x1 = all_mono_coords[:, 0].max() + margin
    y0 = all_mono_coords[:, 1].min() - margin
    y1 = all_mono_coords[:, 1].max() + margin
    xx, yy = np.meshgrid(np.linspace(x0, x1, grid_n), np.linspace(y0, y1, grid_n))
    grid_pts = np.vstack([xx.ravel(), yy.ravel()])

    from matplotlib.lines import Line2D
    group_contour_handles = []

    # --- Single success basin: all mono points together ---
    kde_mono = gaussian_kde(all_mono_coords.T, bw_method=0.25)
    zz_mono = kde_mono(grid_pts).reshape(xx.shape)
    mono_level = float(np.percentile(kde_mono(all_mono_coords.T), 20))  # 80th-pct basin
    ax.contourf(xx, yy, zz_mono, levels=[mono_level, zz_mono.max()],
                colors=["#888888"], alpha=0.12, zorder=1)
    ax.contour(xx, yy, zz_mono, levels=[mono_level],
               colors=["#555555"], linewidths=2.0, linestyles=["--"], alpha=0.80, zorder=2)
    group_contour_handles.append(
        Line2D([0], [0], color="#555555", linewidth=2.0, linestyle="--",
               label="mono success basin (80th pct)"))

    # --- Per-group PoE failure contours ---
    poe_recs = [r for r in records if r["condition"] == "poe"]
    for group_key in GROUP_ORDER:
        grp_poe = [r for r in poe_recs if r["taxonomy_group_key"] == group_key]
        if len(grp_poe) < 5:
            continue
        gc = all_coords[[r["row"] for r in grp_poe]]
        try:
            kde_g = gaussian_kde(gc.T, bw_method=0.35)
        except np.linalg.LinAlgError:
            continue
        zz = kde_g(grid_pts).reshape(xx.shape)
        level = float(np.percentile(kde_g(gc.T), 25))  # encloses ~75% of group's PoE points
        color = GROUP_COLOR_BY_KEY[group_key]
        short = GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " ")
        ax.contour(xx, yy, zz, levels=[level],
                   colors=[color], linewidths=1.4, alpha=0.75, zorder=2)
        ax.contourf(xx, yy, zz, levels=[level, zz.max()],
                    colors=[color], alpha=0.06, zorder=1)
        group_contour_handles.append(
            Line2D([0], [0], color=color, linewidth=1.6, label=f"PoE — {short}"))

    # Draw displacement lines (behind points, above contour fills)
    for mono_row, poe_row, dist, gk, ps, seed in pairs:
        m_xy = all_coords[mono_row]
        p_xy = all_coords[poe_row]
        ax.plot([m_xy[0], p_xy[0]], [m_xy[1], p_xy[1]],
                color="#AAAAAA", alpha=0.30, linewidth=0.5, zorder=3)

    # Mono points — grey anchors (all groups, same appearance)
    mono_idx = [r["row"] for r in mono_recs]
    ax.scatter(all_coords[mono_idx, 0], all_coords[mono_idx, 1],
               s=30, c="#888888", marker="*",
               alpha=0.70, edgecolors="white", linewidths=0.3, zorder=4,
               label="mono (all groups)")

    # PoE points — coloured by displacement magnitude
    poe_coords = all_coords[[p[1] for p in pairs]]
    sc = ax.scatter(poe_coords[:, 0], poe_coords[:, 1],
                    s=POE_SIZE, c=dists, cmap=cmap, norm=norm,
                    marker=POE_MARKER, alpha=0.85,
                    edgecolors="none", linewidths=0, zorder=5)

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("CLIP cosine dist  (PoE vs mono)", fontsize=8)
    cbar.ax.axhline(success_threshold, color="#222222",
                    linewidth=1.5, linestyle="--")
    cbar.ax.text(1.05, success_threshold / norm.vmax,
                 f"G1 p75\n({success_threshold:.2f})",
                 transform=cbar.ax.transAxes,
                 fontsize=6.5, va="center", color="#333333")

    from matplotlib.lines import Line2D
    legend_handles = [
        plt.scatter([], [], s=30, c="#888888", marker="*",
                    label="mono (success reference)"),
        plt.scatter([], [], s=POE_SIZE, c="steelblue", marker="o",
                    label="PoE — low displacement (success)"),
        plt.scatter([], [], s=POE_SIZE, c="crimson", marker="o",
                    label="PoE — high displacement (failure)"),
    ] + group_contour_handles
    ax.legend(fontsize=8, frameon=False, loc="upper left", handles=legend_handles)
    ax.set_title(
        "Semantic Attractor Map — PoE Displacement from Mono (success reference)\n"
        "Blue PoE = near mono  |  Red PoE = far from mono",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlabel("UMAP 1 (CLIP cosine, n_neighbors=30)", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.grid(alpha=0.10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Variant B — In-basin fraction bar chart
# ---------------------------------------------------------------------------

def render_variant_B(
    ax: plt.Axes,
    all_coords: np.ndarray,
    records: list[dict],
    kde: gaussian_kde,
    threshold: float,
) -> None:
    poe_records = [r for r in records if r["condition"] == "poe"]
    group_means, group_stds, group_colors = [], [], []

    for group_key in GROUP_ORDER:
        grp = [r for r in poe_records if r["taxonomy_group_key"] == group_key]
        pair_slugs = sorted(set(r["pair_slug"] for r in grp))
        pair_fracs = []
        for ps in pair_slugs:
            pair_recs = [r for r in grp if r["pair_slug"] == ps]
            coords = all_coords[[r["row"] for r in pair_recs]]
            pair_fracs.append(float(in_basin_mask(kde, threshold, coords).mean()))
        group_means.append(float(np.mean(pair_fracs)) if pair_fracs else 0.0)
        group_stds.append(float(np.std(pair_fracs)) if pair_fracs else 0.0)
        group_colors.append(GROUP_COLOR_BY_KEY[group_key])

    xs = np.arange(len(GROUP_ORDER))
    ax.bar(xs, group_means, color=group_colors, alpha=0.82,
           yerr=group_stds,
           error_kw=dict(elinewidth=1.2, capsize=3, ecolor="#444444"),
           zorder=2)
    ax.axhline(1.0, color="#AAAAAA", linewidth=0.8, linestyle=":", zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " ") for g in GROUP_ORDER],
        rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Fraction of PoE in mono basin", fontsize=9)
    ax.set_title("In-Basin Fraction of PoE Endpoints", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _add_regime_dividers(ax, draw_labels=True, fontsize=7)


# ---------------------------------------------------------------------------
# Variant C — Trajectory cosine distance commitment plot
# ---------------------------------------------------------------------------

def load_traj_cosdist_for_group(
    pair_summary: list[dict],
    interaction_dir: Path,
    group_key: str,
) -> dict[str, np.ndarray]:
    """Load traj_cosdist_mono_poe_t.npy for all pair-seeds in a group.

    Returns {pair_slug: ndarray of shape (n_seeds, 50)}.
    """
    grp = [r for r in pair_summary if r["taxonomy_group_key"] == group_key]
    trajs_by_slug: dict[str, list[np.ndarray]] = defaultdict(list)
    for rec in grp:
        npy = interaction_dir / rec["pair_dir"] / "grid_assets/interaction_gap/traj_cosdist_mono_poe_t.npy"
        if npy.exists():
            trajs_by_slug[rec["pair_slug"]].append(
                np.load(str(npy)).astype(np.float32))
    return {ps: np.stack(arrs, axis=0) for ps, arrs in trajs_by_slug.items()}


def render_variant_C(
    ax: plt.Axes,
    pair_summary: list[dict],
    interaction_dir: Path,
) -> None:
    """All three regime-representative groups overlaid on a single axes."""
    steps = np.arange(50)
    for group_key in VARIANT_C_GROUPS:
        color = GROUP_COLOR_BY_KEY[group_key]
        short = GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " ")
        trajs = load_traj_cosdist_for_group(pair_summary, interaction_dir, group_key)

        if not trajs:
            continue

        # Individual pair-mean traces (thin, transparent)
        for arr in trajs.values():
            ax.plot(steps, arr.mean(axis=0),
                    color=color, alpha=0.15, linewidth=0.8, zorder=1)

        # Group mean ± std
        all_trajs = np.concatenate(list(trajs.values()), axis=0)
        g_mean = all_trajs.mean(axis=0)
        g_std = all_trajs.std(axis=0)
        ax.plot(steps, g_mean, color=color, linewidth=2.4, zorder=3, label=short)
        ax.fill_between(steps, g_mean - g_std, g_mean + g_std,
                        color=color, alpha=0.18, zorder=2)

    ax.set_xlim(0, 49)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Denoising step", fontsize=9)
    ax.set_ylabel("CLIP cosine dist (mono vs PoE)", fontsize=9)
    ax.set_title(
        "Trajectory Commitment — CLIP Cosine Distance Over Denoising Steps",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.10)


# ---------------------------------------------------------------------------
# Variant D — Cosine distance violin + jitter
# ---------------------------------------------------------------------------

def render_variant_D(
    ax: plt.Axes,
    embeddings: np.ndarray,
    records: list[dict],
) -> None:
    lookup: dict[tuple, int] = {
        (r["pair_slug"], r["seed"], r["condition"]): r["row"]
        for r in records
    }
    rng = np.random.default_rng(42)
    group_dists: list[np.ndarray] = []

    for group_key in GROUP_ORDER:
        mono_recs = [r for r in records
                     if r["condition"] == "mono" and r["taxonomy_group_key"] == group_key]
        dists = []
        for r in mono_recs:
            poe_key = (r["pair_slug"], r["seed"], "poe")
            if poe_key in lookup:
                sim = float(np.dot(embeddings[r["row"]], embeddings[lookup[poe_key]]))
                dists.append(1.0 - sim)
        group_dists.append(np.array(dists, dtype=np.float32))

    # Violin
    xs = list(range(len(GROUP_ORDER)))
    safe = [d if len(d) > 1 else np.array([0.0, 0.0]) for d in group_dists]
    parts = ax.violinplot(safe, positions=xs, showmeans=True, showextrema=False)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(GROUP_COLOR_BY_KEY[GROUP_ORDER[i]])
        body.set_edgecolor(GROUP_COLOR_BY_KEY[GROUP_ORDER[i]])
        body.set_alpha(0.38)
    if "cmeans" in parts:
        parts["cmeans"].set_color("#222222")
        parts["cmeans"].set_linewidth(1.6)

    # Jitter scatter overlay
    for i, (dists_arr, group_key) in enumerate(zip(group_dists, GROUP_ORDER)):
        if len(dists_arr) == 0:
            continue
        jitter = rng.uniform(-0.08, 0.08, size=len(dists_arr))
        ax.scatter(np.full(len(dists_arr), i) + jitter, dists_arr,
                   color=GROUP_COLOR_BY_KEY[group_key],
                   s=9, alpha=0.55, edgecolors="none", linewidths=0, zorder=3)

    ax.set_xticks(xs)
    ax.set_xticklabels(
        [GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " ") for g in GROUP_ORDER],
        rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("CLIP cosine distance\n(mono vs PoE terminal)", fontsize=9)
    ax.set_title("Endpoint Displacement Magnitude", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(bottom=0)
    _add_regime_dividers(ax, draw_labels=True, fontsize=7)


# ---------------------------------------------------------------------------
# Composite figure assembly
# ---------------------------------------------------------------------------

def build_composite_figure(
    embeddings: np.ndarray,
    records: list[dict],
    pair_summary: list[dict],
    pilot_dir: Path,
    interaction_dir: Path,
    seed: int,
    kde_pct: float,
    out_path: Path,
) -> None:
    # Shared UMAP — fit on all 1500 embeddings so all conditions share one projection space
    print("Fitting UMAP on 1500 embeddings (cosine metric, n_neighbors=30)...")
    all_coords = umap_2d(embeddings)

    # KDE basin from all mono endpoints
    mono_idx = [r["row"] for r in records if r["condition"] == "mono"]
    mono_coords = all_coords[mono_idx]
    kde, threshold, xx, yy, zz = build_kde_basin(mono_coords, pct=kde_pct)

    fig = plt.figure(figsize=(15, 18))
    outer = gridspec.GridSpec(4, 1, figure=fig,
                              height_ratios=[4, 2.5, 2, 2.5],
                              hspace=0.42)

    # Row 0: Variant A
    ax_A = fig.add_subplot(outer[0])
    render_variant_A(ax_A, fig, all_coords, embeddings, records)

    # Row 1: Variant B (left) + Variant D (right)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1],
                                            width_ratios=[1.1, 1.0], wspace=0.35)
    ax_B = fig.add_subplot(row1[0])
    ax_D = fig.add_subplot(row1[1])
    render_variant_B(ax_B, all_coords, records, kde, threshold)
    render_variant_D(ax_D, embeddings, records)

    # Row 2: Variant C — single overlaid axes for G1, G4, G6
    ax_C = fig.add_subplot(outer[2])
    render_variant_C(ax_C, pair_summary, interaction_dir)

    # Row 3: Endpoint image strip
    _add_endpoint_rows(fig, outer[3], pilot_dir, seed)

    fig.suptitle("Empirical Semantic Attractor Map", fontsize=14, fontweight="bold", y=0.997)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    embeddings_npy = Path(args.embeddings_npy).expanduser().resolve()
    embeddings_index = Path(args.embeddings_index).expanduser().resolve()
    pair_summary_path = Path(args.pair_summary).expanduser().resolve()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    interaction_dir = Path(args.interaction_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    embeddings, records = load_embeddings(embeddings_npy, embeddings_index)
    pair_summary = load_pair_summary(pair_summary_path)

    out_path = out_dir / "semantic_attractor_map_composite.png"
    build_composite_figure(
        embeddings=embeddings,
        records=records,
        pair_summary=pair_summary,
        pilot_dir=pilot_dir,
        interaction_dir=interaction_dir,
        seed=args.seed,
        kde_pct=args.kde_pct,
        out_path=out_path,
    )

    caption_path = out_dir / "semantic_attractor_map_caption.json"
    caption_path.write_text(json.dumps(
        {"caption": FIGURE_CAPTION, "output": str(out_path)}, indent=2))
    print(f"Caption: {caption_path}")


if __name__ == "__main__":
    main()
