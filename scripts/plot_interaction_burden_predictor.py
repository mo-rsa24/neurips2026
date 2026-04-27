#!/usr/bin/env python3
"""Interaction Burden as PoE Failure Predictor.

Two-panel figure + two image strip rows:
  Row 0 (tall): UMAP scatter — mono grey stars (unified basin), PoE coloured by Gamma^ref
                per-group PoE KDE contours, vertical threshold on colorbar
  Row 1:        Per-pair scatter — Gamma^ref (x) vs CLIP cosine dist (y),
                coloured by group, threshold vertical line
  Row 2:        Endpoint image strip — mono (top sub-row)
  Row 3:        Endpoint image strip — poe  (bottom sub-row)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, spearmanr
import umap

sys.path.insert(0, str(Path(__file__).parent))
from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
)
from plot_interaction_gap_figure_chain import (
    _add_endpoint_rows,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

THRESHOLD_PCT = 90          # G1 p90 as the "reliability ceiling"
MONO_MARKER_SIZE = 30
POE_MARKER_SIZE  = 20

# G6 pairs that were computed in the OLD interaction-gap run (wrong experiment).
# The paper's G6 uses a_cat__x__a_dog etc. — those have no gamma yet.
# Filter these out everywhere so they never appear in any figure.
_OLD_G6_SLUGS = frozenset([
    "a_convertible__x__a_roadster",
    "a_coupe__x__a_sedan",
    "a_fox__x__a_wolf",
    "a_goose__x__a_swan",
    "a_leopard__x__a_cheetah",
    "a_lion__x__a_leopard",
    "a_pickup_truck__x__an_suv",
    "a_raven__x__a_crow",
    "a_sedan__x__an_suv",
    "a_wolf__x__a_husky",
])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings-npy",   required=True)
    p.add_argument("--embeddings-index", required=True)
    p.add_argument("--pair-summary",     required=True)
    p.add_argument("--pilot-dir",        required=True)
    p.add_argument("--output-dir",       required=True)
    p.add_argument("--seed", type=int,   default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading + joining
# ---------------------------------------------------------------------------

def load_data(
    npy_path: Path,
    index_path: Path,
    pair_summary_path: Path,
) -> tuple[np.ndarray, list[dict], list[dict], float]:
    """Returns (embeddings, emb_records, joined_pairs, threshold).

    joined_pairs: list of dicts with keys
        pair_slug, seed, group, gamma, clip_dist, mono_row, poe_row
    Only pairs present in BOTH datasets are included. Old G6 slugs are excluded.
    threshold: G1 p{THRESHOLD_PCT} of gamma values.
    """
    embeddings: np.ndarray = np.load(str(npy_path))
    emb_records: list[dict] = json.loads(index_path.read_text())
    pair_summary: list[dict] = json.loads(pair_summary_path.read_text())

    # Strip old G6 slugs that belong to a superseded experiment.
    # The correct G6 pairs (cat×dog, cat×horse…) have no gamma yet —
    # they will be added once the interaction gap pipeline is rerun on them.
    pair_summary = [r for r in pair_summary if r["pair_slug"] not in _OLD_G6_SLUGS]
    emb_records  = [r for r in emb_records  if r["pair_slug"] not in _OLD_G6_SLUGS]

    gamma_lookup: dict[tuple, float] = {
        (r["pair_slug"], r["seed"]): r["gamma_ref_uniform"]
        for r in pair_summary
    }
    row_lookup: dict[tuple, int] = {
        (r["pair_slug"], r["seed"], r["condition"]): r["row"]
        for r in emb_records
    }

    joined: list[dict] = []
    for r in emb_records:
        if r["condition"] != "mono":
            continue
        poe_key = (r["pair_slug"], r["seed"], "poe")
        gk = (r["pair_slug"], r["seed"])
        if poe_key not in row_lookup or gk not in gamma_lookup:
            continue
        mono_row = r["row"]
        poe_row  = row_lookup[poe_key]
        sim = float(np.dot(embeddings[mono_row], embeddings[poe_row]))
        joined.append({
            "pair_slug": r["pair_slug"],
            "seed": r["seed"],
            "group": r["taxonomy_group_key"],
            "gamma": gamma_lookup[gk],
            "clip_dist": 1.0 - sim,
            "mono_row": mono_row,
            "poe_row":  poe_row,
        })

    g1_gammas = [j["gamma"] for j in joined if j["group"] == "group1_cooccurrence"]
    threshold = float(np.percentile(g1_gammas, THRESHOLD_PCT))
    return embeddings, emb_records, joined, threshold


def umap_2d(matrix: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(
        n_components=2, n_neighbors=30, min_dist=0.1,
        metric="cosine", random_state=42, low_memory=False,
    )
    return reducer.fit_transform(matrix).astype(np.float32)


# ---------------------------------------------------------------------------
# Panel A — UMAP attractor map, PoE coloured by Gamma^ref
# ---------------------------------------------------------------------------

def render_umap_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    embeddings: np.ndarray,
    emb_records: list[dict],
    joined: list[dict],
    all_coords: np.ndarray,
    threshold: float,
) -> None:
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    import matplotlib.cm as cm

    # --- Shared meshgrid over all mono coords ---
    mono_rows = [r["row"] for r in emb_records if r["condition"] == "mono"]
    all_mono_xy = all_coords[mono_rows]
    margin = 1.0
    grid_n = 80
    x0, x1 = all_mono_xy[:, 0].min() - margin, all_mono_xy[:, 0].max() + margin
    y0, y1 = all_mono_xy[:, 1].min() - margin, all_mono_xy[:, 1].max() + margin
    xx, yy  = np.meshgrid(np.linspace(x0, x1, grid_n), np.linspace(y0, y1, grid_n))
    grid_pts = np.vstack([xx.ravel(), yy.ravel()])

    legend_handles: list = []

    # --- 1. Mono success basin (all groups combined) ---
    kde_mono = gaussian_kde(all_mono_xy.T, bw_method=0.25)
    zz_mono  = kde_mono(grid_pts).reshape(xx.shape)
    mono_level = float(np.percentile(kde_mono(all_mono_xy.T), 20))  # 80th-pct basin
    ax.contourf(xx, yy, zz_mono, levels=[mono_level, zz_mono.max()],
                colors=["#888888"], alpha=0.13, zorder=1)
    ax.contour(xx, yy, zz_mono, levels=[mono_level],
               colors=["#555555"], linewidths=2.0, linestyles=["--"], alpha=0.85, zorder=2)
    legend_handles.append(
        Line2D([0], [0], color="#555555", lw=2.0, ls="--", label="mono success basin"))

    # --- 2. Per-group PoE KDE contours ---
    poe_recs_by_group: dict[str, list] = defaultdict(list)
    for r in emb_records:
        if r["condition"] == "poe":
            poe_recs_by_group[r["taxonomy_group_key"]].append(r["row"])

    for group_key in GROUP_ORDER:
        rows = poe_recs_by_group.get(group_key, [])
        if len(rows) < 5:
            continue
        gc = all_coords[rows]
        try:
            kde_g = gaussian_kde(gc.T, bw_method=0.35)
        except np.linalg.LinAlgError:
            continue
        zz = kde_g(grid_pts).reshape(xx.shape)
        level = float(np.percentile(kde_g(gc.T), 25))
        color = GROUP_COLOR_BY_KEY[group_key]
        short = GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " ")
        ax.contour(xx, yy, zz, levels=[level],
                   colors=[color], linewidths=1.4, alpha=0.75, zorder=2)
        ax.contourf(xx, yy, zz, levels=[level, zz.max()],
                    colors=[color], alpha=0.06, zorder=1)
        legend_handles.append(
            Line2D([0], [0], color=color, lw=1.6, label=f"PoE {short}"))

    # --- 3. Colormap: PoE coloured by Gamma^ref ---
    gammas = np.array([j["gamma"] for j in joined], dtype=np.float32)
    vmax   = float(np.percentile(gammas, 98))
    cmap   = cm.RdYlBu_r
    norm   = Normalize(vmin=0.0, vmax=vmax)

    # Displacement lines
    for j in joined:
        m_xy = all_coords[j["mono_row"]]
        p_xy = all_coords[j["poe_row"]]
        ax.plot([m_xy[0], p_xy[0]], [m_xy[1], p_xy[1]],
                color="#AAAAAA", alpha=0.25, linewidth=0.45, zorder=3)

    # Mono grey anchors
    ax.scatter(all_mono_xy[:, 0], all_mono_xy[:, 1],
               s=MONO_MARKER_SIZE, c="#888888", marker="*",
               alpha=0.70, edgecolors="white", linewidths=0.3, zorder=4)

    # PoE — coloured by Gamma^ref
    poe_xy = all_coords[[j["poe_row"] for j in joined]]
    sc = ax.scatter(poe_xy[:, 0], poe_xy[:, 1],
                    s=POE_MARKER_SIZE, c=gammas, cmap=cmap, norm=norm,
                    marker="o", alpha=0.85, edgecolors="none", zorder=5)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label(r"$\Gamma^{\mathrm{ref}}$ (interaction burden)", fontsize=8)
    # Mark threshold on colorbar
    thresh_frac = threshold / vmax
    if 0 < thresh_frac < 1:
        cbar.ax.axhline(thresh_frac, color="#111111", linewidth=1.6, linestyle="--")
        cbar.ax.text(1.06, thresh_frac,
                     f"G1 p{THRESHOLD_PCT}\n({threshold:.0f})",
                     transform=cbar.ax.transAxes,
                     fontsize=6.5, va="center", color="#222222")

    legend_handles += [
        plt.scatter([], [], s=MONO_MARKER_SIZE, c="#888888", marker="*",
                    label="mono (success reference)"),
        plt.scatter([], [], s=POE_MARKER_SIZE, c="steelblue", marker="o",
                    label=r"PoE — low $\Gamma$ (success)"),
        plt.scatter([], [], s=POE_MARKER_SIZE, c="crimson", marker="o",
                    label=r"PoE — high $\Gamma$ (failure)"),
    ]
    ax.legend(handles=legend_handles, fontsize=7.5, frameon=False,
              loc="upper left", ncol=2)
    ax.set_title(
        r"Semantic Attractor Map — PoE coloured by $\Gamma^{\mathrm{ref}}$"
        "\nBlue = low interaction burden (near mono)   Red = high burden (displaced)",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlabel("UMAP 1 (cosine, n_neighbors=30)", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.grid(alpha=0.08)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# Panel B — per-pair scatter: Gamma^ref vs CLIP dist
# ---------------------------------------------------------------------------

def render_predictor_scatter(
    ax: plt.Axes,
    joined: list[dict],
    threshold: float,
) -> None:
    from scipy.stats import spearmanr as _spearmanr

    gammas = np.array([j["gamma"] for j in joined])
    dists  = np.array([j["clip_dist"] for j in joined])
    rho, pval = _spearmanr(gammas, dists)

    for j in joined:
        ax.scatter(j["gamma"], j["clip_dist"],
                   color=GROUP_COLOR_BY_KEY[j["group"]],
                   s=18, alpha=0.65, edgecolors="none", zorder=2)

    # Threshold vertical line
    ax.axvline(threshold, color="#222222", linewidth=1.8, linestyle="--", zorder=3,
               label=f"G1 p{THRESHOLD_PCT} threshold ({threshold:.0f})")

    # Zone labels
    ylim = ax.get_ylim()
    ymax = max(dists) * 1.08
    ax.set_ylim(0, ymax)
    ax.text(threshold * 0.5, ymax * 0.94,
            "PoE reliable\nzone", ha="center", va="top",
            fontsize=8, color="#336699", style="italic")
    ax.text(threshold * 1.5, ymax * 0.94,
            "PoE failure\nzone", ha="center", va="top",
            fontsize=8, color="#993333", style="italic")

    # Spearman annotation
    ax.text(0.97, 0.05,
            fr"Spearman $\rho={rho:.2f}$, $p={pval:.0e}$",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#444444")

    # Group legend proxies
    from matplotlib.lines import Line2D
    handles = [
        plt.scatter([], [], s=22, color=GROUP_COLOR_BY_KEY[g],
                    label=GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " "))
        for g in GROUP_ORDER if any(j["group"] == g for j in joined)
    ] + [Line2D([0], [0], color="#222222", lw=1.8, ls="--",
                label=f"G1 p{THRESHOLD_PCT} threshold")]
    ax.legend(handles=handles, fontsize=7.5, frameon=False,
              loc="upper left", ncol=2)

    ax.set_xlabel(r"$\Gamma^{\mathrm{ref}}$ — interaction burden (per pair-seed)", fontsize=9)
    ax.set_ylabel("CLIP cosine dist (mono vs PoE terminal)", fontsize=9)
    ax.set_title(
        r"Interaction Burden Predicts PoE Failure"
        "\nPer-pair-seed scatter over all matched groups",
        fontsize=10, fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.08)


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------

def build_figure(
    embeddings: np.ndarray,
    emb_records: list[dict],
    joined: list[dict],
    threshold: float,
    pilot_dir: Path,
    seed: int,
    out_path: Path,
) -> None:
    print("Fitting UMAP on all embeddings...")
    all_coords = umap_2d(embeddings)

    fig = plt.figure(figsize=(14, 20))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[4.5, 3.0, 4.0],
        hspace=0.42,
    )

    # Row 0: UMAP attractor map
    ax_A = fig.add_subplot(outer[0])
    render_umap_panel(ax_A, fig, embeddings, emb_records, joined, all_coords, threshold)

    # Row 1: Predictor scatter
    ax_B = fig.add_subplot(outer[1])
    render_predictor_scatter(ax_B, joined, threshold)

    # Row 2: endpoint strip — mono (top sub-row) + PoE (bottom sub-row) via _add_endpoint_rows
    _add_endpoint_rows(fig, outer[2], pilot_dir, seed)

    fig.suptitle(
        r"Interaction Burden $\Gamma^{\mathrm{ref}}$ as a Reliable Predictor of PoE Failure",
        fontsize=13, fontweight="bold", y=0.998,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    args = parse_args()
    emb_npy   = Path(args.embeddings_npy).expanduser().resolve()
    emb_idx   = Path(args.embeddings_index).expanduser().resolve()
    pair_sum  = Path(args.pair_summary).expanduser().resolve()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_dir   = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    embeddings, emb_records, joined, threshold = load_data(emb_npy, emb_idx, pair_sum)
    print(f"Joined pairs: {len(joined)}  |  G1 p{THRESHOLD_PCT} threshold: {threshold:.1f}")

    build_figure(
        embeddings=embeddings,
        emb_records=emb_records,
        joined=joined,
        threshold=threshold,
        pilot_dir=pilot_dir,
        seed=args.seed,
        out_path=out_dir / "interaction_burden_predictor.png",
    )


if __name__ == "__main__":
    main()
