#!/usr/bin/env python3
"""
Figure: Score basin — oracle residual along PoE→mono direction + endpoint images.

Layout (2 rows):
  Row 1 — Two panels:
    Left:  Overlaid oracle residual curves (all 6 groups) along PoE→mono direction.
           α=0 is the PoE position, α=1 is the mono position.
           G1/G2 should be low; G4/G5/G6 should be high near α=0.
    Right: Oracle residual at PoE position (solid) vs mono position (faded) per group.
           The key claim: solid > faded, gap grows G1→G6.

  Row 2 — Decoded endpoint images: mono (top), PoE (bottom), coloured borders.

Usage
-----
python scripts/plot_score_landscape.py \\
    --landscape  results/sdxl_pilot_bundle/metrics/score_landscape.json \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output-dir paper/figures \\
    --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
)

_REP_PAIRS = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

ALPHA_MIN, ALPHA_MAX = 0.0, 1.2   # trim extrapolation beyond PoE


def find_endpoint(pilot_dir: Path, group_key: str, seed: int, condition: str) -> Path | None:
    c1, c2 = _REP_PAIRS[group_key]
    slug = qualitative_pair_slug(c1, c2)
    fname = "monolithic.png" if condition == "mono" else "poe.png"
    p = pilot_dir / f"seed_{seed}" / group_key / slug / fname
    return p if p.exists() else None


def _imshow_bordered(ax, img_path, color, lw=4.0):
    if img_path is not None and img_path.exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#dddddd")
        ax.text(0.5, 0.5, "missing", ha="center", va="center",
                fontsize=6, color="#888", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(lw); sp.set_visible(True)


def render(landscape: dict, pilot_dir: Path, out_path: Path, seed: int = 42):
    colors   = GROUP_COLOR_BY_KEY
    short    = GROUP_SHORT_LABEL_BY_KEY
    n_groups = len(GROUP_ORDER)

    probe_step = landscape.get("probe_step", 3)
    probe_ts   = landscape.get("probe_timestep", 921)

    fig = plt.figure(figsize=(13, 8))
    fig.patch.set_facecolor("white")

    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[3.5, 2.0],
        hspace=0.45,
    )

    # ----------------------------------------------------------------
    # Row 1: two panels side by side
    # ----------------------------------------------------------------
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], wspace=0.38)
    ax_curves = fig.add_subplot(gs_r1[0, 0])
    ax_bars   = fig.add_subplot(gs_r1[0, 1])

    # Collect per-group data
    res_at_poe  = []
    res_at_mono = []
    bar_colors  = []
    group_labels = [short[gk].replace("\n", " ") for gk in GROUP_ORDER]

    for gk in GROUP_ORDER:
        d = landscape["groups"].get(gk)
        bar_colors.append(colors[gk])

        if d is None:
            res_at_poe.append(0.0); res_at_mono.append(0.0)
            continue

        alphas = np.array(d["slice_1d"]["alphas"])
        r_vals = np.array(d["slice_1d"]["oracle_residual_l2"])

        # Left panel: oracle residual curve, trimmed to [0, 1.2]
        mask = (alphas >= ALPHA_MIN) & (alphas <= ALPHA_MAX)
        ax_curves.plot(alphas[mask], r_vals[mask],
                       color=colors[gk], lw=2.2,
                       label=short[gk].replace("\n", " "))

        # Right panel values: oracle residual sampled at α=0 and α=1
        idx_poe  = np.argmin(np.abs(alphas - 0.0))
        idx_mono = np.argmin(np.abs(alphas - 1.0))
        res_at_poe.append(float(r_vals[idx_poe]))
        res_at_mono.append(float(r_vals[idx_mono]))

    # --- Left panel: curves ---
    ax_curves.axvline(0.0, color="#333", lw=1.0, ls="-")
    ax_curves.axvline(1.0, color="#888", lw=1.0, ls="--")
    ax_curves.text(0.01, 0.97, "PoE", fontsize=8, color="#333",
                   transform=ax_curves.transAxes, va="top")
    ax_curves.text(0.84, 0.97, "mono", fontsize=8, color="#666",
                   transform=ax_curves.transAxes, va="top", ha="left")
    ax_curves.set_xlim(ALPHA_MIN, ALPHA_MAX)
    ax_curves.set_xlabel("$\\alpha$  (0 = PoE position, 1 = mono position)", fontsize=9)
    ax_curves.set_ylabel(
        "$\\|\\epsilon_{\\mathrm{joint}}(x^*) - \\epsilon_{\\mathrm{PoE}}(x^*)\\|_2$\n"
        "(oracle residual $\\approx \\|g_{12,t}\\|$)",
        fontsize=8.5)
    ax_curves.set_title(
        "Interaction field magnitude along PoE$\\to$mono direction\n"
        f"(probe step {probe_step}, $t={probe_ts}$, seed {seed})",
        fontsize=9.5, pad=5)
    ax_curves.spines["top"].set_visible(False)
    ax_curves.spines["right"].set_visible(False)
    ax_curves.tick_params(labelsize=8)
    ax_curves.legend(fontsize=7.5, loc="upper right", framealpha=0.8)

    # --- Right panel: bar chart @ PoE vs mono ---
    x = np.arange(n_groups)
    w = 0.35
    ax_bars.bar(x - w/2, res_at_poe,  width=w, color=bar_colors, alpha=1.0,
                edgecolor="#333", linewidth=0.8, label="@ PoE ($\\alpha$=0)")
    ax_bars.bar(x + w/2, res_at_mono, width=w, color=bar_colors, alpha=0.38,
                edgecolor="#333", linewidth=0.8, label="@ mono ($\\alpha$=1)")

    # Mark G4 inversion if present
    g4_idx = GROUP_ORDER.index("group4_dual_object_composition")
    if res_at_mono[g4_idx] > res_at_poe[g4_idx]:
        ymax = max(res_at_poe[g4_idx], res_at_mono[g4_idx])
        ax_bars.annotate("", xy=(g4_idx + w/2, ymax + 0.5),
                         xytext=(g4_idx - w/2, ymax + 0.5),
                         arrowprops=dict(arrowstyle="<->", color="red", lw=1.3))
        ax_bars.text(g4_idx, ymax + 0.9, "inv.*",
                     ha="center", fontsize=7, color="red", fontweight="bold")

    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(group_labels, fontsize=7.5, rotation=18, ha="right")
    ax_bars.set_ylabel(
        "$\\|\\epsilon_{\\mathrm{joint}} - \\epsilon_{\\mathrm{PoE}}\\|_2$",
        fontsize=9)
    ax_bars.set_title(
        "Oracle residual: PoE position vs mono position\n"
        "(solid $>$ faded expected — gap grows with compositional difficulty)",
        fontsize=9.5, pad=5)
    ax_bars.spines["top"].set_visible(False)
    ax_bars.spines["right"].set_visible(False)
    ax_bars.tick_params(labelsize=8)
    ax_bars.legend(fontsize=8, loc="upper left")
    if res_at_mono[g4_idx] > res_at_poe[g4_idx]:
        ax_bars.text(0.99, 0.01,
                     "* G4: mono trajectory also compositionally confused (rep-pair artefact)",
                     transform=ax_bars.transAxes, fontsize=6, ha="right",
                     color="red", style="italic")

    # ----------------------------------------------------------------
    # Row 2: decoded endpoint images (mono top, PoE bottom)
    # ----------------------------------------------------------------
    gs_img = gridspec.GridSpecFromSubplotSpec(
        2, n_groups, subplot_spec=gs_outer[1], hspace=0.05, wspace=0.05)

    for col, gk in enumerate(GROUP_ORDER):
        c = colors[gk]
        ax_m = fig.add_subplot(gs_img[0, col])
        _imshow_bordered(ax_m, find_endpoint(pilot_dir, gk, seed, "mono"), color=c)
        ax_m.set_title(short[gk].replace("\n", " "), fontsize=6.5, color=c, pad=3)
        if col == 0:
            ax_m.set_ylabel("Mono", fontsize=9, labelpad=4, color="#333")

        ax_p = fig.add_subplot(gs_img[1, col])
        _imshow_bordered(ax_p, find_endpoint(pilot_dir, gk, seed, "poe"), color=c)
        if col == 0:
            ax_p.set_ylabel("PoE", fontsize=9, labelpad=4, color="#333")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--landscape",   required=True)
    ap.add_argument("--pilot-dir",   required=True)
    ap.add_argument("--output-dir",  required=True)
    ap.add_argument("--seed",        type=int, default=42)
    args = ap.parse_args()

    landscape = json.loads(Path(args.landscape).read_text())
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_dir   = Path(args.output_dir).expanduser().resolve()

    render(
        landscape=landscape,
        pilot_dir=pilot_dir,
        out_path=out_dir / "plot_score_landscape.png",
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
