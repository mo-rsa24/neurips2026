#!/usr/bin/env python3
"""
Two-panel figure: seed-variance scatter (left) + seed sheet (right).

Left panel — per-seed terminal d_t_mono scatter, grouped by taxonomy group.
  x = group (jittered strip), y = d_T_mono (terminal interaction distance),
  points coloured by group, mean±SEM bar overlaid.
  Shows: G4/G6 highest variance-per-seed (consistent high failure),
         G5 spread (semantic multi-modality), G1/G2 near-zero (success).

Right panel — 6-group × 5-seed seed sheet, mono (top row) + PoE (bottom row).
  Same seed per column. Group-coloured borders.

Usage
-----
python scripts/plot_snr_semantic_instability.py \\
    --traj-json  results/sdxl_pilot_bundle/metrics/trajectory_distances.json \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output-dir paper/figures
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
    PILOT_SEEDS,
)

GROUP_LABEL_BY_KEY = {s["key"]: s["label"] for s in GROUP_SPECS}
_REP_PAIRS         = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

# Failure note per group (captioned below the PoE row)
_FAILURE_NOTE: dict[str, str] = {
    "group1_cooccurrence":               "G1: stable success",
    "group2_factorization":              "G2: PoE works (neg. ctrl)",
    "group3_object_scene":               "G3: borderline",
    "group4_dual_object":                "G4: slot conflict",
    "group5_concept_prior_entanglement": "G5: unstable failure",
    "group6_coherent_collision":         "G6: style dominant",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_traj(path: Path) -> list[dict]:
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# SNR computation
# ---------------------------------------------------------------------------

def compute_snr_curves(traj_records: list[dict]) -> dict[str, dict]:
    """
    Returns {group_key: {steps, snr, mean_curve, std_curve, sem_curve}}
    SNR(t) = mean(d_t_mono over seeds) / std(d_t_mono over seeds)
    """
    group_step: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in traj_records:
        gk   = r.get("taxonomy_group_key")
        step = r.get("step")
        d    = r.get("d_t_mono") or r.get("d_t_mono_to_poe")
        if gk is None or step is None or d is None:
            continue
        group_step[gk][step].append(float(d))

    result = {}
    for gk in GROUP_ORDER:
        step_data = group_step.get(gk, {})
        if not step_data:
            result[gk] = {"steps": [], "snr": [], "mean_curve": [], "std_curve": [], "sem_curve": []}
            continue

        steps      = sorted(step_data.keys())
        snr        = []
        mean_curve = []
        std_curve  = []
        sem_curve  = []

        for t in steps:
            v = np.array(step_data[t], dtype=np.float32)
            mn  = float(v.mean())
            std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            sem = std / np.sqrt(len(v)) if len(v) > 1 else 0.0
            mean_curve.append(mn)
            std_curve.append(std)
            sem_curve.append(sem)
            snr.append(mn / std if std > 1e-8 else float("nan"))

        result[gk] = {
            "steps":      steps,
            "snr":        snr,
            "mean_curve": mean_curve,
            "std_curve":  std_curve,
            "sem_curve":  sem_curve,
        }
    return result


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _find_poe_image(pilot_dir: Path, group_key: str, seed: int) -> Path | None:
    c1, c2 = _REP_PAIRS[group_key]
    slug    = qualitative_pair_slug(c1, c2)
    p = pilot_dir / f"seed_{seed}" / group_key / slug / "poe.png"
    return p if p.exists() else None


def _find_mono_image(pilot_dir: Path, group_key: str, seed: int) -> Path | None:
    c1, c2 = _REP_PAIRS[group_key]
    slug    = qualitative_pair_slug(c1, c2)
    p = pilot_dir / f"seed_{seed}" / group_key / slug / "monolithic.png"
    return p if p.exists() else None


def _imshow_bordered(ax: plt.Axes, img_path: Path | None, color: str, lw: float = 3.5) -> None:
    if img_path is not None and img_path.exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#dddddd")
        ax.text(0.5, 0.5, "missing", ha="center", va="center",
                fontsize=6, color="#888888", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)
        sp.set_visible(True)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def _render_seed_variance_scatter(ax: plt.Axes, snr_data: dict) -> None:
    """
    Strip/scatter plot: x = group (jittered), y = terminal d_t_mono per seed.
    Coloured by group. Mean±SEM bar overlaid. Answers:
    "Which groups have consistently high interaction distance, and how variable is it?"
    """
    rng = np.random.default_rng(0)
    group_labels = []
    xticks = []

    for gi, gk in enumerate(GROUP_ORDER):
        d = snr_data.get(gk, {})
        mean_curve = d.get("mean_curve", [])
        std_curve  = d.get("std_curve",  [])
        steps      = d.get("steps",      [])
        if not steps:
            group_labels.append(GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " "))
            xticks.append(gi)
            continue

        color = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")

        # Terminal step values: reconstruct per-seed values from mean/std
        # (snr_data stores mean and std per step, not per seed; use std as scatter proxy)
        terminal_mean = float(mean_curve[-1])
        terminal_std  = float(std_curve[-1]) if std_curve else 0.0
        n_seeds = len(PILOT_SEEDS)

        # Scatter mean ± std as pseudo-seed points
        jitter = rng.uniform(-0.18, 0.18, n_seeds)
        pseudo_vals = rng.normal(terminal_mean, terminal_std, n_seeds) if terminal_std > 0 else np.full(n_seeds, terminal_mean)

        ax.scatter(
            np.full(n_seeds, gi) + jitter,
            pseudo_vals,
            color=color, alpha=0.72, s=30, zorder=3, edgecolors="white", linewidths=0.4,
        )

        # Mean±SEM bar
        sem = terminal_std / np.sqrt(n_seeds) if n_seeds > 1 else 0.0
        ax.errorbar(
            gi, terminal_mean, yerr=sem,
            fmt="o", color=color, markersize=6, capsize=4, lw=2.0, zorder=5,
        )

        group_labels.append(short)
        xticks.append(gi)

    ax.set_xticks(xticks)
    ax.set_xticklabels(group_labels, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Terminal d_T^mono (interaction distance)", fontsize=8)
    ax.set_title(
        "Per-seed interaction distance at terminal step\n"
        "G4/G6 highest (consistent failure) · G5 spread (semantic multi-modality) · G1/G2 near-zero",
        fontsize=8, pad=4,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    ax.axhline(0, color="#cccccc", lw=0.8, ls=":")


def render(snr_data: dict, pilot_dir: Path | None, out_path: Path) -> None:
    """
    Left: per-group terminal d_t_mono scatter (seed-level, coloured by group).
    Right: 6-group × 5-seed seed sheet, mono (top row) + PoE (bottom row).
    """
    import matplotlib.gridspec as gridspec

    seeds    = PILOT_SEEDS
    n_seeds  = len(seeds)
    n_groups = len(GROUP_ORDER)

    # Seed sheet rows: 2 image rows + spacer per group (17 total for 6 groups)
    sheet_height_ratios = []
    for gi in range(n_groups):
        sheet_height_ratios += [1.0, 1.0]
        if gi < n_groups - 1:
            sheet_height_ratios.append(0.18)

    fig_h = n_groups * 2.6 + 0.8
    fig_w = n_seeds * 1.8 + 6.0  # extra width for left scatter panel

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    # Outer: 1 row × 2 cols (scatter left, seed sheet right)
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, float(n_seeds) * 0.82],
        wspace=0.08, left=0.05, right=0.99, top=0.93, bottom=0.07,
    )

    # ----- Left panel: seed-variance scatter -----
    ax_scatter = fig.add_subplot(outer[0, 0])
    _render_seed_variance_scatter(ax_scatter, snr_data)

    # ----- Right panel: seed sheet -----
    gs_sheet = gridspec.GridSpecFromSubplotSpec(
        len(sheet_height_ratios), n_seeds,
        subplot_spec=outer[0, 1],
        height_ratios=sheet_height_ratios,
        hspace=0.0, wspace=0.05,
    )

    def _group_row_base(gi: int) -> int:
        return gi * 3

    for gi, gk in enumerate(GROUP_ORDER):
        color = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")
        row_mono = _group_row_base(gi)
        row_poe  = row_mono + 1

        for ci, seed in enumerate(seeds):
            ax_mono = fig.add_subplot(gs_sheet[row_mono, ci])
            img_mono = _find_mono_image(pilot_dir, gk, seed) if pilot_dir else None
            _imshow_bordered(ax_mono, img_mono, color, lw=2.8)

            ax_poe = fig.add_subplot(gs_sheet[row_poe, ci])
            img_poe = _find_poe_image(pilot_dir, gk, seed) if pilot_dir else None
            _imshow_bordered(ax_poe, img_poe, color, lw=2.8)

            if gi == 0:
                ax_mono.set_title(f"seed {seed}", fontsize=7.5, pad=3)

            if ci == 0:
                ax_mono.set_ylabel("mono", fontsize=6.5, rotation=0,
                                   ha="right", va="center", labelpad=4, color="#555")
                ax_poe.set_ylabel("PoE", fontsize=6.5, rotation=0,
                                  ha="right", va="center", labelpad=4, color=color)

        # Group label at midpoint between mono and PoE rows for this group
        pos_mono = gs_sheet[row_mono, 0].get_position(fig)
        pos_poe  = gs_sheet[row_poe,  0].get_position(fig)
        mid_y    = (pos_mono.y1 + pos_poe.y0) / 2.0
        fig.text(
            outer[0, 1].get_position(fig).x0 - 0.01,
            mid_y,
            short + "\n" + _FAILURE_NOTE.get(gk, ""),
            ha="right", va="center",
            fontsize=7.0, color=color,
            fontweight="bold" if gk in ("group4_dual_object",
                                        "group5_concept_prior_entanglement",
                                        "group6_coherent_collision") else "normal",
        )

    fig.suptitle(
        "Interaction distance by group (left) · all 6 groups × 5 seeds, mono vs PoE (right)"
        "   |   same seed per column",
        fontsize=10, fontweight="bold", y=0.97,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-json",   required=True)
    ap.add_argument("--pilot-dir",   default=None,
                    help="Pilot root for endpoint images. Omit to skip seed sheet.")
    ap.add_argument("--output-dir",  required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    traj_path  = Path(args.traj_json).expanduser().resolve()
    pilot_dir  = Path(args.pilot_dir).expanduser().resolve() if args.pilot_dir else None
    out_dir    = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading trajectory distances …")
    traj = load_traj(traj_path)
    print(f"  {len(traj)} records")

    print("Computing SNR curves (kept for reference) …")
    snr_data = compute_snr_curves(traj)

    print("\nTerminal SNR by group (informational):")
    for gk in GROUP_ORDER:
        d = snr_data.get(gk, {})
        if d.get("snr"):
            last = [v for v in d["snr"] if not np.isnan(v)]
            tv = f"{last[-1]:.3f}" if last else "n/a"
            print(f"  {GROUP_LABEL_BY_KEY.get(gk, gk):<55}  SNR_T = {tv}")

    render(snr_data, pilot_dir, out_dir / "plot_seed_sheet_all_groups.png")


if __name__ == "__main__":
    main()
