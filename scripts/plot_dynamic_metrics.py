#!/usr/bin/env python3
"""
Figure: Steering-direction disagreement (PoE vs mono) over denoising time.

Layout (2 rows):
  Row 1 — Cosine distance between PoE and mono steering directions over all 50
           denoising steps. Mean ± SEM over 10 pairs × 5 seeds per group.
           Within-PoE cross-seed noise floor shown as a shaded reference band
           for the group with the lowest floor (G1) only, to avoid clutter.

  Row 2 — Decoded endpoint images: mono (top sub-row) and PoE (bottom sub-row),
           one column per group G1–G6. Coloured borders match group colour.

Usage
-----
python scripts/plot_dynamic_metrics.py \\
    --pilot-dir      /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --score-disagree results/sdxl_pilot_bundle/metrics/score_disagreement.json \\
    --output-dir     paper/figures \\
    --seed           42

Note: --oracle-ts is accepted for backwards compatibility but is no longer used.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_score_disagree(path: Path) -> dict:
    """Returns {group_key: {steps, mean, sem, floor_mean, floor_sem}}."""
    records = json.loads(path.read_text())
    by_gs: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    floor_gs: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        gk, step = r["taxonomy_group_key"], r["step"]
        by_gs[gk][step].append(r["cos_dist_poe_mono"])
        floor_gs[gk][step].append(r["within_poe_noise_floor"])

    result = {}
    for gk in GROUP_ORDER:
        steps = sorted(by_gs[gk].keys())
        means, sems, fm, fs = [], [], [], []
        for s in steps:
            v = np.array(by_gs[gk][s])
            means.append(float(v.mean()))
            sems.append(float(v.std() / np.sqrt(len(v))))
            f = np.array(floor_gs[gk][s])
            fm.append(float(f.mean()))
            fs.append(float(f.std() / np.sqrt(len(f))))
        result[gk] = {"steps": steps, "mean": means, "sem": sems,
                      "floor_mean": fm, "floor_sem": fs}
    return result


def find_endpoint(pilot_dir: Path, group_key: str, seed: int, condition: str) -> Path | None:
    c1, c2 = _REP_PAIRS[group_key]
    slug = qualitative_pair_slug(c1, c2)
    fname = "monolithic.png" if condition == "mono" else "poe.png"
    p = pilot_dir / f"seed_{seed}" / group_key / slug / fname
    return p if p.exists() else None


# ---------------------------------------------------------------------------
# Image helper
# ---------------------------------------------------------------------------

def _imshow_bordered(ax: plt.Axes, img_path: Path | None, color: str,
                     lw: float = 4.5, label: str = "") -> None:
    if img_path is not None and img_path.exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#e0e0e0")
        ax.text(0.5, 0.5, "missing", ha="center", va="center",
                fontsize=7, color="#888888", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)
        spine.set_visible(True)
    if label:
        ax.set_xlabel(label, fontsize=7, labelpad=3, color="#333333")


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def render_figure(
    pilot_dir: Path,
    sd_data: dict,
    out_path: Path,
    seed: int = 42,
) -> None:
    fig = plt.figure(figsize=(16, 11))
    fig.patch.set_facecolor("white")

    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[3.8, 2.8],
        hspace=0.32,
    )

    short  = GROUP_SHORT_LABEL_BY_KEY
    colors = GROUP_COLOR_BY_KEY

    # ------------------------------------------------------------------
    # Row 1 — Cosine distance over full trajectory
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_outer[0])

    # Draw a single noise-floor reference band using the G1 (lowest) floor,
    # labelled once — avoids 6 overlapping dotted lines cluttering the panel.
    g1_key = GROUP_ORDER[0]
    g1_d = sd_data.get(g1_key, {})
    if g1_d:
        floor_m = np.array(g1_d["floor_mean"])
        floor_s = np.array(g1_d["floor_sem"])
        g1_steps = np.array(g1_d["steps"])
        ax_b.fill_between(g1_steps, floor_m - floor_s, floor_m + floor_s,
                          color="#aaaaaa", alpha=0.25, zorder=1,
                          label="Within-PoE noise floor (G1 ref.)")
        ax_b.plot(g1_steps, floor_m, color="#aaaaaa", lw=1.0, ls="--", alpha=0.7, zorder=1)

    for gk in GROUP_ORDER:
        d = sd_data.get(gk, {})
        if not d:
            continue
        steps = np.array(d["steps"])
        mean  = np.array(d["mean"])
        sem   = np.array(d["sem"])
        c   = colors[gk]
        lbl = short[gk].replace("\n", " ")

        ax_b.fill_between(steps, mean - sem, mean + sem, color=c, alpha=0.18, zorder=2)
        ax_b.plot(steps, mean, color=c, lw=2.2, label=lbl, zorder=3)

    ax_b.set_xlabel(
        r"Denoising step $t$   (0 = pure noise $\rightarrow$ 49 = clean image)",
        fontsize=9,
    )
    ax_b.set_ylabel("Cosine distance\n(PoE vs mono steering direction)", fontsize=9)
    ax_b.set_title(
        r"Steering-direction disagreement: PoE vs mono  "
        r"(mean $\pm$ SEM, 10 pairs $\times$ 5 seeds per group)",
        fontsize=10, fontweight="bold", pad=6,
    )
    ax_b.legend(fontsize=8, ncol=3, loc="upper left", framealpha=0.88)
    ax_b.set_xlim(0, 49)
    ax_b.set_ylim(bottom=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Row 2 — Decoded endpoint images: 2 sub-rows x 6 columns
    # ------------------------------------------------------------------
    gs_img = gridspec.GridSpecFromSubplotSpec(
        2, len(GROUP_ORDER), subplot_spec=gs_outer[1],
        hspace=0.06, wspace=0.05,
    )

    for col, gk in enumerate(GROUP_ORDER):
        c   = colors[gk]
        lbl = short[gk].replace("\n", " ")

        ax_m = fig.add_subplot(gs_img[0, col])
        _imshow_bordered(ax_m, find_endpoint(pilot_dir, gk, seed, "mono"), color=c)
        ax_m.set_title(lbl, fontsize=7.5, color=c, pad=3)
        if col == 0:
            ax_m.set_ylabel("Mono", fontsize=8, labelpad=4, color="#333333")

        ax_p = fig.add_subplot(gs_img[1, col])
        _imshow_bordered(ax_p, find_endpoint(pilot_dir, gk, seed, "poe"), color=c)
        if col == 0:
            ax_p.set_ylabel("PoE", fontsize=8, labelpad=4, color="#333333")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-dir",      required=True)
    p.add_argument("--score-disagree", required=True)
    p.add_argument("--output-dir",     required=True)
    p.add_argument("--seed",           type=int, default=42)
    # kept for backwards compatibility; no longer used
    p.add_argument("--oracle-ts",      default=None)
    args = p.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_dir   = Path(args.output_dir).expanduser().resolve()

    print("Loading score disagreement data ...")
    sd_data = load_score_disagree(Path(args.score_disagree).expanduser().resolve())

    render_figure(
        pilot_dir=pilot_dir,
        sd_data=sd_data,
        out_path=out_dir / "plot_dynamic_metrics.png",
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
