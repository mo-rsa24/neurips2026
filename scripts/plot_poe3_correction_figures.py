"""plot_poe3_correction_figures.py
==================================
Generate publication-quality figures from the output of poe3_correction_probe.py.

Expects the output directory produced by poe3_correction_probe.py, which contains:
  mono.png
  poe2.png
  poe3_01_*.png  ...  poe3_10_*.png
  results.json

Produces four figures:

  fig1_image_grid.pdf / .png
      3-row × 10-column image grid
      Row 1: Monolithic (repeated across columns for visual reference)
      Row 2: PoE-2      (repeated across columns for visual reference)
      Row 3: PoE-3 with each of the 10 correction prompts
      Column header: correction prompt label + Δ% gap reduction

  fig2_gap_curves.pdf / .png
      10-panel line plot (2 rows × 5 columns)
      Each panel: Γ_t^{PoE2} vs Γ_t^{PoE3}(c*) over denoising steps
      Shaded area between curves = gap absorbed by c*

  fig3_bar_summary.pdf / .png
      Horizontal bar chart ranking all 10 correction prompts by mean gap reduction
      Bars coloured by reduction direction (green=reduces gap, red=increases)

  fig4_best_3row.pdf / .png
      Clean 3-row panel for the single best-performing correction prompt
      Suitable for inclusion in a paper as a standalone figure

Usage
-----
    python -m scripts.plot_poe3_correction_figures \
        --results-dir /path/to/output/poe3_probe_cat_dog \
        --out-dir     /path/to/output/poe3_probe_cat_dog/figures

    # Or auto-discover output dir:
    python -m scripts.plot_poe3_correction_figures \
        --results-dir /path/to/output/poe3_probe_cat_dog
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

# ── repo path ──────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── style constants (match paper) ─────────────────────────────────────────
MONO_COLOR   = "#2F4B7C"   # deep blue  — monolithic
POE2_COLOR   = "#BC5090"   # magenta    — PoE-2 baseline
POE3_COLOR   = "#FF7C43"   # orange     — PoE-3 corrected
G6_COLOR     = "#D7191C"   # red        — G6 Collision (paper palette)

REDUCE_COLOR    = "#2ca02c"   # green — gap goes down
INCREASE_COLOR  = "#d62728"   # red   — gap goes up

FONT_FAMILY = "DejaVu Sans"
DPI         = 180

plt.rcParams.update({
    "font.family":       FONT_FAMILY,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.6,
    "figure.dpi":        DPI,
})

# Short display labels for the 10 correction prompts
SHORT_LABELS = [
    "cat+dog\ntogether",
    "cat next\nto dog",
    "pets",
    "animals\nplaying",
    "living room\nw/ animals",
    "sitting\ntogether",
    "friendly\nanimals",
    "two diff.\nanimals",
    "animals",
    "not\nfighting",
]


# ── helpers ───────────────────────────────────────────────────────────────

def _load_image(path: Path) -> np.ndarray:
    """Load a PNG and return as uint8 HxWx3."""
    return np.array(Image.open(path).convert("RGB"))


def _load_results(results_dir: Path) -> list[dict]:
    path = results_dir / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"results.json not found in {results_dir}")
    records = json.loads(path.read_text())
    # Restore original order (results.json is sorted by reduction; we need index order)
    return sorted(records, key=lambda r: r["rank"])


def _find_poe3_image(results_dir: Path, rank: int) -> Path | None:
    candidates = sorted(results_dir.glob(f"poe3_{rank:02d}_*.png"))
    return candidates[0] if candidates else None


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"  saved → {p}")
    plt.close(fig)


# ── Figure 1: 3-row × 10-column image grid ────────────────────────────────

def fig1_image_grid(results: list[dict], results_dir: Path, out_dir: Path) -> None:
    """
    Layout:
      Row 0: column headers (correction prompt + Δ%)
      Row 1: Monolithic (same image repeated 10×, for direct comparison)
      Row 2: PoE-2      (same image repeated 10×)
      Row 3: PoE-3 with correction prompt c*

    Left margin labels: "Mono", "PoE-2", "PoE-3 (c*)"
    """
    n_cols = len(results)
    row_labels = ["Mono", "PoE-2", "PoE-3\n(c*)"]
    n_rows = len(row_labels)

    mono_img  = _load_image(results_dir / "mono.png")
    poe2_img  = _load_image(results_dir / "poe2.png")

    fig = plt.figure(figsize=(2.2 * n_cols + 1.2, 2.2 * n_rows + 1.4))
    outer = gridspec.GridSpec(
        n_rows, n_cols,
        figure=fig,
        hspace=0.08, wspace=0.04,
        left=0.08, right=0.99,
        top=0.88, bottom=0.02,
    )

    for col, rec in enumerate(results):
        rank      = rec["rank"]
        short_lbl = SHORT_LABELS[rank - 1]
        delta     = rec["gap_reduction_pct"]
        delta_str = f"Δ={delta:+.1f}%"
        delta_col = REDUCE_COLOR if delta > 0 else INCREASE_COLOR

        poe3_path = _find_poe3_image(results_dir, rank)
        poe3_img  = _load_image(poe3_path) if poe3_path else None

        for row in range(n_rows):
            ax = fig.add_subplot(outer[row, col])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if row == 0:
                ax.imshow(mono_img)
                if col == 0:
                    ax.set_ylabel("Mono", fontsize=8, rotation=0,
                                  labelpad=36, va="center", fontweight="bold",
                                  color=MONO_COLOR)
                # column header above row 0
                ax.set_title(
                    f"{short_lbl}\n{delta_str}",
                    fontsize=7,
                    color=delta_col,
                    pad=3,
                    fontweight="bold",
                )
            elif row == 1:
                ax.imshow(poe2_img)
                if col == 0:
                    ax.set_ylabel("PoE-2", fontsize=8, rotation=0,
                                  labelpad=36, va="center", fontweight="bold",
                                  color=POE2_COLOR)
                # thin coloured border
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor(POE2_COLOR)
                    spine.set_linewidth(1.5)
            else:
                if poe3_img is not None:
                    ax.imshow(poe3_img)
                else:
                    ax.set_facecolor("#f0f0f0")
                    ax.text(0.5, 0.5, "missing", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8, color="#aaa")
                if col == 0:
                    ax.set_ylabel("PoE-3\n(c*)", fontsize=8, rotation=0,
                                  labelpad=36, va="center", fontweight="bold",
                                  color=POE3_COLOR)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor(delta_col)
                    spine.set_linewidth(2.0)

    fig.suptitle(
        'PoE-3 correction probe  —  "a cat" × "a dog"  (G6 Collision)\n'
        "Border colour: green = gap reduced, red = gap increased",
        fontsize=10, fontweight="bold", y=0.97,
    )
    _save(fig, out_dir, "fig1_image_grid")


# ── Figure 2: gap curves (10 panels, 2×5) ────────────────────────────────

def fig2_gap_curves(results: list[dict], out_dir: Path) -> None:
    """
    2 rows × 5 columns.  Each panel shows:
      - Γ_t^{PoE2}  (magenta dashed, shared baseline)
      - Γ_t^{PoE3}  (orange solid, correction prompt c*)
      - Shaded area between = gap absorbed / added by c*
    sqrt-scale on y-axis to match paper style.
    """
    n_cols = 5
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.8 * n_rows),
                              sharey=True, sharex=True)
    axes = axes.flatten()

    steps = np.arange(len(results[0]["gap2_curve"]))

    for idx, rec in enumerate(results):
        ax        = axes[idx]
        rank      = rec["rank"]
        short_lbl = SHORT_LABELS[rank - 1].replace("\n", " ")
        delta     = rec["gap_reduction_pct"]
        delta_col = REDUCE_COLOR if delta > 0 else INCREASE_COLOR

        gap2 = np.sqrt(np.maximum(rec["gap2_curve"], 0))
        gap3 = np.sqrt(np.maximum(rec["gap3_curve"], 0))

        ax.plot(steps, gap2, color=POE2_COLOR, linewidth=1.8, linestyle="--",
                label="PoE-2", zorder=3)
        ax.plot(steps, gap3, color=POE3_COLOR, linewidth=1.8, linestyle="-",
                label="PoE-3", zorder=3)

        # shade gap between curves
        ax.fill_between(steps, gap2, gap3,
                         where=(gap2 >= gap3),
                         color=REDUCE_COLOR, alpha=0.18, label="_nolegend_")
        ax.fill_between(steps, gap2, gap3,
                         where=(gap2 < gap3),
                         color=INCREASE_COLOR, alpha=0.18, label="_nolegend_")

        ax.set_title(f'c*: "{short_lbl}"\n{delta:+.1f}%',
                     fontsize=8, color=delta_col, fontweight="bold", pad=3)
        ax.set_xlabel("Denoising step t", fontsize=7)
        if idx % n_cols == 0:
            ax.set_ylabel("√Γ_t  (score gap)", fontsize=7)

        if idx == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.8)

    fig.suptitle(
        "Reference gap curves: PoE-2 vs PoE-3(c*)  —  √Γ_t over 50 denoising steps",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out_dir, "fig2_gap_curves")


# ── Figure 3: horizontal bar chart ranking ────────────────────────────────

def fig3_bar_summary(results: list[dict], out_dir: Path) -> None:
    """
    Horizontal bar chart, sorted best→worst by gap reduction.
    Each bar annotated with Γ_PoE2 and Γ_PoE3 means.
    """
    sorted_r = sorted(results, key=lambda r: r["gap_reduction_pct"], reverse=True)

    labels    = [f'#{r["rank"]}  "{r["correction_prompt"]}"' for r in sorted_r]
    reductions = [r["gap_reduction_pct"] for r in sorted_r]
    gap2_means = [r["gap2_mean"] for r in sorted_r]
    gap3_means = [r["gap3_mean"] for r in sorted_r]
    colors     = [REDUCE_COLOR if v > 0 else INCREASE_COLOR for v in reductions]

    fig, ax = plt.subplots(figsize=(10, 0.62 * len(sorted_r) + 1.8))

    y = np.arange(len(sorted_r))
    bars = ax.barh(y, reductions, color=colors, alpha=0.82, height=0.6, zorder=2)

    # Annotate each bar with Γ2 → Γ3
    for i, (r, bar) in enumerate(zip(sorted_r, bars)):
        xpos = bar.get_width()
        ha = "left" if xpos >= 0 else "right"
        offset = 1.5 if xpos >= 0 else -1.5
        ax.text(xpos + offset, i,
                f"Γ2={r['gap2_mean']:.0f}  →  Γ3={r['gap3_mean']:.0f}",
                va="center", ha=ha, fontsize=7.5, color="#333")

    ax.axvline(0, color="#555", linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Gap reduction  Δ = (Γ_PoE2 − Γ_PoE3) / Γ_PoE2  (%)", fontsize=9)
    ax.set_title(
        'Correction prompt ranking  —  "a cat" × "a dog"\n'
        "Positive = correction prompt reduces interaction gap",
        fontsize=10, fontweight="bold",
    )
    ax.invert_yaxis()   # best at top
    ax.grid(axis="x", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Small legend
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor=REDUCE_COLOR,   alpha=0.82, label="Gap reduced (c* helps)"),
        Patch(facecolor=INCREASE_COLOR, alpha=0.82, label="Gap increased (c* hurts)"),
    ]
    ax.legend(handles=legend_els, fontsize=8, loc="lower right")

    fig.tight_layout()
    _save(fig, out_dir, "fig3_bar_summary")


# ── Figure 4: best correction prompt — clean 3-row paper panel ───────────

def fig4_best_3row(results: list[dict], results_dir: Path, out_dir: Path) -> None:
    """
    Single clean figure for the best-performing correction prompt.
    3 columns: Mono | PoE-2 | PoE-3(best c*)
    Below images: gap curve panel showing all three curves.
    """
    best = max(results, key=lambda r: r["gap_reduction_pct"])
    rank = best["rank"]
    poe3_path = _find_poe3_image(results_dir, rank)

    mono_img  = _load_image(results_dir / "mono.png")
    poe2_img  = _load_image(results_dir / "poe2.png")
    poe3_img  = _load_image(poe3_path) if poe3_path else None

    fig = plt.figure(figsize=(12, 7))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3, 1.8],
                               hspace=0.35, top=0.92, bottom=0.08)

    # ── top row: 3 images ──
    img_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0],
                                               wspace=0.04)

    img_data = [
        (mono_img,  "Row 1: Monolithic\n"f'"{best["correction_prompt"]}"',
         MONO_COLOR,  "(a cat and a dog)"),
        (poe2_img,  "Row 2: PoE-2",
         POE2_COLOR, "(a cat) + (a dog)"),
        (poe3_img,  f'Row 3: PoE-3  Δ={best["gap_reduction_pct"]:+.1f}%',
         POE3_COLOR, f'(a cat) + (a dog) + ("{best["correction_prompt"]}")'),
    ]

    for col, (img, title, color, subtitle) in enumerate(img_data):
        ax = fig.add_subplot(img_gs[0, col])
        if img is not None:
            ax.imshow(img)
        else:
            ax.set_facecolor("#eee")
            ax.text(0.5, 0.5, "missing", ha="center", va="center",
                    transform=ax.transAxes, color="#aaa")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
        ax.set_title(title, fontsize=9, color=color, fontweight="bold", pad=4)
        ax.set_xlabel(subtitle, fontsize=7.5, color="#555", labelpad=3)

    # ── bottom: gap curve ──
    ax_gap = fig.add_subplot(outer[1])
    steps  = np.arange(len(best["gap2_curve"]))
    gap2   = np.sqrt(np.maximum(best["gap2_curve"], 0))
    gap3   = np.sqrt(np.maximum(best["gap3_curve"], 0))

    ax_gap.plot(steps, gap2, color=POE2_COLOR, linewidth=2.0, linestyle="--",
                label="PoE-2 (no correction)", zorder=3)
    ax_gap.plot(steps, gap3, color=POE3_COLOR, linewidth=2.0, linestyle="-",
                label=f'PoE-3 + "{best["correction_prompt"]}"', zorder=3)
    ax_gap.fill_between(steps, gap2, gap3,
                         where=(gap2 >= gap3),
                         color=REDUCE_COLOR, alpha=0.20,
                         label="Gap absorbed by c*")
    ax_gap.fill_between(steps, gap2, gap3,
                         where=(gap2 < gap3),
                         color=INCREASE_COLOR, alpha=0.20,
                         label="Gap added by c*")

    ax_gap.set_xlabel("Denoising step  t  (0 = pure noise  →  49 = clean image)",
                       fontsize=9)
    ax_gap.set_ylabel("√Γ_t^ref  (score gap)", fontsize=9)
    ax_gap.set_title(
        f"Reference gap Γ_t: PoE-2 vs PoE-3(c*)  "
        f"[mean Γ_PoE2={best['gap2_mean']:.0f}  →  "
        f"Γ_PoE3={best['gap3_mean']:.0f}  "
        f"Δ={best['gap_reduction_pct']:+.1f}%]",
        fontsize=9, fontweight="bold",
    )
    ax_gap.legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax_gap.spines["top"].set_visible(False)
    ax_gap.spines["right"].set_visible(False)

    fig.suptitle(
        f'Best correction prompt for  "a cat" × "a dog"  (G6 Collision)',
        fontsize=11, fontweight="bold",
    )
    _save(fig, out_dir, "fig4_best_3row")


# ── Figure 5: gap curves overlay — all 10 on one axes ────────────────────

def fig5_all_curves_overlay(results: list[dict], out_dir: Path) -> None:
    """
    Single axes: PoE-2 baseline (thick dashed) + all 10 PoE-3 curves (thin).
    Useful for seeing at a glance which prompts help early vs late.
    """
    cmap   = plt.get_cmap("tab10")
    steps  = np.arange(len(results[0]["gap2_curve"]))
    gap2   = np.sqrt(np.maximum(results[0]["gap2_curve"], 0))

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(steps, gap2, color=POE2_COLOR, linewidth=2.8, linestyle="--",
            label="PoE-2 baseline", zorder=10)

    for idx, rec in enumerate(results):
        gap3  = np.sqrt(np.maximum(rec["gap3_curve"], 0))
        delta = rec["gap_reduction_pct"]
        lbl   = f'#{rec["rank"]} "{SHORT_LABELS[rec["rank"]-1].replace(chr(10)," ")}"  ({delta:+.1f}%)'
        ax.plot(steps, gap3, color=cmap(idx), linewidth=1.4, alpha=0.85,
                linestyle="-", label=lbl, zorder=5)

    ax.set_xlabel("Denoising step  t  (0 = pure noise  →  49 = clean image)",
                   fontsize=9)
    ax.set_ylabel("√Γ_t^ref  (score gap, sqrt scale)", fontsize=9)
    ax.set_title(
        'All 10 correction prompts vs PoE-2 baseline  —  "a cat" × "a dog"\n'
        "Curves below the dashed baseline = correction prompt reduces gap",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=7, ncol=2, loc="upper right",
               framealpha=0.88, bbox_to_anchor=(1.0, 1.0))
    ax.axhline(0, color="#ccc", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save(fig, out_dir, "fig5_all_curves_overlay")


# ── CLI ───────────────────────────────────────────────────────────────────

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--results-dir", required=True,
                   help="Directory produced by poe3_correction_probe.py.")
    p.add_argument("--out-dir", default=None,
                   help="Where to write figures. Defaults to <results-dir>/figures.")
    p.add_argument("--figures", nargs="*",
                   default=["fig1", "fig2", "fig3", "fig4", "fig5"],
                   choices=["fig1", "fig2", "fig3", "fig4", "fig5"],
                   help="Which figures to generate (default: all).")
    return p


def main() -> None:
    args     = build_arg_parser().parse_args()
    res_dir  = Path(args.results_dir).expanduser().resolve()
    out_dir  = Path(args.out_dir).expanduser().resolve() if args.out_dir \
               else res_dir / "figures"

    print(f"[plot_poe3] results dir : {res_dir}")
    print(f"[plot_poe3] figures dir : {out_dir}")

    results = _load_results(res_dir)
    print(f"[plot_poe3] loaded {len(results)} correction-prompt records")

    figs = set(args.figures)

    if "fig1" in figs:
        print("\n[plot_poe3] fig1 — image grid …")
        fig1_image_grid(results, res_dir, out_dir)

    if "fig2" in figs:
        print("\n[plot_poe3] fig2 — gap curves (10 panels) …")
        fig2_gap_curves(results, out_dir)

    if "fig3" in figs:
        print("\n[plot_poe3] fig3 — bar summary …")
        fig3_bar_summary(results, out_dir)

    if "fig4" in figs:
        print("\n[plot_poe3] fig4 — best correction 3-row panel …")
        fig4_best_3row(results, res_dir, out_dir)

    if "fig5" in figs:
        print("\n[plot_poe3] fig5 — all curves overlay …")
        fig5_all_curves_overlay(results, out_dir)

    print(f"\n[plot_poe3] done.  All figures in {out_dir}")


if __name__ == "__main__":
    main()
