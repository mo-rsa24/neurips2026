"""plot_poe3_search_figures.py
==============================
Plot all candidates from a poe3_search_probe run.

Produces:
  fig_search_grid.pdf/png   — 3-row × N-col image grid (Mono / PoE-2 / PoE-3),
                               columns sorted best → worst gap reduction,
                               border colour = direction, Δ% shown above each col.
  fig_search_bar.pdf/png    — horizontal bar chart, colour-coded by direction.

Usage:
    cd /home-mscluster/mmolefe/Playground/PhD/neurips2026
    python -m scripts.plot_poe3_search_figures \\
        --search-dir /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog/seed_42/search \\
        --out-dir    /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog/seed_42/search/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── style ──────────────────────────────────────────────────────────────────
MONO_COLOR = "#2F4B7C"
POE2_COLOR = "#BC5090"
DPI = 180

DIRECTION_COLORS = {
    "D1-spatial":   "#2A9D8F",
    "D2-photo":     "#E9A800",
    "D3-negation":  "#E76F51",
    "D4-abstract":  "#9B59B6",
}
DIRECTION_LABELS = {
    "D1-spatial":   "D1 — spatial / compositional",
    "D2-photo":     "D2 — photography / scene captions",
    "D3-negation":  "D3 — negation of collapse",
    "D4-abstract":  "D4 — abstract co-existence",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.28,
    "grid.linewidth":    0.6,
})


def _save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"  saved → {p}")
    plt.close(fig)


def _load_img(p: Path) -> np.ndarray | None:
    if p is None or not p.exists():
        return None
    return np.array(Image.open(p).convert("RGB"))


def _find_poe3(search_dir: Path, rank: int) -> Path | None:
    hits = sorted(search_dir.glob(f"poe3_{rank:02d}_*.png"))
    return hits[0] if hits else None


# ── figure: image grid ─────────────────────────────────────────────────────

def fig_search_grid(records: list[dict], search_dir: Path, out_dir: Path) -> None:
    """
    3 rows × N cols.
      Row 0 — Mono        (same image repeated, blue border)
      Row 1 — PoE-2       (same image repeated, magenta border)
      Row 2 — PoE-3(c*)   (one per candidate, border = direction colour)

    Columns sorted best → worst gap reduction.
    Above each column: the c* prompt + Δ% in direction colour.
    """
    # sorted best → worst
    sorted_r = sorted(records, key=lambda r: r["gap_reduction_pct"], reverse=True)
    n_cols = len(sorted_r)

    IMG_H   = 1.70   # inches
    LABEL_H = 0.60   # inches for text under image
    HEAD_H  = 0.50   # inches for header text above each column
    ROW_H   = IMG_H + LABEL_H
    YLABEL_W = 0.72

    fig_w = n_cols * 1.55 + YLABEL_W + 0.3
    fig_h = 3 * ROW_H + HEAD_H + 0.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    fw, fh = fig_w, fig_h

    left0   = YLABEL_W / fw
    col_w   = (fw - YLABEL_W - 0.3) / fw / n_cols
    row_h   = ROW_H / fh
    label_h = LABEL_H / fh
    img_h   = IMG_H / fh
    head_h  = HEAD_H / fh

    mono_img = _load_img(search_dir / "mono.png")
    poe2_img = _load_img(search_dir / "poe2.png")

    row_labels = ["Mono", "PoE-2", "PoE-3\n(c*)"]
    row_label_colors = [MONO_COLOR, POE2_COLOR, "#333333"]

    top_of_content = 1.0 - 0.04   # small top margin

    for col_idx, rec in enumerate(sorted_r):
        c_prompt  = rec["correction_prompt"]
        direction = rec.get("direction", "?")
        delta     = rec["gap_reduction_pct"]
        dir_color = DIRECTION_COLORS.get(direction, "#888")
        rank      = rec["rank"]

        poe3_path = _find_poe3(search_dir, rank)
        poe3_arr  = _load_img(poe3_path)

        images = [mono_img, poe2_img, poe3_arr]

        x_left = left0 + col_idx * col_w

        # ── column header (above row 0) ──
        y_head = top_of_content - head_h
        ax_h = fig.add_axes([x_left, y_head, col_w, head_h])
        ax_h.set_axis_off()
        sign = "▲" if delta > 0 else "▼"
        ax_h.text(0.5, 0.5,
                  f'"{c_prompt}"\n{sign}{abs(delta):.1f}%',
                  ha="center", va="center", fontsize=5.5,
                  color=dir_color, fontweight="bold",
                  transform=ax_h.transAxes, linespacing=1.3)

        for row_idx in range(3):
            y_top = top_of_content - head_h - row_idx * row_h
            y_img = y_top - img_h

            ax_img = fig.add_axes([x_left, y_img, col_w, img_h])
            ax_img.set_xticks([]); ax_img.set_yticks([])

            arr = images[row_idx]
            if arr is not None:
                ax_img.imshow(arr)
            else:
                ax_img.set_facecolor("#eee")
                ax_img.text(0.5, 0.5, "missing", ha="center", va="center",
                            transform=ax_img.transAxes, color="#aaa", fontsize=6)

            # border colour
            if row_idx == 0:
                border_col, lw = MONO_COLOR, 1.2
            elif row_idx == 1:
                border_col, lw = POE2_COLOR, 1.2
            else:
                border_col = dir_color
                lw = 2.2 if delta > 0 else 1.4

            for sp in ax_img.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(lw)

            # row label on leftmost column only
            if col_idx == 0:
                ax_img.set_ylabel(row_labels[row_idx],
                                  fontsize=8, rotation=0,
                                  labelpad=38, va="center",
                                  fontweight="bold",
                                  color=row_label_colors[row_idx])

            # sub-label under image
            y_lbl = y_img - label_h
            ax_lbl = fig.add_axes([x_left, y_lbl, col_w, label_h])
            ax_lbl.set_axis_off()
            if row_idx == 0:
                txt = '"a cat and a dog"'
            elif row_idx == 1:
                txt = '"a cat"  +  "a dog"'
            else:
                txt = f'"a cat"  +  "a dog"\n+  "{c_prompt}"'
            ax_lbl.text(0.5, 1.0, txt,
                        ha="center", va="top", fontsize=5.0,
                        color="#333", transform=ax_lbl.transAxes,
                        style="italic", linespacing=1.3)

    # direction legend
    legend_patches = [
        mpatches.Patch(facecolor=DIRECTION_COLORS[k], alpha=0.85, label=DIRECTION_LABELS[k])
        for k in ["D1-spatial", "D2-photo", "D3-negation", "D4-abstract"]
    ]
    fig.legend(handles=legend_patches, fontsize=7, loc="lower center",
               ncol=4, framealpha=0.9, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(
        'Correction-prompt search: "a cat" × "a dog"  |  all 32 candidates, sorted best → worst\n'
        "Border colour = direction  |  ▲ = gap reduced  ▼ = gap increased  |  seed 42",
        fontsize=9, fontweight="bold", y=0.995,
    )
    _save(fig, out_dir, "fig_search_grid")


# ── figure: bar chart ──────────────────────────────────────────────────────

def fig_search_bar(records: list[dict], out_dir: Path) -> None:
    sorted_r = sorted(records, key=lambda r: r["gap_reduction_pct"], reverse=True)

    labels   = [r["correction_prompt"] for r in sorted_r]
    values   = np.array([r["gap_reduction_pct"] for r in sorted_r])
    dirs     = [r.get("direction", "?") for r in sorted_r]
    colors   = [DIRECTION_COLORS.get(d, "#888") for d in dirs]

    fig, ax = plt.subplots(figsize=(11, 0.38 * len(sorted_r) + 2.5))
    y = np.arange(len(sorted_r))

    ax.barh(y, values, color=colors, alpha=0.82, height=0.65, zorder=2)
    ax.axvline(0, color="#444", linewidth=1.0, zorder=3)

    for i, (v, lbl) in enumerate(zip(values, labels)):
        xoff = 0.8 if v >= 0 else -0.8
        ha   = "left" if v >= 0 else "right"
        ax.text(v + xoff, i, f"{v:+.1f}%",
                va="center", ha=ha, fontsize=7.5, color="#111")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Gap reduction   Δ = (Γ_PoE2 − Γ_PoE3) / Γ_PoE2   (%)\n"
        "Positive = c* reduces the interaction gap  |  seed 42",
        fontsize=9,
    )
    ax.set_title(
        '"a cat" × "a dog"  —  correction-prompt search across 4 directions (32 candidates)\n'
        "No cat/dog identity tokens in any c*",
        fontsize=10, fontweight="bold",
    )

    legend_patches = [
        mpatches.Patch(facecolor=DIRECTION_COLORS[k], alpha=0.85, label=DIRECTION_LABELS[k])
        for k in ["D1-spatial", "D2-photo", "D3-negation", "D4-abstract"]
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    _save(fig, out_dir, "fig_search_bar")


# ── figure: gap curves for top-K ──────────────────────────────────────────

def fig_search_topk_curves(records: list[dict], out_dir: Path, top_k: int = 8) -> None:
    """Gap curves (√Γ_t) for the top-K candidates vs PoE-2 baseline."""
    sorted_r = sorted(records, key=lambda r: r["gap_reduction_pct"], reverse=True)
    top      = sorted_r[:top_k]
    steps    = np.arange(50)

    # PoE-2 baseline — same for all, take from first record
    g2 = np.sqrt(np.maximum(np.array(sorted_r[0]["gap2_curve"]), 0))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, g2, color=POE2_COLOR, lw=2.5, ls="--",
            label="PoE-2 baseline  (no c*)", zorder=10)
    ax.axhline(0, color=MONO_COLOR, lw=1.8, ls=":",
               label="Mono reference  (Γ = 0)", zorder=9)

    cmap = plt.get_cmap("tab10")
    for i, rec in enumerate(top):
        direction = rec.get("direction", "?")
        col = DIRECTION_COLORS.get(direction, cmap(i))
        g3  = np.sqrt(np.maximum(np.array(rec["gap3_curve"]), 0))
        delta = rec["gap_reduction_pct"]
        sign  = "▲" if delta > 0 else "▼"
        ax.plot(steps, g3, color=col, lw=1.8,
                label=f'[{direction}]  "{rec["correction_prompt"]}"  {sign}{abs(delta):.1f}%',
                zorder=5)

    ax.set_xlabel("Denoising step  t  (0 = noise  →  49 = image)", fontsize=9)
    ax.set_ylabel("√Γ_t  (score gap from Mono)", fontsize=9)
    ax.set_title(
        f'Top-{top_k} candidates: √Γ_t curves vs PoE-2 baseline\n'
        '"a cat" × "a dog"  |  seed 42  |  lower = better',
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    _save(fig, out_dir, f"fig_search_top{top_k}_curves")


# ── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search-dir", required=True,
                   help="Output dir of poe3_search_probe.py (contains results.json)")
    p.add_argument("--out-dir", default=None,
                   help="Where to write figures. Default: <search-dir>/figures")
    p.add_argument("--top-k", type=int, default=8,
                   help="How many top candidates to show in the curve figure (default: 8)")
    args = p.parse_args()

    search_dir = Path(args.search_dir).expanduser().resolve()
    out_dir    = Path(args.out_dir).expanduser().resolve() if args.out_dir \
                 else search_dir / "figures"

    results_path = search_dir / "results.json"
    if not results_path.exists():
        print(f"ERROR: {results_path} not found.", file=sys.stderr)
        sys.exit(1)

    records = json.loads(results_path.read_text())
    print(f"[search_fig] {len(records)} candidates loaded from {results_path}")
    print(f"[search_fig] output dir: {out_dir}")

    print("\n[search_fig] fig_search_bar ...")
    fig_search_bar(records, out_dir)

    print("\n[search_fig] fig_search_grid ...")
    fig_search_grid(records, search_dir, out_dir)

    print(f"\n[search_fig] fig_search_top{args.top_k}_curves ...")
    fig_search_topk_curves(records, out_dir, top_k=args.top_k)

    print(f"\n[search_fig] done.  Figures in {out_dir}")


if __name__ == "__main__":
    main()
