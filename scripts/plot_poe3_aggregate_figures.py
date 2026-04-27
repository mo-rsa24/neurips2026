"""plot_poe3_aggregate_figures.py
=================================
Generate figures from aggregate_results.json (mean ± std across all seeds).

Reads:  <results-dir>/aggregate_results.json
        <results-dir>/seed_*/results.json   (for per-seed gap curves)
        <results-dir>/seed_42/{mono,poe2,poe3_*.png}  (representative images)

Produces:
  fig_agg_bar.pdf/png   — ranked bar chart with mean ± std error bars
  fig_agg_curves.pdf/png — 10-panel gap curves, mean ± SEM band across seeds
  fig_agg_grid.pdf/png  — image grid using seed_42 images

Usage:
    python -m scripts.plot_poe3_aggregate_figures \
        --results-dir /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog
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
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── style (match paper) ───────────────────────────────────────────────────
MONO_COLOR  = "#2F4B7C"
POE2_COLOR  = "#BC5090"
POE3_COLOR  = "#FF7C43"
REDUCE_COLOR   = "#2ca02c"
INCREASE_COLOR = "#d62728"
DPI = 180

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.6,
})

SHORT_LABELS = {
    "a cat and a dog together":           "cat+dog\ntogether",
    "a cat next to a dog":                "cat next\nto dog",
    "pets":                               "pets",
    "animals playing":                    "animals\nplaying",
    "a living room with animals":         "living room\nw/ animals",
    "a cat and a dog sitting together":   "sitting\ntogether",
    "friendly animals":                   "friendly\nanimals",
    "two different animals":              "two diff.\nanimals",
    "animals":                            "animals",
    "a cat and a dog that are not fighting": "not\nfighting",
}

def _save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"  saved → {p}")
    plt.close(fig)

def _load_img(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))

def _find_poe3(seed_dir: Path, rank: int) -> Path | None:
    hits = sorted(seed_dir.glob(f"poe3_{rank:02d}_*.png"))
    return hits[0] if hits else None

# ── figure: aggregate bar chart ───────────────────────────────────────────
def fig_agg_bar(agg: list[dict], out_dir: Path) -> None:
    sorted_r = sorted(agg, key=lambda r: r["gap_reduction_mean"], reverse=True)

    labels  = [SHORT_LABELS.get(r["correction_prompt"], r["correction_prompt"])
               .replace("\n", " ")
               for r in sorted_r]
    means   = np.array([r["gap_reduction_mean"] for r in sorted_r])
    stds    = np.array([r["gap_reduction_std"]  for r in sorted_r])
    n       = np.array([r["n_seeds"]            for r in sorted_r])
    sems    = stds / np.sqrt(n)
    colors  = [REDUCE_COLOR if m > 0 else INCREASE_COLOR for m in means]

    fig, ax = plt.subplots(figsize=(10, 0.7 * len(sorted_r) + 2.0))
    y = np.arange(len(sorted_r))

    ax.barh(y, means, color=colors, alpha=0.80, height=0.55, zorder=2)
    ax.errorbar(means, y, xerr=sems, fmt="none",
                ecolor="#333", elinewidth=1.5, capsize=4, zorder=4)

    # per-seed dots
    for i, rec in enumerate(sorted_r):
        per = [s["gap_reduction_pct"] for s in rec["per_seed"]]
        ax.scatter(per, [i] * len(per), color="#555", s=18, zorder=5, alpha=0.7)

    # annotate mean value
    for i, (m, s) in enumerate(zip(means, sems)):
        xoff = 1.5 if m >= 0 else -1.5
        ha   = "left" if m >= 0 else "right"
        ax.text(m + xoff, i, f"{m:+.1f}% ± {s:.1f}",
                va="center", ha=ha, fontsize=8, color="#222")

    ax.axvline(0, color="#555", linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Gap reduction  Δ = (Γ_PoE2 − Γ_PoE3) / Γ_PoE2  (%)\n"
                  "mean ± SEM across 5 seeds   •  dots = individual seeds", fontsize=9)
    ax.set_title(
        '"a cat" × "a dog"  —  correction prompt ranking\n'
        "Positive = prompt reduces PoE interaction gap",
        fontsize=11, fontweight="bold",
    )
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=REDUCE_COLOR,   alpha=0.8, label="Gap reduced  (c* helps)"),
        Patch(facecolor=INCREASE_COLOR, alpha=0.8, label="Gap increased (c* hurts)"),
    ], fontsize=8, loc="lower right")

    fig.tight_layout()
    _save(fig, out_dir, "fig_agg_bar")


# ── figure: per-prompt gap curves, mean ± SEM across seeds ───────────────
def fig_agg_curves(agg: list[dict], seed_dirs: list[Path], out_dir: Path) -> None:
    # Load per-seed gap curves for each prompt
    # seed results.json has gap2_curve and gap3_curve per record
    prompt_to_curves: dict[str, dict] = {}
    for sd in seed_dirs:
        rp = sd / "results.json"
        if not rp.exists():
            continue
        for rec in json.loads(rp.read_text()):
            p = rec["correction_prompt"]
            if p not in prompt_to_curves:
                prompt_to_curves[p] = {"gap2": [], "gap3": []}
            prompt_to_curves[p]["gap2"].append(rec["gap2_curve"])
            prompt_to_curves[p]["gap3"].append(rec["gap3_curve"])

    n_cols = 5
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.0 * n_rows),
                              sharey=True, sharex=True)
    axes = axes.flatten()

    # Sort by mean gap reduction (best first)
    sorted_agg = sorted(agg, key=lambda r: r["gap_reduction_mean"], reverse=True)
    steps = np.arange(50)

    for idx, rec in enumerate(sorted_agg):
        ax     = axes[idx]
        prompt = rec["correction_prompt"]
        delta  = rec["gap_reduction_mean"]
        sem_d  = rec["gap_reduction_std"] / np.sqrt(rec["n_seeds"])
        dcol   = REDUCE_COLOR if delta > 0 else INCREASE_COLOR
        short  = SHORT_LABELS.get(prompt, prompt).replace("\n", " ")

        curves = prompt_to_curves.get(prompt, {})
        gap2_all = np.array(curves.get("gap2", []))
        gap3_all = np.array(curves.get("gap3", []))

        if gap2_all.size:
            g2_mean = np.sqrt(np.maximum(gap2_all.mean(0), 0))
            g2_sem  = gap2_all.std(0) / np.sqrt(len(gap2_all))
            g2_sem_sq = g2_sem / (2 * g2_mean + 1e-9)  # error propagation through sqrt

            g3_mean = np.sqrt(np.maximum(gap3_all.mean(0), 0))
            g3_sem  = gap3_all.std(0) / np.sqrt(len(gap3_all))
            g3_sem_sq = g3_sem / (2 * g3_mean + 1e-9)

            ax.plot(steps, g2_mean, color=POE2_COLOR, lw=1.8, ls="--",
                    label="PoE-2", zorder=3)
            ax.fill_between(steps, g2_mean - g2_sem_sq, g2_mean + g2_sem_sq,
                             color=POE2_COLOR, alpha=0.15, zorder=2)

            ax.plot(steps, g3_mean, color=POE3_COLOR, lw=1.8, ls="-",
                    label="PoE-3", zorder=3)
            ax.fill_between(steps, g3_mean - g3_sem_sq, g3_mean + g3_sem_sq,
                             color=POE3_COLOR, alpha=0.15, zorder=2)

            ax.fill_between(steps, g2_mean, g3_mean,
                             where=(g2_mean >= g3_mean),
                             color=REDUCE_COLOR, alpha=0.12)
            ax.fill_between(steps, g2_mean, g3_mean,
                             where=(g2_mean < g3_mean),
                             color=INCREASE_COLOR, alpha=0.12)

        ax.set_title(f'"{short}"\n{delta:+.1f}% ± {sem_d:.1f}',
                     fontsize=8, color=dcol, fontweight="bold", pad=3)
        ax.set_xlabel("Step t", fontsize=7)
        if idx % n_cols == 0:
            ax.set_ylabel("√Γ_t", fontsize=8)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.85)

    fig.suptitle(
        "Reference gap √Γ_t: PoE-2 vs PoE-3(c*)  —  mean ± SEM across 5 seeds\n"
        '"a cat" × "a dog"   (panels sorted best → worst reduction)',
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, out_dir, "fig_agg_curves")


# ── figure: image grid using seed_42 as representative ───────────────────
def fig_agg_grid(agg: list[dict], rep_seed_dir: Path, out_dir: Path) -> None:
    sorted_agg = sorted(agg, key=lambda r: r["gap_reduction_mean"], reverse=True)
    n_cols = len(sorted_agg)

    mono_img = _load_img(rep_seed_dir / "mono.png")
    poe2_img = _load_img(rep_seed_dir / "poe2.png")

    fig = plt.figure(figsize=(2.4 * n_cols + 1.0, 2.4 * 3 + 1.6))
    outer = gridspec.GridSpec(3, n_cols, figure=fig,
                               hspace=0.06, wspace=0.04,
                               left=0.07, right=0.99,
                               top=0.87, bottom=0.02)

    for col, rec in enumerate(sorted_agg):
        rank   = rec["rank"]
        delta  = rec["gap_reduction_mean"]
        sem_d  = rec["gap_reduction_std"] / np.sqrt(rec["n_seeds"])
        dcol   = REDUCE_COLOR if delta > 0 else INCREASE_COLOR
        short  = SHORT_LABELS.get(rec["correction_prompt"],
                                   rec["correction_prompt"])
        poe3_path = _find_poe3(rep_seed_dir, rank)
        poe3_img  = _load_img(poe3_path) if poe3_path else None

        for row in range(3):
            ax = fig.add_subplot(outer[row, col])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

            if row == 0:
                ax.imshow(mono_img)
                if col == 0:
                    ax.set_ylabel("Mono", fontsize=8, rotation=0,
                                  labelpad=34, va="center",
                                  fontweight="bold", color=MONO_COLOR)
                ax.set_title(f"{short}\n{delta:+.1f}%±{sem_d:.0f}",
                             fontsize=6.5, color=dcol,
                             fontweight="bold", pad=2)

            elif row == 1:
                ax.imshow(poe2_img)
                if col == 0:
                    ax.set_ylabel("PoE-2", fontsize=8, rotation=0,
                                  labelpad=34, va="center",
                                  fontweight="bold", color=POE2_COLOR)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(POE2_COLOR)
                    sp.set_linewidth(1.4)

            else:
                if poe3_img is not None:
                    ax.imshow(poe3_img)
                else:
                    ax.set_facecolor("#eee")
                    ax.text(0.5, 0.5, "missing", ha="center", va="center",
                            transform=ax.transAxes, fontsize=7, color="#aaa")
                if col == 0:
                    ax.set_ylabel("PoE-3\n(c*)", fontsize=8, rotation=0,
                                  labelpad=34, va="center",
                                  fontweight="bold", color=POE3_COLOR)
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(dcol)
                    sp.set_linewidth(2.0)

    fig.suptitle(
        '"a cat" × "a dog"  —  PoE-3 correction probe  (sorted best → worst, images from seed 42)\n'
        "Border: green = gap reduced, red = gap increased   "
        "Header: mean Δ% ± SEM across 5 seeds",
        fontsize=9, fontweight="bold", y=0.97,
    )
    _save(fig, out_dir, "fig_agg_grid")


# ── CLI ───────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--rep-seed", default="42",
                   help="Seed directory to use for representative images (default: 42).")
    args = p.parse_args()

    res_dir     = Path(args.results_dir).expanduser().resolve()
    out_dir     = Path(args.out_dir).expanduser().resolve() if args.out_dir \
                  else res_dir / "figures_aggregate"
    rep_seed_dir = res_dir / f"seed_{args.rep_seed}"

    agg_path = res_dir / "aggregate_results.json"
    if not agg_path.exists():
        print(f"ERROR: {agg_path} not found.", file=sys.stderr)
        sys.exit(1)

    agg = json.loads(agg_path.read_text())
    seed_dirs = sorted(res_dir.glob("seed_*"))

    print(f"[agg_fig] results dir  : {res_dir}")
    print(f"[agg_fig] output dir   : {out_dir}")
    print(f"[agg_fig] rep seed dir : {rep_seed_dir}")
    print(f"[agg_fig] seeds found  : {[s.name for s in seed_dirs]}")

    print("\n[agg_fig] fig_agg_bar ...")
    fig_agg_bar(agg, out_dir)

    print("\n[agg_fig] fig_agg_curves ...")
    fig_agg_curves(agg, seed_dirs, out_dir)

    if rep_seed_dir.exists():
        print("\n[agg_fig] fig_agg_grid ...")
        fig_agg_grid(agg, rep_seed_dir, out_dir)
    else:
        print(f"[agg_fig] WARNING: rep seed dir {rep_seed_dir} not found, skipping grid.")

    print(f"\n[agg_fig] done.  Figures in {out_dir}")


if __name__ == "__main__":
    main()
