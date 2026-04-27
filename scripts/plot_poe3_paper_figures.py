"""plot_poe3_paper_figures.py
============================
Produces three publication figures for the PoE-3 correction probe.

  fig_A_image_grid.pdf/png
      3-row × 10-col image grid.
      Row labels show full prompt composition separated by +.
      No numeric statistics in the grid — clean for paper.

  fig_B_gap_curves.pdf/png
      Gap curves comparing Mono (=0 reference) vs PoE-2 vs PoE-3(c*)
      for the 4 chosen correction prompts, mean ± SEM across 5 seeds.
      Arranged as 2×2 panel, one panel per correction prompt.

  fig_C_recovery_ranking.pdf/png
      Interaction-term recovery figure:
        - Top: bar chart ranking 4 prompts by mean Γ_t^(3) (lower = more recovery)
        - Bottom: recovery fraction R = (Γ^(2) - Γ^(3)) / Γ^(2) per timestep
          for all 4 prompts on one axes — shows WHEN each c* recovers the interaction.

Usage:
    cd /home-mscluster/mmolefe/Playground/PhD/neurips2026
    python -m scripts.plot_poe3_paper_figures \\
        --results-dir /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog \\
        --out-dir     /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog/paper_figures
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

# ── style ──────────────────────────────────────────────────────────────────
MONO_COLOR  = "#2F4B7C"   # deep blue
POE2_COLOR  = "#BC5090"   # magenta
ZERO_COLOR  = "#888888"   # mono reference line (gap = 0)
DPI = 180

# Colours per correction prompt
C_COLORS = {
    "together":                                    "#E6631A",
    "one next to the other":                       "#2A9D8F",
    "an object on the left and an object on the right": "#9B59B6",
    "sitting together":                            "#C0392B",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.28,
    "grid.linewidth":    0.6,
    "figure.dpi":        DPI,
})

# Correction prompts used in the 10-column grid (rank order 1-10)
ALL_PROMPTS_RANKED = [
    "together",
    "one next to the other",
    "an object on the left and an object on the right",
    "animals playing",
    "a living room with animals",
    "sitting together",
    "two of them side by side",
    "two different animals",
    "animals",
    "that are not fighting",
]

# The 4 chosen prompts for the ablation figures
CHOSEN = [
    "together",
    "one next to the other",
    "sitting together",
    "an object on the left and an object on the right",
]

PROMPT_A    = "a cat"
PROMPT_B    = "a dog"
PROMPT_MONO = "a cat and a dog"

# Prompts are already short — identity function keeps call sites uniform
def _short_c(c_prompt: str) -> str:
    return c_prompt

# ── helpers ────────────────────────────────────────────────────────────────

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


def _collect_result_files(results_dir: Path) -> list[Path]:
    """
    Return all results.json files to aggregate.
    - If results_dir itself contains results.json → single-seed mode.
    - Otherwise glob seed_*/results.json.
    """
    direct = results_dir / "results.json"
    if direct.exists():
        return [direct]
    return sorted(p for p in results_dir.glob("seed_*/results.json") if p.exists())


def _load_curves(results_dir: Path, prompts: list[str]) -> dict[str, dict]:
    """
    Returns {prompt: {gap2: (n,50), gap3: (n,50)}} across all seeds.
    gap2 is the same for every prompt (PoE-2 baseline), included per-prompt
    for convenience.
    Only records whose correction_prompt matches the current prompt list are used.
    """
    data = {p: {"gap2": [], "gap3": []} for p in prompts}
    for rp in _collect_result_files(results_dir):
        for rec in json.loads(rp.read_text()):
            if rec["correction_prompt"] in data:
                data[rec["correction_prompt"]]["gap2"].append(rec["gap2_curve"])
                data[rec["correction_prompt"]]["gap3"].append(rec["gap3_curve"])
    return {p: {"gap2": np.array(v["gap2"]), "gap3": np.array(v["gap3"])}
            for p, v in data.items()}


# ══════════════════════════════════════════════════════════════════════════
# Figure A — image grid with full prompt labels, no statistics
# ══════════════════════════════════════════════════════════════════════════

def fig_A_image_grid(results_dir: Path, rep_seed_dir: Path, out_dir: Path) -> None:
    """
    3 rows × 10 columns.

    Column header (above each column): the c* correction prompt, no stats.

    Row 1 — Mono
        Label under image:  "a cat and a dog"
    Row 2 — PoE-2
        Label under image:  "a cat  +  a dog"
    Row 3 — PoE-3(c*)
        Label under image:  "a cat  +  a dog  +  <c*>"

    Sorted by aggregate gap-reduction best → worst (using aggregate_results.json).
    """
    # Sort columns by gap reduction.
    # Priority: aggregate_results.json (multi-seed) → single-seed results.json → static order.
    agg_path    = results_dir / "aggregate_results.json"
    direct_path = results_dir / "results.json"
    if agg_path.exists():
        agg = json.loads(agg_path.read_text())
        # Filter to only prompts in the current ALL_PROMPTS_RANKED list
        agg = [r for r in agg if r["correction_prompt"] in ALL_PROMPTS_RANKED]
        sorted_agg = sorted(agg, key=lambda r: r["gap_reduction_mean"], reverse=True)
        col_order      = [r["correction_prompt"] for r in sorted_agg]
        rank_by_prompt = {r["correction_prompt"]: r["rank"] for r in agg}
    elif direct_path.exists():
        recs = json.loads(direct_path.read_text())
        recs = [r for r in recs if r["correction_prompt"] in ALL_PROMPTS_RANKED]
        sorted_recs    = sorted(recs, key=lambda r: r["gap_reduction_pct"], reverse=True)
        col_order      = [r["correction_prompt"] for r in sorted_recs]
        rank_by_prompt = {r["correction_prompt"]: r["rank"] for r in recs}
    else:
        col_order      = ALL_PROMPTS_RANKED
        rank_by_prompt = {p: i+1 for i, p in enumerate(ALL_PROMPTS_RANKED)}

    n_cols = len(col_order)
    IMG_H     = 1.80   # inches per image row
    LABEL_H   = 0.55   # inches for prompt label under each image (taller for wrapping)
    ROW_H     = IMG_H + LABEL_H
    YLABEL_W  = 0.70   # left margin for row labels

    fig_w = n_cols * 1.65 + YLABEL_W + 0.3
    fig_h = 3 * ROW_H + 0.5   # no header row

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Manual axes placement (normalised coords)
    fw, fh = fig_w, fig_h
    left0   = YLABEL_W / fw
    col_w   = (fw - YLABEL_W - 0.3) / fw / n_cols
    row_h   = ROW_H / fh
    label_h = LABEL_H / fh
    img_h   = IMG_H / fh

    mono_img = _load_img(rep_seed_dir / "mono.png")
    poe2_img = _load_img(rep_seed_dir / "poe2.png")

    row_labels = ["Mono", "PoE-2", "PoE-3\n(c*)"]
    row_colors = [MONO_COLOR, POE2_COLOR, "#333333"]

    # Sub-labels shown beneath each image — clearly state the prompt composition.
    # For row 3 (PoE-3), strip any "a cat and a dog" prefix from c* so we only
    # show the unique relational part (e.g. "together" not "a cat and a dog together").
    def make_sublabels(c_prompt: str) -> list[str]:
        return [
            f'"{PROMPT_MONO}"',
            f'"{PROMPT_A}"  +  "{PROMPT_B}"',
            f'"{PROMPT_A}"  +  "{PROMPT_B}"\n+  "{_short_c(c_prompt)}"',
        ]

    for col_idx, c_prompt in enumerate(col_order):
        rank      = rank_by_prompt[c_prompt]
        poe3_path = _find_poe3(rep_seed_dir, rank)
        poe3_img  = _load_img(poe3_path) if poe3_path else None

        images    = [mono_img, poe2_img, poe3_img]
        sublabels = make_sublabels(c_prompt)

        x_left     = left0 + col_idx * col_w
        top_of_col = 1.0 - 0.06   # small top margin, no header row

        for row_idx in range(3):
            y_top = top_of_col - row_idx * row_h
            y_img = y_top - img_h

            # image axes
            ax_img = fig.add_axes([x_left, y_img, col_w, img_h])
            ax_img.set_xticks([]); ax_img.set_yticks([])

            img = images[row_idx]
            if img is not None:
                ax_img.imshow(img)
            else:
                ax_img.set_facecolor("#eee")
                ax_img.text(0.5, 0.5, "missing", ha="center", va="center",
                             transform=ax_img.transAxes, color="#aaa", fontsize=7)

            border_col = {0: MONO_COLOR, 1: POE2_COLOR, 2: "#444444"}[row_idx]
            for sp in ax_img.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.6 if row_idx < 2 else 2.0)

            # row label on leftmost column only
            if col_idx == 0:
                ax_img.set_ylabel(row_labels[row_idx],
                                  fontsize=9, rotation=0,
                                  labelpad=40, va="center",
                                  fontweight="bold",
                                  color=row_colors[row_idx])

            # prompt composition label under image
            y_lbl = y_img - label_h
            ax_lbl = fig.add_axes([x_left, y_lbl, col_w, label_h])
            ax_lbl.set_axis_off()
            ax_lbl.text(0.5, 1.0, sublabels[row_idx],
                        ha="center", va="top", fontsize=6.0,
                        color="#333", transform=ax_lbl.transAxes,
                        style="italic", linespacing=1.4)

    fig.suptitle(
        "Does a third prompt recover the PoE interaction gap?   "
        '"a cat"  ×  "a dog"',
        fontsize=10, fontweight="bold", y=0.995,
    )
    _save(fig, out_dir, "fig_A_image_grid")


# ══════════════════════════════════════════════════════════════════════════
# Figure B — Mono vs PoE-2 vs PoE-3 gap curves (2×2, one per chosen c*)
# ══════════════════════════════════════════════════════════════════════════

def fig_B_gap_curves(curves: dict[str, dict], out_dir: Path) -> None:
    """
    2 rows × 2 columns.  Each panel = one chosen correction prompt.

    Three curves per panel:
      - Mono reference = horizontal line at 0 (by definition, it IS the reference)
      - PoE-2 gap  Γ_t^(2) = ||ε_mono - ε_PoE2||²   (magenta dashed)
      - PoE-3 gap  Γ_t^(3) = ||ε_mono - ε_PoE3(c*)||² (colour per prompt, solid)

    Shaded area between PoE-2 and PoE-3 = interaction recovered (green) or lost (red).
    Mean ± SEM across 5 seeds.  sqrt scale on y (matches paper style).
    """
    steps = np.arange(50)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, c_prompt in enumerate(CHOSEN):
        ax    = axes[idx]
        col   = C_COLORS[c_prompt]
        d     = curves[c_prompt]
        n     = len(d["gap2"])

        g2    = np.sqrt(np.maximum(d["gap2"], 0))   # (n, 50)
        g3    = np.sqrt(np.maximum(d["gap3"], 0))

        g2_mean = g2.mean(0);  g2_sem = g2.std(0) / np.sqrt(n)
        g3_mean = g3.mean(0);  g3_sem = g3.std(0) / np.sqrt(n)

        # Mono reference = 0 (it is the reference signal by construction)
        ax.axhline(0, color=MONO_COLOR, linewidth=2.2, linestyle=":",
                   label="Mono (reference  Γ = 0)", zorder=5)

        # PoE-2 gap
        ax.plot(steps, g2_mean, color=POE2_COLOR, linewidth=2.0, linestyle="--",
                label=r"PoE-2: $\Gamma_t^{(2)} = \|\varepsilon_{mono} - \varepsilon_{PoE2}\|$",
                zorder=4)
        ax.fill_between(steps, g2_mean - g2_sem, g2_mean + g2_sem,
                         color=POE2_COLOR, alpha=0.14, zorder=3)

        # PoE-3 gap
        ax.plot(steps, g3_mean, color=col, linewidth=2.0, linestyle="-",
                label=r"PoE-3: $\Gamma_t^{(3)} = \|\varepsilon_{mono} - \varepsilon_{PoE3}\|$",
                zorder=4)
        ax.fill_between(steps, g3_mean - g3_sem, g3_mean + g3_sem,
                         color=col, alpha=0.14, zorder=3)

        # Recovery shading
        ax.fill_between(steps, g2_mean, g3_mean,
                         where=(g2_mean > g3_mean),
                         color="#2ca02c", alpha=0.18,
                         label="Interaction recovered by c*")
        ax.fill_between(steps, g2_mean, g3_mean,
                         where=(g2_mean <= g3_mean),
                         color="#d62728", alpha=0.18,
                         label="Interaction worsened by c*")

        # Mean reduction scalar
        mean_red = 100 * (d["gap2"].mean() - d["gap3"].mean()) / (d["gap2"].mean() + 1e-9)
        ax.set_title(f'c* = "{_short_c(c_prompt)}"\nmean recovery = {mean_red:+.1f}%',
                     fontsize=9, fontweight="bold",
                     color="#2ca02c" if mean_red > 0 else "#d62728", pad=4)

        ax.set_xlabel("Denoising step  t  (0 = noise  →  49 = image)", fontsize=8)
        if idx % 2 == 0:
            ax.set_ylabel("√Γ_t  (score gap from Mono)", fontsize=8)

        ax.legend(fontsize=7, loc="upper right", framealpha=0.88)

    fig.suptitle(
        "Interaction gap curves  —  Mono vs PoE-2 vs PoE-3(c*)\n"
        r"$\Gamma_t^{(2)} = \|\varepsilon^{mono}(x_t) - \varepsilon^{PoE2}(x_t)\|$     "
        r"$\Gamma_t^{(3)} = \|\varepsilon^{mono}(x_t) - \varepsilon^{PoE3}_{c^*}(x_t)\|$     "
        "mean ± SEM,  n = 5 seeds     \"a cat\"  ×  \"a dog\"",
        fontsize=9.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    _save(fig, out_dir, "fig_B_gap_curves")


# ══════════════════════════════════════════════════════════════════════════
# Figure C — Recovery ranking + timestep recovery profile
# ══════════════════════════════════════════════════════════════════════════

def fig_C_recovery_ranking(curves: dict[str, dict], out_dir: Path) -> None:
    """
    Two-panel figure.

    Top panel: Horizontal bar chart.
        x-axis = mean Γ_t^(3) across all t and seeds (lower = more recovery).
        Also shows Γ_t^(2) as a reference bar.
        Sorted best → worst.
        This answers: which c* brings ε_PoE3 closest to ε_mono?

    Bottom panel: Timestep recovery fraction R_t for all 4 prompts on one axes.
        R_t(c*) = (Γ_t^(2) − Γ_t^(3)) / Γ_t^(2)
        R_t > 0 = gap reduced at this step (interaction partially recovered).
        R_t < 0 = gap enlarged at this step.
        Also draws R_t = 0 (PoE-2 baseline).

    Scientific validity note (shown as caption):
        Comparing (Mono vs PoE-2), (Mono vs PoE-3), and (PoE-2 vs PoE-3) is valid
        because all three use the same reference trajectory x_t^{mono} and the same
        monolithic score as the reference signal.  The three gaps are not independent
        — they satisfy the triangle:
            Γ^(2→3) ≤ Γ^(mono→2) + Γ^(mono→3)
        — and R_t = 1 - Γ^(mono→3)/Γ^(mono→2) is a well-defined recovery fraction.
    """
    steps = np.arange(50)

    # ── compute summary scalars ────────────────────────────────────────────
    records = []
    for c_prompt in CHOSEN:
        d = curves[c_prompt]
        g2_all = d["gap2"].mean()          # mean over seeds and time
        g3_all = d["gap3"].mean()
        n = len(d["gap2"])
        g3_mean_t = d["gap3"].mean(0)      # (50,)
        g2_mean_t = d["gap2"].mean(0)
        g3_sem_t  = d["gap3"].std(0) / np.sqrt(n)

        # Recovery fraction per timestep
        R_t = (g2_mean_t - g3_mean_t) / (g2_mean_t + 1e-9)

        records.append({
            "prompt":   c_prompt,
            "g2_mean":  float(g2_all),
            "g3_mean":  float(g3_all),
            "recovery": float((g2_all - g3_all) / (g2_all + 1e-9)),
            "R_t":      R_t,
            "g3_mean_t": g3_mean_t,
            "g3_sem_t":  g3_sem_t,
            "g2_mean_t": g2_mean_t,
        })

    records.sort(key=lambda r: r["g3_mean"])  # lowest Γ^(3) = best recovery

    # ── layout ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(11, 8))
    gs  = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1, 1.6],
                             hspace=0.42, top=0.91, bottom=0.10)

    # ── TOP: bar chart ─────────────────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[0])
    y = np.arange(len(records))

    # PoE-2 reference bar (same for all, shown in background)
    g2_ref = records[0]["g2_mean"]
    ax_bar.barh(y, [g2_ref] * len(records),
                color=POE2_COLOR, alpha=0.18, height=0.55,
                label=f"PoE-2 baseline  (Γ̄$^{{(2)}}$ = {g2_ref:.0f})")

    # PoE-3 bars
    g3_vals = [r["g3_mean"] for r in records]
    bar_cols = [C_COLORS[r["prompt"]] for r in records]
    ax_bar.barh(y, g3_vals, color=bar_cols, alpha=0.85, height=0.55,
                label="PoE-3(c*)  Γ̄$^{(3)}$  (lower = more recovery)", zorder=3)

    # Δ annotation
    for i, rec in enumerate(records):
        pct = 100 * rec["recovery"]
        col = "#2ca02c" if pct > 0 else "#d62728"
        ax_bar.text(rec["g3_mean"] + 30, i,
                    f"{pct:+.1f}% recovery",
                    va="center", fontsize=8.5, color=col, fontweight="bold")

    ax_bar.axvline(g2_ref, color=POE2_COLOR, linewidth=1.8,
                   linestyle="--", zorder=4, label="_nolegend_")
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([f'"{_short_c(r["prompt"])}"' for r in records], fontsize=9)
    ax_bar.set_xlabel("Mean √Γ̄_t  (score gap from Mono across all timesteps)\n"
                       "Lower = closer to monolithic = more interaction recovered", fontsize=8.5)
    ax_bar.set_title(
        "Interaction recovery ranking  —  which c* brings PoE-3 closest to Mono?",
        fontsize=10, fontweight="bold",
    )
    ax_bar.invert_yaxis()
    ax_bar.legend(fontsize=8, loc="lower right")

    # ── BOTTOM: R_t recovery fraction per timestep ────────────────────────
    ax_rt = fig.add_subplot(gs[1])

    ax_rt.axhline(0, color=POE2_COLOR, linewidth=2.0, linestyle="--",
                  zorder=5, label="PoE-2 baseline  (R_t = 0, no recovery)")
    ax_rt.axhline(1, color=MONO_COLOR, linewidth=1.4, linestyle=":",
                  alpha=0.5, zorder=4, label="Perfect recovery  (R_t = 1, PoE-3 = Mono)")

    for rec in records:
        c = C_COLORS[rec["prompt"]]
        R = rec["R_t"]
        # SEM of R_t via first-order propagation
        g2 = rec["g2_mean_t"]
        g3_sem = rec["g3_sem_t"]
        R_sem = g3_sem / (g2 + 1e-9)

        ax_rt.plot(steps, R, color=c, linewidth=2.2, linestyle="-",
                   label=f'"{_short_c(rec["prompt"])}"  (mean R = {R.mean():+.2f})', zorder=3)
        ax_rt.fill_between(steps, R - R_sem, R + R_sem,
                            color=c, alpha=0.13, zorder=2)

    ax_rt.fill_between(steps, 0, 1, alpha=0.04, color="#2ca02c")   # recovery zone
    ax_rt.fill_between(steps, -1, 0, alpha=0.04, color="#d62728")  # worsening zone

    ax_rt.set_ylim(-1.05, 1.15)
    ax_rt.set_xlabel("Denoising step  t  (0 = noise  →  49 = image)", fontsize=9)
    ax_rt.set_ylabel(
        r"Recovery fraction  $R_t = \frac{\Gamma_t^{(2)} - \Gamma_t^{(3)}}{\Gamma_t^{(2)}}$",
        fontsize=9,
    )
    ax_rt.set_title(
        "Timestep-resolved interaction recovery  R_t per correction prompt\n"
        "R_t > 0: c* reduces gap (partial interaction recovery)   "
        "R_t < 0: c* widens gap",
        fontsize=9.5, fontweight="bold",
    )
    ax_rt.legend(fontsize=8, loc="upper right", framealpha=0.88)

    # Caption box with scientific validity note
    caption = (
        "Scientific note: All three gaps (Mono→PoE-2, Mono→PoE-3, PoE-2→PoE-3) are computed on the same "
        "reference trajectory $x_t^{mono}$ with the same monolithic score as reference, so comparisons "
        "are internally consistent.  $R_t$ is a well-defined recovery fraction satisfying $R_t \\in (-\\infty, 1]$ "
        "where $R_t = 1$ means full recovery ($\\varepsilon_{PoE3} = \\varepsilon_{mono}$)."
    )
    fig.text(0.01, 0.01, caption, fontsize=6.5, color="#555",
             wrap=True, va="bottom", style="italic")

    fig.suptitle(
        r"Interaction term recovery: how much of $\Gamma_t^{(2)}$ does $c^*$ absorb?"
        "\n"
        r"$R_t(c^*) = 1 - \Gamma_t^{(3)} / \Gamma_t^{(2)}$     "
        "\"a cat\"  ×  \"a dog\"   (mean ± SEM, n = 5 seeds)",
        fontsize=10, fontweight="bold",
    )
    _save(fig, out_dir, "fig_C_recovery_ranking")


# ══════════════════════════════════════════════════════════════════════════
# Figure D — All 10 Γ_t^(3) overlaid on one axes
# ══════════════════════════════════════════════════════════════════════════

# Tab10 palette for 10 distinct curves
import matplotlib.cm as _cm
_TAB10 = [_cm.tab10(i) for i in range(10)]

# Highlight the two relational prompts that hypothesis predicts will win
RELATIONAL_PROMPTS = {
    "together",
    "sitting together",
}

def fig_D_all_curves_overlay(all_curves: dict[str, dict], out_dir: Path) -> None:
    """
    Single axes.  Plots:
      - Mono reference line at Γ = 0  (blue dotted, thick)
      - PoE-2 baseline Γ_t^(2)        (magenta dashed, thick)
      - All 10 PoE-3 Γ_t^(3) curves  (one colour per c*, mean across seeds)
        · Relational prompts (the two hypothesised winners) drawn thicker
          with ± SEM band.
        · Other 8 prompts drawn thin, no band.

    The hypothesis being tested visually:
      The two relational prompts ("together", "sitting together") should sit
      lowest — closest to the Mono reference — because their joint token
      embedding best approximates the interaction term Δ_t.
    """
    steps = np.arange(50)

    fig, ax = plt.subplots(figsize=(11, 5.5))

    # ── Mono reference ──
    ax.axhline(0, color=MONO_COLOR, linewidth=2.5, linestyle=":",
               zorder=10, label="Mono  (Γ = 0,  reference)")

    # ── PoE-2 baseline ──
    # All prompts share the same gap2 curve; use any one
    any_d = next(iter(all_curves.values()))
    g2_arr  = np.sqrt(np.maximum(any_d["gap2"], 0))
    g2_mean = g2_arr.mean(0)
    g2_sem  = g2_arr.std(0) / np.sqrt(len(g2_arr))
    ax.plot(steps, g2_mean, color=POE2_COLOR, linewidth=2.5, linestyle="--",
            zorder=9, label=r"PoE-2  $\Gamma_t^{(2)}$  (no correction)")
    ax.fill_between(steps, g2_mean - g2_sem, g2_mean + g2_sem,
                     color=POE2_COLOR, alpha=0.12, zorder=8)

    # ── All 10 PoE-3 curves ──
    # Sort by mean Γ^(3) so legend reads best → worst
    prompt_order = sorted(
        all_curves.keys(),
        key=lambda p: all_curves[p]["gap3"].mean()
    )

    for i, c_prompt in enumerate(prompt_order):
        d   = all_curves[c_prompt]
        g3  = np.sqrt(np.maximum(d["gap3"], 0))
        n   = len(g3)
        g3_mean = g3.mean(0)
        g3_sem  = g3.std(0) / np.sqrt(n)

        is_relational = c_prompt in RELATIONAL_PROMPTS
        col = _TAB10[i]
        lw  = 2.4 if is_relational else 1.2
        zo  = 7  if is_relational else 5
        alpha_band = 0.18 if is_relational else 0.0

        mean_red = 100 * (any_d["gap2"].mean() - d["gap3"].mean()) / (any_d["gap2"].mean() + 1e-9)
        marker = "★ " if is_relational else ""
        label  = f'{marker}"{c_prompt}"  ({mean_red:+.1f}%)'

        ax.plot(steps, g3_mean, color=col, linewidth=lw, linestyle="-",
                zorder=zo, label=label)
        if is_relational:
            ax.fill_between(steps, g3_mean - g3_sem, g3_mean + g3_sem,
                             color=col, alpha=alpha_band, zorder=zo - 1)

    # ── Annotate the gap between PoE-2 and best PoE-3 at peak ──
    best_prompt = prompt_order[0]
    best_mean   = np.sqrt(np.maximum(all_curves[best_prompt]["gap3"], 0)).mean(0)
    peak_t      = int(g2_mean.argmax())
    ax.annotate(
        "",
        xy=(peak_t, best_mean[peak_t]),
        xytext=(peak_t, g2_mean[peak_t]),
        arrowprops=dict(arrowstyle="<->", color="#333", lw=1.4),
    )
    ax.text(peak_t + 1, (best_mean[peak_t] + g2_mean[peak_t]) / 2,
            "max\nrecovery", fontsize=7.5, color="#333", va="center")

    ax.set_xlabel("Denoising step  t  (0 = pure noise  →  49 = clean image)", fontsize=10)
    ax.set_ylabel(r"$\sqrt{\Gamma_t}$  (score gap from Mono,  lower = closer to reference)",
                  fontsize=9)
    ax.set_title(
        "Interaction burden: all 10 correction prompts superimposed\n"
        r"$\Gamma_t^{(3)}(c^*) = \|\varepsilon^{mono}(x_t^{mono}) - \varepsilon^{PoE3}_{c^*}(x_t^{mono})\|$"
        "     ★ = relational prompts (hypothesis: lowest burden)",
        fontsize=10, fontweight="bold",
    )

    # Legend — two columns, put relational prompts first
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=7.5, ncol=2,
               loc="upper right", framealpha=0.9,
               title="c* (sorted best → worst recovery)", title_fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "fig_D_all_overlay")


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True,
                   help="Root output dir of poe3_correction_probe.py")
    p.add_argument("--out-dir", default=None,
                   help="Where to write figures. Default: <results-dir>/paper_figures")
    p.add_argument("--rep-seed", default="42",
                   help="Seed to use for representative images in fig A (default: 42)")
    p.add_argument("--figures", nargs="*", default=["A", "B", "C", "D"],
                   choices=["A", "B", "C", "D"])
    args = p.parse_args()

    res_dir = Path(args.results_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir \
              else res_dir / "paper_figures"
    # Single-seed mode: results_dir IS the seed dir (has results.json directly)
    if (res_dir / "results.json").exists():
        rep_seed_dir = res_dir
    else:
        rep_seed_dir = res_dir / f"seed_{args.rep_seed}"

    print(f"[poe3_paper] results dir  : {res_dir}")
    print(f"[poe3_paper] output dir   : {out_dir}")
    print(f"[poe3_paper] rep seed     : {rep_seed_dir.name}")

    figs = set(args.figures)

    if "A" in figs:
        print("\n[poe3_paper] fig A — image grid ...")
        fig_A_image_grid(res_dir, rep_seed_dir, out_dir)

    if "B" in figs or "C" in figs:
        print("[poe3_paper] loading gap curves (4 chosen prompts) ...")
        curves = _load_curves(res_dir, CHOSEN)

    if "B" in figs:
        print("\n[poe3_paper] fig B — gap curves (Mono vs PoE-2 vs PoE-3) ...")
        fig_B_gap_curves(curves, out_dir)

    if "C" in figs:
        print("\n[poe3_paper] fig C — recovery ranking + R_t profile ...")
        fig_C_recovery_ranking(curves, out_dir)

    if "D" in figs:
        print("[poe3_paper] loading gap curves (all 10 prompts) ...")
        all_curves = _load_curves(res_dir, ALL_PROMPTS_RANKED)
        print("\n[poe3_paper] fig D — all 10 Γ_t^(3) overlaid ...")
        fig_D_all_curves_overlay(all_curves, out_dir)

    print(f"\n[poe3_paper] done.  All figures in {out_dir}")


if __name__ == "__main__":
    main()
