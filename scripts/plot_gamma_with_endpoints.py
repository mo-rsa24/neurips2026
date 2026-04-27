#!/usr/bin/env python3
"""
Figure: Γ_t^ref interaction-burden curves + qualitative endpoint evidence.

Layout
------
Row 1 (tall): Γ_t^ref mean ± SEM over denoising step t, all 6 groups.
              Vertical dashed lines = peak step per group (not onset — peak is
              the more meaningful discriminator between G4/G5 failure mechanisms).
              y-axis uses a sqrt scale so G1/G2 are readable alongside G4/G6.

Row 2 (images, 6 columns): representative pair endpoint images for seed 42.
  Sub-row A: monolithic (joint) — labelled "Joint"
  Sub-row B: PoE             — labelled "PoE"
  Below each column: group short label + Γ^ref mean + failure mode tag

The figure answers in one glance:
  "Does high Γ_t^ref predict visible PoE composition failure?"
  → G1/G2/G3 have low curves AND visually correct PoE outputs.
  → G4/G5/G6 have high curves AND visually degraded PoE outputs.

No regression, no latent distances — just the theoretical proxy + decoded images.

Usage
-----
python scripts/plot_gamma_with_endpoints.py \\
    --group-summary  results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json \\
    --bridge-json    results/sdxl_interaction_gap_bundle/metrics/reference_gap_semantic_bridge.json \\
    --pilot-dir      /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output-dir     paper/figures \\
    --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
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
)

# ── per-group metadata ─────────────────────────────────────────────────────
_REP_PAIR  = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}
_LABEL     = {s["key"]: s["label"]               for s in GROUP_SPECS}

# Short human-readable failure mode tag shown under each image column
_FAILURE_TAG = {
    "group1_cooccurrence":                "Co-occurrence\n(PoE ≈ joint ✓)",
    "group2_factorization":               "Factorization\n(style transfer ✓)",
    "group3_role_separable_object_scene": "Object-Scene\n(role split ✓/~)",
    "group4_dual_object_composition":     "Dual-Object\n(concept drop ✗)",
    "group5_concept_prior_entanglement":  "Prior Entanglement\n(prior dominance ✗)",
    "group6_coherent_collision":          "Coherent Collision\n(hybrid blend ✗)",
}


# ── data helpers ───────────────────────────────────────────────────────────

def load_group_summary(path: Path) -> dict:
    records = json.loads(path.read_text())
    return {r["taxonomy_group_key"]: r for r in records}


def load_gamma_ref_mean(group_summary: dict) -> dict[str, float]:
    """Returns per-group mean gamma_ref_uniform from the group_summary dict."""
    out = {}
    for gk, gsumm in group_summary.items():
        v = gsumm.get("gamma_ref_uniform_mean")
        if v is not None:
            out[gk] = float(v)
    return out


def find_endpoint(pilot_dir: Path, group_key: str, seed: int, condition: str) -> Path | None:
    c1, c2 = _REP_PAIR[group_key]
    slug = qualitative_pair_slug(c1, c2)
    fname = "monolithic.png" if condition == "mono" else "poe.png"
    p = pilot_dir / f"seed_{seed}" / group_key / slug / fname
    return p if p.exists() else None


# ── image helper ───────────────────────────────────────────────────────────

def _imshow_bordered(ax, img_path, color, lw=4.5):
    if img_path is not None and Path(img_path).exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#dddddd")
        ax.text(0.5, 0.5, "?", ha="center", va="center",
                fontsize=8, color="#888", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(lw); sp.set_visible(True)


# ── main render ────────────────────────────────────────────────────────────

def render(
    group_summary: dict,
    pilot_dir: Path,
    out_path: Path,
    seed: int = 42,
) -> None:
    gamma_ref_mean = load_gamma_ref_mean(group_summary)

    n_groups = len(GROUP_ORDER)

    # ── figure skeleton ───────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("white")

    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[3.8, 2.4],
        hspace=0.38,
    )

    # ── Row 1: Γ_t^ref curves ─────────────────────────────────────────────
    ax_curve = fig.add_subplot(gs_outer[0])

    for gk in GROUP_ORDER:
        gsumm = group_summary.get(gk)
        if gsumm is None:
            continue
        curve = sorted(gsumm["gamma_t_ref_curve"], key=lambda x: x["step"])
        steps = np.array([c["step"]             for c in curve], dtype=float)
        mean  = np.array([c["gamma_t_ref_mean"] for c in curve], dtype=float)
        sem   = np.array([c["gamma_t_ref_sem"]  for c in curve], dtype=float)
        c     = GROUP_COLOR_BY_KEY[gk]
        lbl   = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")

            ax_curve.plot(steps, mean, color=c, lw=2.2, label=lbl, zorder=3)
        ax_curve.fill_between(steps, mean - sem, mean + sem,
                              color=c, alpha=0.18, zorder=2)

        # Peak-step triangle marker on the curve itself (no vertical line clutter)
        pk_step = gsumm.get("peak_step_ref_mean")
        if pk_step is not None:
            pk_step_f = float(pk_step)
            # interpolate mean at peak step
            steps_arr = np.array([pt["step"] for pt in gsumm["gamma_t_ref_curve"]], dtype=float)
            mean_arr  = np.array([pt["gamma_t_ref_mean"] for pt in gsumm["gamma_t_ref_curve"]], dtype=float)
            idx = int(np.argmin(np.abs(steps_arr - pk_step_f)))
            pk_y = float(mean_arr[idx])
            ax_curve.plot(pk_step_f, pk_y, marker="v", ms=6, color=c, zorder=5, clip_on=False)

    ax_curve.set_xlabel(
        r"Denoising step $t$   (0 = pure noise $\rightarrow$ 49 = clean image)",
        fontsize=9,
    )
    ax_curve.set_ylabel(
        r"$\Gamma_t^{\mathrm{ref}} = \mathbb{E}\|\epsilon^{\mathrm{mono}}(x_t^{\mathrm{mono}}) - \epsilon^{\mathrm{PoE}}(x_t^{\mathrm{mono}})\|^2$",
        fontsize=9,
    )
    ax_curve.set_title(
        r"Interaction-field proxy $\Gamma_t^{\mathrm{ref}}$ per group"
        r"  (mean $\pm$ SEM;  $\mathbf{\triangledown}$ = peak step)",
        fontsize=10, fontweight="bold", pad=6,
    )
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.tick_params(labelsize=8)
    ax_curve.set_xlim(0, 49)
    ax_curve.set_ylim(bottom=0)

    # Annotate with actual group spread derived from data
    g1_peak = group_summary.get("group1_cooccurrence", {}).get("peak_ref_mean", None)
    g6_peak = group_summary.get("group6_coherent_collision", {}).get("peak_ref_mean", None)
    if g1_peak is not None and g6_peak is not None:
        note = (
            f"G6 peak $\\Gamma^{{\\mathrm{{ref}}}}$ = {g6_peak:.0f}  vs  "
            f"G1 = {g1_peak:.0f}  ({g6_peak/g1_peak:.1f}$\\times$)"
        )
    else:
        note = r"Higher $\Gamma_t^{\mathrm{ref}}$ $\Rightarrow$ larger omitted interaction burden"
    ax_curve.text(
        0.99, 0.97, note,
        transform=ax_curve.transAxes, fontsize=8, va="top", ha="right",
        color="#333", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.85),
    )

    # Legend bottom-right, away from the rising curves
    ax_curve.legend(fontsize=8, loc="lower right", framealpha=0.88,
                    ncol=2, columnspacing=0.8)

    # ── Row 2: endpoint images ─────────────────────────────────────────────
    gs_img = gridspec.GridSpecFromSubplotSpec(
        2, n_groups, subplot_spec=gs_outer[1],
        hspace=0.06, wspace=0.06,
    )

    for col, gk in enumerate(GROUP_ORDER):
        color = GROUP_COLOR_BY_KEY[gk]

        # Sub-row 0: monolithic (joint)
        ax_m = fig.add_subplot(gs_img[0, col])
        _imshow_bordered(ax_m, find_endpoint(pilot_dir, gk, seed, "mono"), color)
        if col == 0:
            ax_m.set_ylabel("Joint\n(mono)", fontsize=8, labelpad=4, color="#333")

        # Sub-row 1: PoE
        ax_p = fig.add_subplot(gs_img[1, col])
        _imshow_bordered(ax_p, find_endpoint(pilot_dir, gk, seed, "poe"), color)
        if col == 0:
            ax_p.set_ylabel("PoE", fontsize=8, labelpad=4, color="#333")

        # Column header: group name + Γ mean
        gamma_mean = gamma_ref_mean.get(gk, float("nan"))
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")
        ax_m.set_title(
            f"{short}\n$\\bar{{\\Gamma}}^{{\\mathrm{{ref}}}}={gamma_mean:.0f}$",
            fontsize=7.5, color=color, pad=3, fontweight="bold",
        )

        # Failure tag below PoE image
        tag = _FAILURE_TAG.get(gk, "")
        ax_p.set_xlabel(tag, fontsize=6.5, color=color, labelpad=4)

    # ── global title & caption ─────────────────────────────────────────────
    fig.suptitle(
        "Interaction-field burden  $\\Gamma_t^{\\mathrm{ref}}$  predicts PoE composition failure\n"
        "Top: temporal proxy curves   ·   Bottom: decoded endpoints for representative pair, seed 42",
        fontsize=11, fontweight="bold", y=1.01,
    )

    # Methodology note
    fig.text(
        0.5, -0.02,
        r"$\Gamma_t^{\mathrm{ref}}$ is computed from saved monolithic-trajectory states — "
        "no special training or joint model evaluation at test time.  "
        r"Theory: $s_{12,t} = s_{1,t} + s_{2,t} - s_{0,t} + g_{12,t}$;  "
        r"PoE sets $g_{12,t}=0$.  "
        r"$\Gamma_t^{\mathrm{ref}}$ proxies $\|g_{12,t}\|^2$.",
        ha="center", fontsize=7.5, color="#555", style="italic",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group-summary", required=True,
                    help="reference_gap_group_summary.json")
    ap.add_argument("--pilot-dir",     required=True,
                    help="Root of pilot_5seeds directory")
    ap.add_argument("--output-dir",    required=True)
    ap.add_argument("--seed",          type=int, default=42)
    # kept for backwards-compat; no longer used in rendering
    ap.add_argument("--bridge-json",   default=None)
    args = ap.parse_args()

    group_summary = load_group_summary(Path(args.group_summary))
    pilot_dir     = Path(args.pilot_dir).expanduser().resolve()
    out_dir        = Path(args.output_dir).expanduser().resolve()

    render(
        group_summary = group_summary,
        pilot_dir     = pilot_dir,
        out_path      = out_dir / "plot_gamma_with_endpoints.png",
        seed          = args.seed,
    )


if __name__ == "__main__":
    main()
