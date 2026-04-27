#!/usr/bin/env python3
"""
Co-visualization of PoE vs mono across the six taxonomy groups.

Produces two paper-facing figures:

  plot_poe_vs_mono_trajectory_covis.png
      6 rows (G1–G6), 5 columns per row:
        Col A: mean ± SEM of d_t_mono_to_poe over steps 0–50 (latent path divergence)
        Col B: decoded monolithic endpoint — representative pair, seed --seed
        Col C: decoded PoE endpoint — same pair, same seed
        Col D: CLIP gap (1 − cos(mono, PoE)) — groupwise bar
        Col E: PoE variance ratio — groupwise bar

  plot_poe_vs_mono_scalar_summary.png
      Two grouped bar panels:
        Left:  CLIP joint coverage for mono vs PoE side-by-side per group
        Right: CLIP semantic gap between methods per group
      Both panels have inset thumbnail pairs (mono | PoE) above each group cluster.

Usage
-----
python scripts/plot_poe_vs_mono_covis.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --bundle-dir results/sdxl_pilot_bundle \\
    --output-dir paper/figures \\
    [--seed 42]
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

# ---------------------------------------------------------------------------
# Taxonomy constants (inline to avoid circular imports)
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))

from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
)

# Map group_key → (rep_c1, rep_c2) and rep qualitative slug
_REP_SLUG: dict[str, str] = {}
_REP_LABEL: dict[str, str] = {}
for _spec in GROUP_SPECS:
    _key = _spec["key"]
    _c1, _c2 = _spec["representative_pair"]
    _REP_SLUG[_key] = qualitative_pair_slug(_c1, _c2)
    _REP_LABEL[_key] = f"{_c1} × {_c2}"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> list | dict:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text())


def load_trajectory_data(bundle_dir: Path) -> dict[str, dict]:
    """Return {group_key: {"steps": [...], "mean": [...], "sem": [...]}}."""
    records = _load_json(bundle_dir / "metrics" / "trajectory_distances.json")
    # Collect d_t_mono_to_poe per (group_key, step) across all pair×seed
    from collections import defaultdict
    by_group_step: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        gk = r.get("taxonomy_group_key") or r.get("pair_group")
        if not gk:
            continue
        v = r.get("d_t_mono_to_poe")
        if v is None:
            continue
        by_group_step[gk][int(r["step"])].append(float(v))

    result: dict[str, dict] = {}
    for gk in GROUP_ORDER:
        if gk not in by_group_step:
            continue
        step_data = by_group_step[gk]
        steps = sorted(step_data.keys())
        means, sems = [], []
        for s in steps:
            vals = np.array(step_data[s], dtype=np.float64)
            means.append(float(vals.mean()))
            sems.append(float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        result[gk] = {"steps": steps, "mean": means, "sem": sems}
    return result


def load_noise_floor(bundle_dir: Path) -> dict[str, float]:
    """Return mean d_within_poe per group (used as noise floor reference)."""
    records = _load_json(bundle_dir / "metrics" / "within_and_distances.json")
    from collections import defaultdict
    by_group: dict[str, list[float]] = defaultdict(list)
    for r in records:
        gk = r.get("taxonomy_group_key")
        v = r.get("d_within_poe")
        if gk and v is not None:
            by_group[gk].append(float(v))
    return {gk: float(np.mean(vals)) for gk, vals in by_group.items()}


def load_clip_gap(bundle_dir: Path) -> dict:
    """
    Returns dict with two sub-dicts:
      "gap"      : {group_key: {"mean": float, "sd": float}}
                   — CLIP gap 1-cos(mono, PoE) per group
      "coverage" : {group_key: {"mono": (mean, sem), "poe": (mean, sem)}}
                   — CLIP joint_coverage per method per group
    """
    records = _load_json(bundle_dir / "metrics" / "clip_semantic_gap.json")
    from collections import defaultdict

    gap_vals: dict[str, list[float]] = defaultdict(list)
    cov_vals: dict[tuple[str, str], list[float]] = defaultdict(list)

    for r in records:
        gk = r.get("taxonomy_group_key")
        if not gk:
            continue
        cond = r.get("condition", "")
        if cond == "_mono_poe_gap":
            v = r.get("clip_mono_poe_gap")
            if v is not None:
                gap_vals[gk].append(float(v))
        elif cond in ("mono", "poe"):
            v = r.get("joint_coverage")
            if v is not None:
                cov_vals[(gk, cond)].append(float(v))

    gap_out: dict[str, dict] = {}
    for gk, vals in gap_vals.items():
        arr = np.array(vals, dtype=np.float64)
        gap_out[gk] = {
            "mean": float(arr.mean()),
            "sd":   float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "sem":  float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        }

    # Also collect balance = 1 - |sim_c1 - sim_c2| per condition per group
    bal_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        gk = r.get("taxonomy_group_key")
        if not gk:
            continue
        cond = r.get("condition", "")
        if cond in ("mono", "poe"):
            b = r.get("balance")
            if b is not None:
                bal_vals[(gk, cond)].append(float(b))

    cov_out: dict[str, dict] = {}
    for gk in GROUP_ORDER:
        entry: dict[str, tuple] = {}
        for cond in ("mono", "poe"):
            vals = cov_vals.get((gk, cond), [])
            if vals:
                arr = np.array(vals, dtype=np.float64)
                n = len(arr)
                entry[cond] = (
                    float(arr.mean()),
                    float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                )
            else:
                entry[cond] = (0.0, 0.0)
        cov_out[gk] = entry

    bal_out: dict[str, dict] = {}
    for gk in GROUP_ORDER:
        entry2: dict[str, tuple] = {}
        for cond in ("mono", "poe"):
            vals = bal_vals.get((gk, cond), [])
            if vals:
                arr = np.array(vals, dtype=np.float64)
                n = len(arr)
                entry2[cond] = (
                    float(arr.mean()),
                    float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                )
            else:
                entry2[cond] = (0.0, 0.0)
        bal_out[gk] = entry2

    return {"gap": gap_out, "coverage": cov_out, "balance": bal_out}


def load_variance(bundle_dir: Path) -> dict[str, dict]:
    """Return {group_key: {"mean": float, "sd": float}} for variance_ratio."""
    records = _load_json(bundle_dir / "metrics" / "semantic_variance.json")
    from collections import defaultdict
    by_group: dict[str, list[float]] = defaultdict(list)
    for r in records:
        gk = r.get("taxonomy_group_key")
        v = r.get("variance_ratio")
        if gk and v is not None:
            by_group[gk].append(float(v))
    out: dict[str, dict] = {}
    for gk, vals in by_group.items():
        arr = np.array(vals, dtype=np.float64)
        out[gk] = {
            "mean": float(arr.mean()),
            "sd":   float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        }
    return out


def find_endpoint_image(
    pilot_dir: Path,
    group_key: str,
    rep_slug: str,
    seed: int,
    condition: str,   # "mono" or "poe"
) -> Path | None:
    """
    Locate decoded endpoint PNG in the pilot tree.

    Tries:
      $pilot_dir/seed_{seed}/{group_key}/{rep_slug}/monolithic.png  (condition='mono')
      $pilot_dir/seed_{seed}/{group_key}/{rep_slug}/poe.png         (condition='poe')
    """
    fname = "monolithic.png" if condition == "mono" else "poe.png"
    candidate = pilot_dir / f"seed_{seed}" / group_key / rep_slug / fname
    if candidate.exists():
        return candidate
    # Try without seed prefix (flat layout)
    candidate2 = pilot_dir / group_key / rep_slug / fname
    if candidate2.exists():
        return candidate2
    return None


# ---------------------------------------------------------------------------
# Helpers for bordered image axes
# ---------------------------------------------------------------------------

def _imshow_bordered(ax: plt.Axes, img_path: Path | None, border_color: str,
                     border_lw: float = 4.0, label: str = "") -> None:
    """Show image in ax with a colored border. label drawn below if provided."""
    if img_path is not None and img_path.exists():
        img = plt.imread(str(img_path))
        ax.imshow(img)
    else:
        ax.set_facecolor("#eeeeee")
        ax.text(0.5, 0.5, "missing", ha="center", va="center",
                fontsize=7, transform=ax.transAxes, color="#aaaaaa")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(border_lw)
        spine.set_visible(True)
    if label:
        ax.set_xlabel(label, fontsize=6, labelpad=3, color="#333333")


# ---------------------------------------------------------------------------
# Figure 1: 3-row co-visualization
# ---------------------------------------------------------------------------

def render_covis_figure(
    traj_data: dict,
    noise_floor: dict,
    clip_data: dict,
    var_data: dict,
    pilot_dir: Path,
    seed: int,
    out_path: Path,
) -> None:
    """
    3-row layout:
      Row 1 (tall):  All 6 groups' d_t_mono_to_poe curves on one axes, colour-coded.
      Row 2 (medium): Two subplots — CLIP gap (left) and CLIP balance (right), all groups.
      Row 3 (tall):  2 sub-rows of images:
                       top sub-row = Mono endpoints, 6 columns (G1–G6)
                       bottom sub-row = PoE endpoints, 6 columns (G1–G6)
                     Each image has a coloured border matching its group.
    """
    groups = GROUP_ORDER
    n_g = len(groups)
    colors = [GROUP_COLOR_BY_KEY.get(gk, "#555555") for gk in groups]
    short_labels = [GROUP_SHORT_LABEL_BY_KEY.get(gk, gk).replace("\n", " ") for gk in groups]

    fig = plt.figure(figsize=(14, 14))
    outer_gs = gridspec.GridSpec(
        3, 1,
        figure=fig,
        height_ratios=[3.5, 2.5, 3.5],
        hspace=0.32,
        left=0.07, right=0.97, top=0.97, bottom=0.03,
    )

    # ------------------------------------------------------------------ Row 1
    ax_traj = fig.add_subplot(outer_gs[0])

    # Shared y-axis limits: use the max across all groups
    all_means_sems = []
    for gk in groups:
        td = traj_data.get(gk)
        if td:
            m = np.array(td["mean"])
            s = np.array(td["sem"])
            all_means_sems.append(float(np.max(m + s)))
    global_ymax = max(all_means_sems) * 1.25 if all_means_sems else 1.0

    # Noise floor band: shade the region below the lowest group noise floor
    # (marks the sub-noise-floor zone for all groups)
    nf_values = [v for v in noise_floor.values() if v is not None]
    if nf_values:
        nf_min = min(nf_values)
        ax_traj.axhspan(0, nf_min, color="lightgray", alpha=0.35, zorder=0,
                        label="within-PoE noise floor (min)")

    legend_handles = []
    for gk, color, slabel in zip(groups, colors, short_labels):
        td = traj_data.get(gk)
        if not td:
            continue
        steps = np.array(td["steps"])
        mean_v = np.array(td["mean"])
        sem_v = np.array(td["sem"])
        line, = ax_traj.plot(steps, mean_v, color=color, linewidth=2.0,
                             zorder=3, label=slabel)
        ax_traj.fill_between(steps, mean_v - sem_v, mean_v + sem_v,
                             color=color, alpha=0.15, zorder=2)
        legend_handles.append(line)

    ax_traj.set_xlim(0, 50)
    ax_traj.set_ylim(0, global_ymax)
    ax_traj.set_xlabel("Diffusion step $t$", fontsize=10)
    ax_traj.set_ylabel(r"$d_t^{\mathrm{mono}\leftrightarrow\mathrm{PoE}}$", fontsize=10)
    ax_traj.set_title(
        "Latent path divergence: PoE vs Mono (shared noise, all groups)",
        fontsize=11, fontweight="bold", pad=6,
    )
    ax_traj.legend(handles=legend_handles, fontsize=8.5, loc="upper left",
                   framealpha=0.85, ncol=2)
    ax_traj.spines["top"].set_visible(False)
    ax_traj.spines["right"].set_visible(False)
    ax_traj.tick_params(labelsize=9)
    # Caption note as small text
    ax_traj.text(
        0.99, 0.02,
        "Gray band = within-PoE noise floor (min across groups).\n"
        "All groups fall within or near this band (SNR < 1).\n"
        "This panel shows path geometry, not semantic ordering.",
        transform=ax_traj.transAxes, fontsize=6.5, va="bottom", ha="right",
        color="#666666", style="italic",
    )

    # ------------------------------------------------------------------ Row 2
    row2_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer_gs[1], wspace=0.35,
    )
    ax_gap  = fig.add_subplot(row2_gs[0])
    ax_bal  = fig.add_subplot(row2_gs[1])

    x = np.arange(n_g)
    bar_w = 0.55

    # Left: CLIP semantic gap between methods
    clip_gap_data = clip_data["gap"]
    gap_means = np.array([clip_gap_data.get(gk, {}).get("mean", 0.0) for gk in groups])
    gap_sems  = np.array([clip_gap_data.get(gk, {}).get("sem",  0.0) for gk in groups])
    ax_gap.bar(x, gap_means, bar_w, yerr=gap_sems,
               color=colors, alpha=0.85, capsize=4,
               error_kw={"linewidth": 1.2, "ecolor": "#333333"})
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=8.5)
    ax_gap.set_ylabel("CLIP gap  $1 - \\cos(\\phi_\\mathrm{mono},\\,\\phi_\\mathrm{PoE})$",
                      fontsize=9)
    ax_gap.set_ylim(0, float(np.nanmax(gap_means + gap_sems)) * 1.5)
    ax_gap.set_title("Semantic gap: how different are the outputs?",
                     fontsize=10, fontweight="bold")
    ax_gap.spines["top"].set_visible(False)
    ax_gap.spines["right"].set_visible(False)
    ax_gap.tick_params(labelsize=8.5)

    # Right: CLIP balance (mono vs PoE), paired bars
    bal_data = clip_data["balance"]
    mono_bal = np.array([bal_data.get(gk, {}).get("mono", (0.0, 0.0))[0] for gk in groups])
    mono_bal_sem = np.array([bal_data.get(gk, {}).get("mono", (0.0, 0.0))[1] for gk in groups])
    poe_bal  = np.array([bal_data.get(gk, {}).get("poe",  (0.0, 0.0))[0] for gk in groups])
    poe_bal_sem = np.array([bal_data.get(gk, {}).get("poe",  (0.0, 0.0))[1] for gk in groups])
    half_w = bar_w / 2
    ax_bal.bar(x - half_w / 2, mono_bal, half_w * 0.9, yerr=mono_bal_sem,
               color=colors, alpha=0.85, label="Mono",
               capsize=4, error_kw={"linewidth": 1.2, "ecolor": "#333333"})
    ax_bal.bar(x + half_w / 2, poe_bal, half_w * 0.9, yerr=poe_bal_sem,
               color=colors, alpha=0.40, label="PoE", hatch="///",
               capsize=4, error_kw={"linewidth": 1.2, "ecolor": "#333333"})
    ax_bal.set_xticks(x)
    ax_bal.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=8.5)
    ax_bal.set_ylabel("CLIP balance  $1 - |\\mathrm{sim}_{c_1} - \\mathrm{sim}_{c_2}|$",
                      fontsize=9)
    ymax_bal = float(np.nanmax(np.concatenate([mono_bal + mono_bal_sem,
                                                poe_bal + poe_bal_sem]))) * 1.25
    ax_bal.set_ylim(0, min(1.05, ymax_bal))
    ax_bal.set_title("Concept balance: are both concepts equally present?",
                     fontsize=10, fontweight="bold")
    ax_bal.legend(fontsize=8.5, loc="lower left", framealpha=0.85)
    ax_bal.spines["top"].set_visible(False)
    ax_bal.spines["right"].set_visible(False)
    ax_bal.tick_params(labelsize=8.5)

    # ------------------------------------------------------------------ Row 3
    # 2 sub-rows × 6 image columns, with a small label row between them
    row3_gs = gridspec.GridSpecFromSubplotSpec(
        2, n_g, subplot_spec=outer_gs[2],
        hspace=0.06, wspace=0.04,
    )

    for col_idx, (gk, color, slabel) in enumerate(zip(groups, colors, short_labels)):
        rep_slug = _REP_SLUG.get(gk, "")
        mono_path = find_endpoint_image(pilot_dir, gk, rep_slug, seed, "mono")
        poe_path  = find_endpoint_image(pilot_dir, gk, rep_slug, seed, "poe")

        ax_m = fig.add_subplot(row3_gs[0, col_idx])
        ax_p = fig.add_subplot(row3_gs[1, col_idx])

        rep_label = _REP_LABEL.get(gk, "")
        # Show pair label only below PoE (bottom row), abbreviated
        pair_short = rep_label.split(" × ")
        pair_label = "\n×\n".join(pair_short) if len(pair_short) == 2 else rep_label

        _imshow_bordered(ax_m, mono_path, border_color=color, border_lw=3.5)
        _imshow_bordered(ax_p, poe_path,  border_color=color, border_lw=3.5,
                         label=pair_label)

        if col_idx == 0:
            ax_m.set_ylabel("Mono", fontsize=9, labelpad=4)
            ax_p.set_ylabel("PoE",  fontsize=9, labelpad=4)
        if col_idx == 0 or True:  # title on all columns
            ax_m.set_title(slabel, fontsize=8, color=color, fontweight="bold", pad=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[covis] wrote {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: scalar summary with PoE vs mono coverage + gap, thumbnail insets
# ---------------------------------------------------------------------------

def _add_thumbnail_inset(
    fig: plt.Figure,
    ax: plt.Axes,
    x_center: float,
    bar_top: float,
    ax_y_max: float,
    mono_path: Path | None,
    poe_path: Path | None,
    thumb_frac: float = 0.12,
) -> None:
    """Place small mono and PoE thumbnails above a bar cluster using inset_axes."""
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # type: ignore

    # Convert data coords to axes fraction
    x_lim = ax.get_xlim()
    y_lim = ax.get_ylim()
    x_frac = (x_center - x_lim[0]) / (x_lim[1] - x_lim[0])
    y_frac_top = (bar_top - y_lim[0]) / (y_lim[1] - y_lim[0])

    for i, (img_path, label) in enumerate([(mono_path, "M"), (poe_path, "P")]):
        offset_x = x_frac + (i - 0.5) * thumb_frac * 0.9
        offset_y = y_frac_top + 0.03
        if img_path is not None and img_path.exists():
            try:
                inax = ax.inset_axes(
                    [offset_x - thumb_frac / 2, offset_y, thumb_frac, thumb_frac],
                    transform=ax.transAxes,
                )
                img = plt.imread(str(img_path))
                inax.imshow(img)
                inax.axis("off")
                inax.set_title(label, fontsize=5, pad=1)
            except Exception:
                pass


def render_scalar_summary_figure(
    clip_data: dict,
    var_data: dict,
    pilot_dir: Path,
    seed: int,
    out_path: Path,
) -> None:
    """
    Single-panel figure: CLIP semantic gap between methods per group,
    with paired mono/PoE thumbnails above each bar.
    (Replaces the previous two-panel version; coverage panel dropped as misleading.)
    """
    groups = [gk for gk in GROUP_ORDER if gk in clip_data["gap"]]
    n = len(groups)
    x = np.arange(n)
    bar_w = 0.55
    short_labels = [GROUP_SHORT_LABEL_BY_KEY.get(gk, gk).replace("\n", " ") for gk in groups]
    colors = [GROUP_COLOR_BY_KEY.get(gk, "#555555") for gk in groups]

    gap = clip_data["gap"]
    gap_means = np.array([gap.get(gk, {}).get("mean", 0.0) for gk in groups])
    gap_sems  = np.array([gap.get(gk, {}).get("sem",  0.0) for gk in groups])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(bottom=0.18, top=0.70)

    ax.bar(x, gap_means, bar_w, yerr=gap_sems,
           color=colors, alpha=0.87,
           capsize=5, error_kw={"linewidth": 1.4, "ecolor": "#222222"})

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(
        "$1 - \\cos(\\phi_{\\mathrm{mono}},\\,\\phi_{\\mathrm{PoE}})$\n"
        "(↑ = outputs more semantically different)",
        fontsize=10,
    )
    y_top = float(np.nanmax(gap_means + gap_sems)) * 1.5
    ax.set_ylim(0, y_top)
    ax.set_title("CLIP semantic gap: Mono vs PoE across taxonomy groups",
                 fontsize=12, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)

    # Inset paired thumbnails above each bar
    thumb_h = 0.22   # axes-fraction height for each thumbnail
    thumb_w = 0.07   # axes-fraction width for each thumbnail
    y_lim = ax.get_ylim()
    x_lim = ax.get_xlim()

    for i, gk in enumerate(groups):
        rep_slug = _REP_SLUG.get(gk, "")
        mono_p = find_endpoint_image(pilot_dir, gk, rep_slug, seed, "mono")
        poe_p  = find_endpoint_image(pilot_dir, gk, rep_slug, seed, "poe")
        color  = GROUP_COLOR_BY_KEY.get(gk, "#555555")

        # Convert bar top to axes fraction
        bar_top_data = gap_means[i] + gap_sems[i]
        y_frac = (bar_top_data - y_lim[0]) / (y_lim[1] - y_lim[0])
        x_frac = (float(x[i]) - x_lim[0]) / (x_lim[1] - x_lim[0])

        for j, (img_path, label) in enumerate([(mono_p, "M"), (poe_p, "P")]):
            x_off = x_frac + (j - 0.5) * thumb_w * 1.05
            y_off = y_frac + 0.03
            try:
                inax = ax.inset_axes(
                    [x_off - thumb_w / 2, y_off, thumb_w, thumb_h],
                    transform=ax.transAxes,
                )
                if img_path is not None and img_path.exists():
                    inax.imshow(plt.imread(str(img_path)))
                else:
                    inax.set_facecolor("#dddddd")
                inax.set_xticks([])
                inax.set_yticks([])
                inax.set_title(label, fontsize=6, pad=1)
                for spine in inax.spines.values():
                    spine.set_edgecolor(color)
                    spine.set_linewidth(2.0)
            except Exception:
                pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[covis] wrote {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pilot-dir", required=True,
        help="Root of the pilot generation tree ($PILOT_DIR).",
    )
    p.add_argument(
        "--bundle-dir", required=True,
        help="SDXL metrics bundle directory ($SDXL_BUNDLE).",
    )
    p.add_argument(
        "--output-dir", required=True,
        help="Output directory for figures ($FIGURES_DIR).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Seed whose decoded endpoint images are shown (default: 42).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pilot_dir  = Path(args.pilot_dir).expanduser().resolve()
    bundle_dir = Path(args.bundle_dir).expanduser().resolve()
    out_dir    = Path(args.output_dir).expanduser().resolve()
    seed       = args.seed

    print("[covis] loading trajectory data ...")
    traj_data   = load_trajectory_data(bundle_dir)
    noise_floor = load_noise_floor(bundle_dir)

    print("[covis] loading CLIP semantic gap data ...")
    clip_data = load_clip_gap(bundle_dir)

    print("[covis] loading variance data ...")
    var_data = load_variance(bundle_dir)

    print("[covis] rendering Figure 1: trajectory co-visualization ...")
    render_covis_figure(
        traj_data=traj_data,
        noise_floor=noise_floor,
        clip_data=clip_data,
        var_data=var_data,
        pilot_dir=pilot_dir,
        seed=seed,
        out_path=out_dir / "plot_poe_vs_mono_trajectory_covis.png",
    )

    print("[covis] rendering Figure 2: scalar summary ...")
    render_scalar_summary_figure(
        clip_data=clip_data,
        var_data=var_data,
        pilot_dir=pilot_dir,
        seed=seed,
        out_path=out_dir / "plot_poe_vs_mono_scalar_summary.png",
    )

    print("[covis] done.")


if __name__ == "__main__":
    main()
