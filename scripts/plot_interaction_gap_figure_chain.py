#!/usr/bin/env python3
"""Render the four paper-facing interaction-gap figures."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
)


CAPTIONS = {
    "interaction_gap_theory_schematic.png": {
        "caption": "Operational-reference interaction gap. Monolithic prompting is treated as an operational semantic reference rather than literal ground truth. The score-field difference between the reference and PoE defines an omitted interaction residual, whose time-integrated magnitude yields the dynamic burden \\(\\Gamma^{\\mathrm{ref}}\\). If this burden is large enough to move PoE across a semantic basin boundary, the endpoint may exhibit omission, dominance, or hybridization. Bottom rows show representative monolithic and PoE endpoints for the canonical pair of each taxonomy group at shared seed 42.",
        "axes": {},
    },
    "interaction_gap_gamma_t_covis.png": {
        "caption": "Groupwise dynamics of the operational-reference interaction burden. Curves show the mean squared reference residual \\(\\Gamma_t^{\\mathrm{ref}}=\\mathbb{E}\\|\\epsilon^{\\mathrm{mono}}(x_t^{\\mathrm{mono}})-\\epsilon^{\\mathrm{PoE}}(x_t^{\\mathrm{mono}})\\|^2\\) over denoising time, aggregated across pair-seed records within each taxonomy group and plotted on a shared axes for direct comparison. Higher curves indicate a larger omitted interaction burden relative to the operational reference. Representative monolithic and PoE endpoints are shown below for qualitative grounding.",
        "axes": {
            "main_x": "Denoising step t",
            "main_y": "Reference interaction burden Γ_t^ref = E ||ε_mono(x_t^mono) − ε_PoE(x_t^mono)||²",
            "aux_x": "Taxonomy group",
            "aux_y": "Peak step of Γ_t^ref",
        },
    },
    "interaction_gap_burden_distribution_covis.png": {
        "caption": "Integrated interaction burden by taxonomy group. The main panel shows the distribution of the integrated reference burden \\(\\Gamma^{\\mathrm{ref}}\\) across pair-seed records on a shared axes, enabling direct comparison of burden magnitude and variability across groups. Companion summaries report peak magnitude and peak timestep of the same temporal object. Representative monolithic and PoE endpoints are shown below.",
        "axes": {
            "main_x": "Taxonomy group",
            "main_y": "Integrated reference burden Γ^ref",
            "aux_x": "Taxonomy group",
            "aux_y": "Peak summary of Γ_t^ref",
        },
    },
    "interaction_gap_bridge_to_semantics_covis.png": {
        "caption": "Mechanistic burden predicts semantic degradation. Each point is a pair-seed record. The x-axis is the integrated operational-reference burden \\(\\Gamma^{\\mathrm{ref}}\\); the y-axis is the semantic gap between monolithic prompting and PoE measured by the joint probe score. All groups are plotted on a shared scatter for direct comparison. Representative monolithic and PoE endpoints are shown below for qualitative interpretation.",
        "axes": {
            "main_x": "Integrated reference burden Γ^ref",
            "main_y": "Semantic gap (joint score_mono − joint score_PoE)",
            "aux_x": "Taxonomy group",
            "aux_y": "Mean semantic gap vs mono",
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _group_specs():
    return {spec["key"]: spec for spec in GROUP_SPECS}


def _rep_slug(group_key: str) -> str:
    spec = _group_specs()[group_key]
    return qualitative_pair_slug(*spec["representative_pair"])


def _rep_label(group_key: str) -> str:
    c1, c2 = _group_specs()[group_key]["representative_pair"]
    return f"{c1}\n×\n{c2}"


def _find_endpoint(pilot_dir: Path, seed: int, group_key: str, condition: str) -> Path | None:
    fname = "monolithic.png" if condition == "mono" else "poe.png"
    candidate = pilot_dir / f"seed_{seed}" / group_key / _rep_slug(group_key) / fname
    if candidate.exists():
        return candidate
    return None


def _imshow_bordered(ax: plt.Axes, img_path: Path | None, border_color: str, label: str = "") -> None:
    if img_path is not None and img_path.exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#efefef")
        ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes, fontsize=8, color="#999999")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(border_color)
        spine.set_linewidth(3.0)
    if label:
        ax.set_xlabel(label, fontsize=6, labelpad=3)


def _add_endpoint_rows(fig: plt.Figure, outer_spec, pilot_dir: Path, seed: int) -> None:
    img_gs = gridspec.GridSpecFromSubplotSpec(2, len(GROUP_ORDER), subplot_spec=outer_spec, hspace=0.06, wspace=0.04)
    for col, group_key in enumerate(GROUP_ORDER):
        color = GROUP_COLOR_BY_KEY[group_key]
        mono = _find_endpoint(pilot_dir, seed, group_key, "mono")
        poe = _find_endpoint(pilot_dir, seed, group_key, "poe")
        ax_m = fig.add_subplot(img_gs[0, col])
        ax_p = fig.add_subplot(img_gs[1, col])
        _imshow_bordered(ax_m, mono, color)
        _imshow_bordered(ax_p, poe, color, label=_rep_label(group_key))
        ax_m.set_title(GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " "), fontsize=8, color=color, fontweight="bold", pad=3)
        if col == 0:
            ax_m.set_ylabel("Mono", fontsize=9)
            ax_p.set_ylabel("PoE", fontsize=9)


def _load_group_curve_map(bundle_dir: Path) -> dict[str, dict[str, list[float]]]:
    rows = _load_json(bundle_dir / "metrics" / "reference_gap_group_summary.json")
    out: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        curve = row.get("gamma_t_ref_curve", [])
        out[row["taxonomy_group_key"]] = {
            "steps": [int(item["step"]) for item in curve],
            "mean": [float(item["gamma_t_ref_mean"]) for item in curve],
            "sem": [float(item["gamma_t_ref_sem"]) for item in curve],
            "peak_step_mean": float(row.get("peak_step_ref_mean", 0.0)),
        }
    return out


def _load_per_pair_timeseries(bundle_dir: Path) -> dict[str, dict[tuple[str, int], dict[int, float]]]:
    """Load per-(pair_slug, seed) timeseries keyed by group.

    Returns: {group_key: {(pair_slug, seed): {step: delta_ref_eps_l2}}}
    """
    rows = _load_json(bundle_dir / "metrics" / "reference_gap_timeseries.json")
    out: dict[str, dict[tuple[str, int], dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        gk = row["taxonomy_group_key"]
        key = (row["pair_slug"], int(row["seed"]))
        out[gk][key][int(row["step"])] = float(row["delta_ref_eps_l2"])
    return out


def _load_pair_summary(bundle_dir: Path) -> list[dict[str, Any]]:
    return _load_json(bundle_dir / "metrics" / "reference_gap_pair_summary.json")


def _load_bridge_rows(bundle_dir: Path) -> list[dict[str, Any]]:
    return _load_json(bundle_dir / "metrics" / "reference_gap_semantic_bridge.json")


def render_theory_schematic(pilot_dir: Path, seed: int, out_path: Path) -> None:
    fig = plt.figure(figsize=(15, 10))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.8, 1.8], hspace=0.22)
    top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.28)

    texts = [
        (r"$s_t^{\mathrm{mono}}(x)=s_t^{\mathrm{PoE}}(x)+g_t(x)$", "Mono differs from PoE by an omitted interaction field.", 14),
        ("shared noise\n$x_T$\n↙        ↘\nmono      PoE", "Shared initialization produces two denoising paths.", 13),
        ("$\\Gamma_t^{\\mathrm{ref}}=$\n$\\mathbb{E}\\|\\epsilon^{\\mathrm{mono}}(x_t^{\\mathrm{mono}})-\\epsilon^{\\mathrm{PoE}}(x_t^{\\mathrm{mono}})\\|^2$", "Reference residual over time.", 11),
        ("correct\nbasin      omission\ndominance   hybrid", "Large burden can push PoE into failure basins.", 13),
    ]
    for idx, (title, subtitle, fsize) in enumerate(texts):
        ax = fig.add_subplot(top[0, idx])
        ax.axis("off")
        ax.text(0.5, 0.65, title, ha="center", va="center", fontsize=fsize, fontweight="bold" if idx == 0 else None, transform=ax.transAxes)
        ax.text(0.5, 0.25, subtitle, ha="center", va="center", fontsize=10, color="#444444", transform=ax.transAxes)
        rect = plt.Rectangle((0.04, 0.06), 0.92, 0.88, fill=False, linewidth=1.5, edgecolor="#cccccc", transform=ax.transAxes)
        ax.add_patch(rect)

    _add_endpoint_rows(fig, outer[1], pilot_dir, seed)
    fig.suptitle("Operational-Reference Interaction Gap", fontsize=15, fontweight="bold", y=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_gamma_t_figure(pilot_dir: Path, bundle_dir: Path, seed: int, out_path: Path) -> None:
    curves = _load_group_curve_map(bundle_dir)
    per_pair = _load_per_pair_timeseries(bundle_dir)
    fig = plt.figure(figsize=(15, 11))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3.8, 2.8], hspace=0.28)

    ax = fig.add_subplot(outer[0])
    ymax = 0.0

    # --- subsampled per-pair-seed scatter for visual density (6 traces, lower alpha) ---
    rng = np.random.default_rng(0)
    for group_key in GROUP_ORDER:
        color = GROUP_COLOR_BY_KEY[group_key]
        pair_map = per_pair.get(group_key, {})
        pair_seed_keys = list(pair_map.keys())
        chosen = rng.choice(len(pair_seed_keys), size=min(6, len(pair_seed_keys)), replace=False)
        for idx in chosen:
            ps_key = pair_seed_keys[int(idx)]
            step_vals = pair_map[ps_key]
            steps_s = np.asarray(sorted(step_vals.keys()))
            vals_s = np.asarray([step_vals[s] for s in steps_s])
            ax.plot(steps_s, np.sqrt(vals_s), color=color, alpha=0.05, lw=0.6, zorder=1)

    # --- mean ± SEM on sqrt scale (no peak markers: mean-of-argmax != argmax-of-mean) ---
    for group_key in GROUP_ORDER:
        row = curves.get(group_key)
        if not row:
            continue
        steps = np.asarray(row["steps"])
        mean = np.asarray(row["mean"])
        sem = np.asarray(row["sem"])
        color = GROUP_COLOR_BY_KEY[group_key]
        lbl = GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " ")
        mean_sq = np.sqrt(np.maximum(mean, 0.0))
        lo_sq = np.sqrt(np.maximum(mean - sem, 0.0))
        hi_sq = np.sqrt(mean + sem)
        ax.plot(steps, mean_sq, linewidth=2.2, color=color, zorder=3, label=lbl)
        ax.fill_between(steps, lo_sq, hi_sq, color=color, alpha=0.16, zorder=2)
        ymax = max(ymax, float(np.max(hi_sq)))

    # sqrt-scale y-axis: place ticks at round linear values, show those values as labels
    _sqrt_tick_vals = [0, 100, 250, 500, 750, 1000]
    ax.set_yticks([np.sqrt(v) for v in _sqrt_tick_vals])
    ax.set_yticklabels([str(v) for v in _sqrt_tick_vals], fontsize=8)

    ax.set_xlim(0, 49)
    ax.set_ylim(0, ymax * 1.12 if ymax > 0 else 1.0)

    # x-axis: short label with denoising direction annotation
    ax.set_xlabel(
        r"Denoising step $t$    (0 = pure noise $\longrightarrow$ 49 = clean image)",
        fontsize=9,
    )
    # y-axis: short label; full formula lives in the title line below
    ax.set_ylabel(
        r"$\Gamma_t^{\mathrm{ref}}$  (squared score-gap, sqrt scale)",
        fontsize=9,
    )
    ax.set_title(
        r"$\Gamma_t^{\mathrm{ref}} = \|\epsilon^{\mathrm{mono}}(x_t^{\mathrm{mono}}) - \epsilon^{\mathrm{PoE}}(x_t^{\mathrm{mono}})\|^2$"
        r"  per group  (mean $\pm$ SEM, $n{=}50$ pair$\times$seed records)",
        fontsize=10, fontweight="bold",
    )
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _add_endpoint_rows(fig, outer[1], pilot_dir, seed)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_burden_distribution_figure(pilot_dir: Path, bundle_dir: Path, seed: int, out_path: Path) -> None:
    rows = _load_pair_summary(bundle_dir)
    fig = plt.figure(figsize=(15, 11))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3.8, 2.8], hspace=0.28)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[2.1, 1.0], wspace=0.28)

    ax_dist = fig.add_subplot(top[0, 0])
    data = [[float(row["gamma_ref_uniform"]) for row in rows if row["taxonomy_group_key"] == group_key] for group_key in GROUP_ORDER]
    if any(len(vals) > 0 for vals in data):
        violin = ax_dist.violinplot(
            [vals if len(vals) > 0 else [0.0] for vals in data],
            showmeans=True,
            showextrema=False,
        )
        for idx, body in enumerate(violin["bodies"]):
            body.set_facecolor(GROUP_COLOR_BY_KEY[GROUP_ORDER[idx]])
            body.set_alpha(0.72)
            body.set_edgecolor(GROUP_COLOR_BY_KEY[GROUP_ORDER[idx]])
            body.set_linewidth(1.2)
        if "cmeans" in violin:
            violin["cmeans"].set_color("#222222")
            violin["cmeans"].set_linewidth(1.5)
    else:
        ax_dist.text(0.5, 0.5, "No interaction-gap records found", ha="center", va="center", transform=ax_dist.transAxes, fontsize=10, color="#777777")
    ax_dist.set_xticks(np.arange(1, len(GROUP_ORDER) + 1))
    ax_dist.set_xticklabels([GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " ") for g in GROUP_ORDER], rotation=20, ha="right")
    ax_dist.set_xlabel(CAPTIONS[out_path.name]["axes"]["main_x"])
    ax_dist.set_ylabel(CAPTIONS[out_path.name]["axes"]["main_y"])
    ax_dist.set_title("Integrated Reference Burden by Group", fontsize=12, fontweight="bold")
    ax_dist.spines["top"].set_visible(False)
    ax_dist.spines["right"].set_visible(False)

    ax_sum = fig.add_subplot(top[0, 1])
    xs = np.arange(len(GROUP_ORDER))
    peak_means = [np.mean([float(row["peak_ref"]) for row in rows if row["taxonomy_group_key"] == group_key]) if any(row["taxonomy_group_key"] == group_key for row in rows) else 0.0 for group_key in GROUP_ORDER]
    peak_steps = [np.mean([float(row["peak_step_ref"]) for row in rows if row["taxonomy_group_key"] == group_key]) if any(row["taxonomy_group_key"] == group_key for row in rows) else 0.0 for group_key in GROUP_ORDER]
    ax_sum.plot(xs, peak_means, color="#2F4B7C", linewidth=2.0, marker="o", label="Peak Γ_t^ref")
    ax_sum.plot(xs, peak_steps, color="#BC5090", linewidth=2.0, marker="s", label="Peak timestep")
    ax_sum.set_xticks(xs)
    ax_sum.set_xticklabels([GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " ") for g in GROUP_ORDER], rotation=20, ha="right", fontsize=8)
    ax_sum.set_xlabel(CAPTIONS[out_path.name]["axes"]["aux_x"])
    ax_sum.set_ylabel(CAPTIONS[out_path.name]["axes"]["aux_y"])
    ax_sum.set_title("Peak Summaries", fontsize=12, fontweight="bold")
    ax_sum.legend(fontsize=8, framealpha=0.9)
    ax_sum.spines["top"].set_visible(False)
    ax_sum.spines["right"].set_visible(False)

    _add_endpoint_rows(fig, outer[1], pilot_dir, seed)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_confidence_ellipse(ax, x, y, color, n_std=1.5, alpha=0.18, lw=1.2):
    """Draw a covariance ellipse for points (x, y) at n_std standard deviations."""
    from matplotlib.patches import Ellipse
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    # Eigendecomposition of the covariance matrix
    vals, vecs = np.linalg.eigh(cov)
    # Clamp negative eigenvalues from floating point noise
    vals = np.maximum(vals, 0.0)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=w, height=h, angle=theta,
        facecolor=color, alpha=alpha,
        edgecolor=color, linewidth=lw,
        linestyle="--",
    )
    ax.add_patch(ell)


def render_bridge_figure(pilot_dir: Path, bundle_dir: Path, seed: int, out_path: Path) -> None:
    rows = _load_bridge_rows(bundle_dir)
    fig = plt.figure(figsize=(15, 11))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3.8, 2.8], hspace=0.28)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[2.2, 1.0], wspace=0.28)

    ax_scatter = fig.add_subplot(top[0, 0])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["taxonomy_group_key"]].append(row)
    for group_key in GROUP_ORDER:
        pts = grouped.get(group_key, [])
        if not pts:
            continue
        x = np.asarray([float(row["gamma_ref_uniform"]) for row in pts])
        y = np.asarray([float(row["semantic_gap"]) for row in pts])
        color = GROUP_COLOR_BY_KEY[group_key]
        lbl = GROUP_SHORT_LABEL_BY_KEY[group_key].replace("\n", " ")
        ax_scatter.scatter(x, y, color=color, alpha=0.85, s=30, label=lbl, zorder=3)
        _draw_confidence_ellipse(ax_scatter, x, y, color=color)
    ax_scatter.set_xlabel(CAPTIONS[out_path.name]["axes"]["main_x"], fontsize=9)
    ax_scatter.set_ylabel(CAPTIONS[out_path.name]["axes"]["main_y"], fontsize=9)
    ax_scatter.set_title(
        "Interaction Burden vs Semantic Gap\n(ellipses = 1.5σ per-group covariance)",
        fontsize=11, fontweight="bold",
    )
    handles, labels = ax_scatter.get_legend_handles_labels()
    if handles:
        ax_scatter.legend(fontsize=8, ncol=2, framealpha=0.9)
    ax_scatter.spines["top"].set_visible(False)
    ax_scatter.spines["right"].set_visible(False)

    ax_bar = fig.add_subplot(top[0, 1])
    xs = np.arange(len(GROUP_ORDER))
    means = []
    for group_key in GROUP_ORDER:
        pts = grouped.get(group_key, [])
        means.append(float(np.mean([float(row["semantic_gap"]) for row in pts])) if pts else 0.0)
    ax_bar.bar(xs, means, color=[GROUP_COLOR_BY_KEY[g] for g in GROUP_ORDER], alpha=0.86)
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels([GROUP_SHORT_LABEL_BY_KEY[g].replace("\n", " ") for g in GROUP_ORDER], rotation=20, ha="right", fontsize=8)
    ax_bar.set_xlabel(CAPTIONS[out_path.name]["axes"]["aux_x"])
    ax_bar.set_ylabel(CAPTIONS[out_path.name]["axes"]["aux_y"])
    ax_bar.set_title("Mean Semantic Gap by Group", fontsize=12, fontweight="bold")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    _add_endpoint_rows(fig, outer[1], pilot_dir, seed)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    bundle_dir = Path(args.bundle_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    render_theory_schematic(pilot_dir, args.seed, out_dir / "interaction_gap_theory_schematic.png")
    render_gamma_t_figure(pilot_dir, bundle_dir, args.seed, out_dir / "interaction_gap_gamma_t_covis.png")
    render_burden_distribution_figure(pilot_dir, bundle_dir, args.seed, out_dir / "interaction_gap_burden_distribution_covis.png")
    render_bridge_figure(pilot_dir, bundle_dir, args.seed, out_dir / "interaction_gap_bridge_to_semantics_covis.png")
    (out_dir / "interaction_gap_figure_captions.json").write_text(json.dumps(CAPTIONS, indent=2))
    print(f"Wrote interaction-gap figures to {out_dir}")


if __name__ == "__main__":
    main()
