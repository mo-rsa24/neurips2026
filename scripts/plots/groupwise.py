"""Group-wise taxonomy figures for the paper-facing reporting bundle."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from typing import Any

try:
    from taxonomy_manifest import GROUP_COLOR_BY_KEY, GROUP_LABEL_BY_KEY, GROUP_ORDER
except ImportError:
    from scripts.taxonomy_manifest import GROUP_COLOR_BY_KEY, GROUP_LABEL_BY_KEY, GROUP_ORDER

from .baseline import _traj_conditions
from .utils import (
    active_logical_anchor_label,
    BIN_ALPHAS,
    BIN_LABELS,
    LABEL_CUM_DELTA_D_t,
    LABEL_D_T_MSE,
    LABEL_D_t_MSE,
    LABEL_ECDF,
    LABEL_JEFFREYS,
    SCIPY_OK,
    TERM_COLOR,
    TERM_CONDITIONS,
    TERM_LABEL,
    TRAJ_COLOR,
    TRAJ_LABEL,
    bin_increments,
    ecdf_xy,
    get_present_poe,
    get_present_pstar,
    hide_top_right,
    kde_pmf,
    filter_semantic_baseline_scope,
    load_within_and,
    save_fig,
    stats,
    within_anchor_column,
    jeffreys_div,
)


def _ordered_groups(df: pd.DataFrame) -> list[tuple[str, str]]:
    if "taxonomy_group_key" not in df.columns:
        return []
    present = set(df["taxonomy_group_key"].dropna().tolist())
    return [(key, GROUP_LABEL_BY_KEY[key]) for key in GROUP_ORDER if key in present]


def _short_group_label(group_key: str, group_label: str) -> str:
    if group_key in GROUP_ORDER:
        idx = GROUP_ORDER.index(group_key) + 1
        compact = group_label.split(" - ", 1)[-1]
        return f"G{idx} {compact}"
    return group_label


def _panel_grid(n_panels: int, figsize: tuple[float, float] | None = None):
    n_panels = max(1, int(n_panels))
    if n_panels <= 2:
        n_rows, n_cols = 1, n_panels
    elif n_panels <= 4:
        n_rows, n_cols = 2, 2
    else:
        n_rows, n_cols = int(np.ceil(n_panels / 2)), 2

    if figsize is None:
        figsize = (16, max(5.5, 5.2 * n_rows))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_1d(axes).flatten()
    return fig, axes, n_rows, n_cols


def _set_row_ylabel(axes, n_rows: int, n_cols: int, label: str, fontsize: int = 10) -> None:
    for row_idx in range(n_rows):
        ax_idx = row_idx * n_cols
        if ax_idx < len(axes):
            axes[ax_idx].set_ylabel(label, fontsize=fontsize)


def _tight_layout_rect(include_legend: bool = False) -> tuple[float, float, float, float]:
    return (0.0, 0.0, 0.97, 0.95) if include_legend else (0.0, 0.0, 1.0, 0.95)


def _blank_panel(ax, title: str, message: str = "No data") -> None:
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, transform=ax.transAxes)


def _resolve_within_df(data_dir=None, within_and_records=None) -> pd.DataFrame | None:
    records = within_and_records
    if records is None and data_dir is not None:
        records = load_within_and(data_dir)
    if not records:
        return None
    return pd.DataFrame(records)


def _load_joint_image_scores(data_dir) -> pd.DataFrame | None:
    if data_dir is None:
        return None
    try:
        from .joint_probe_bar import load_joint_probes
    except ImportError:
        from joint_probe_bar import load_joint_probes

    try:
        _, image_df = load_joint_probes(data_dir)
    except FileNotFoundError:
        return None
    if image_df.empty:
        return None
    return image_df


def plot_06_groupwise(df_term, df_traj, out_dir, **kw):
    groups = _ordered_groups(df_traj)
    if not groups:
        print("  Skipping groupwise plot 06: taxonomy metadata is missing.")
        return

    conditions = _traj_conditions(df_traj, kw.get("pstar_filter"))
    anchor_label = active_logical_anchor_label(df_traj, fallback="logical anchor")
    fig, axes, n_rows, n_cols = _panel_grid(len(groups), figsize=(16, max(8.5, 4.8 * int(np.ceil(len(groups) / 2)))))

    totals = []
    for group_key, _ in groups:
        sub = df_traj[df_traj["taxonomy_group_key"] == group_key]
        for cond in conditions:
            totals.append(sum(bin_increments(sub, cond)))
    y_top = max(max(totals) * 1.15, 0.6) if totals else 1.0

    for ax, (group_key, group_label) in zip(axes, groups):
        sub = df_traj[df_traj["taxonomy_group_key"] == group_key]
        if sub.empty:
            _blank_panel(ax, group_label)
            continue

        x_pos = {c: float(i) for i, c in enumerate(conditions)}
        for cond in conditions:
            x = x_pos[cond]
            color = TRAJ_COLOR[cond]
            increments = bin_increments(sub, cond)
            bottom = 0.0
            for bi, height in enumerate(increments):
                ax.bar(
                    x,
                    height,
                    0.52,
                    bottom=bottom,
                    color=color,
                    alpha=BIN_ALPHAS[bi],
                    edgecolor="white",
                    linewidth=0.8,
                )
                bottom += height
            ax.text(
                x,
                bottom + y_top * 0.015,
                f"{bottom:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

        ax.set_title(group_label, fontsize=11, fontweight="bold")
        ax.set_xticks([x_pos[c] for c in conditions])
        ax.set_xticklabels(
            [TRAJ_LABEL[c] for c in conditions],
            fontsize=9,
            rotation=25 if len(conditions) > 3 else 0,
            ha="right" if len(conditions) > 3 else "center",
        )
        ax.set_xlim(-0.6, len(conditions) - 0.4)
        ax.set_ylim(bottom=0, top=y_top)
        ax.grid(axis="y", alpha=0.25)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    _set_row_ylabel(axes, n_rows, n_cols, LABEL_CUM_DELTA_D_t, fontsize=10)
    bin_handles = [
        Patch(facecolor="#777777", alpha=BIN_ALPHAS[bi], edgecolor="white", label=f"Steps {BIN_LABELS[bi]}")
        for bi in range(len(BIN_LABELS))
    ]
    fig.legend(handles=bin_handles, title="Time bin", fontsize=9, title_fontsize=10, loc="upper right")
    fig.suptitle(
        f"Plot 06 — Temporal Divergence from the {anchor_label} Logical Anchor by Taxonomy Group\n"
        "Opaque = early denoising steps; transparent = late.",
        fontsize=13,
    )
    fig.tight_layout(rect=_tight_layout_rect(include_legend=True))
    save_fig(fig, out_dir / "plot_06_stacked_bar_groupwise.png")


def plot_11_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    within_df = _resolve_within_df(data_dir=data_dir, within_and_records=kw.get("within_and_records"))
    if within_df is None or within_df.empty:
        print("  Skipping groupwise plot 11: within_and_distances.json not found.")
        return

    groups = _ordered_groups(df_term)
    if not groups:
        print("  Skipping groupwise plot 11: taxonomy metadata is missing.")
        return

    gap_conds = list(TERM_CONDITIONS) + get_present_poe(df_term)
    all_vals = []
    for group_key, _group_label in groups:
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        if not sub.empty:
            all_vals.extend(sub[gap_conds].to_numpy().reshape(-1).tolist())
    all_vals.extend(within_df["d_within_and"].tolist())
    y_top = max(max(all_vals) * 1.2, 0.35) if all_vals else 1.0

    fig, axes, n_rows, n_cols = _panel_grid(len(groups), figsize=(17, max(8.8, 4.9 * int(np.ceil(len(groups) / 2)))))
    rng = np.random.default_rng(42)
    anchor_label = active_logical_anchor_label(df_term, fallback="logical anchor")
    within_col = within_anchor_column(within_df)
    within_color = "#999999"

    for ax, (group_key, group_label) in zip(axes, groups):
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        within_vals = within_df[within_df["taxonomy_group_key"] == group_key][within_col].values
        if sub.empty or len(within_vals) == 0:
            _blank_panel(ax, group_label)
            continue

        x = 0.0
        jitter = rng.uniform(-0.18, 0.18, len(within_vals))
        ax.scatter(x + jitter, within_vals, color=within_color, s=34, alpha=0.48, linewidths=0.7, edgecolors="white")
        ax.plot([x - 0.26, x + 0.26], [within_vals.mean(), within_vals.mean()], color=within_color, lw=4.5)
        w_mean = within_vals.mean()
        w_std = within_vals.std()
        ax.axhspan(w_mean - w_std, w_mean + w_std, alpha=0.07, color=within_color, zorder=1)
        ax.axhline(w_mean, color=within_color, lw=1.2, ls="--", alpha=0.55, zorder=2)

        for xi, cond in enumerate(gap_conds, start=1):
            vals = sub[cond].values
            jitter = rng.uniform(-0.18, 0.18, len(vals))
            color = TERM_COLOR[cond]
            ax.scatter(xi + jitter, vals, color=color, s=40, alpha=0.52, linewidths=0.8, edgecolors="white", zorder=3)
            ax.plot([xi - 0.28, xi + 0.28], [vals.mean(), vals.mean()], color=color, lw=4.5, zorder=4)
            ratio = vals.mean() / w_mean if w_mean > 0 else float("nan")
            ax.text(
                xi,
                vals.mean() + y_top * 0.02,
                f"{vals.mean():.3f}\n×{ratio:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
                fontweight="bold",
            )

        ax.set_title(group_label, fontsize=11, fontweight="bold")
        labels = ["within-anchor"] + [TERM_LABEL[c] for c in gap_conds]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(bottom=0, top=y_top)
        ax.grid(axis="y", alpha=0.25)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    _set_row_ylabel(axes, n_rows, n_cols, r"Per-element MSE  $d_T$ or $d_{\mathrm{within}}$", fontsize=10)
    fig.suptitle(
        "Plot 11 — Gap Validation by Taxonomy Group\n"
        f"Within-{anchor_label} noise floor versus per-condition distances.",
        fontsize=13,
    )
    fig.tight_layout(rect=_tight_layout_rect())
    save_fig(fig, out_dir / "plot_11_within_and_noise_floor_groupwise.png")


def plot_15_groupwise(df_term, df_traj, out_dir, **kw):
    if not SCIPY_OK:
        print("  Skipping groupwise plot 15 (scipy required).")
        return

    pstar_conds = get_present_pstar(df_term)
    if not pstar_conds:
        print("  Skipping groupwise plot 15: no d_T_pstar_* column found.")
        return

    groups = _ordered_groups(df_term)
    baseline_conds = TERM_CONDITIONS + get_present_poe(df_term)
    all_conds = pstar_conds + baseline_conds
    anchor_label = active_logical_anchor_label(df_term, fallback="logical anchor")
    all_vals = df_term[all_conds].to_numpy().reshape(-1)
    x_grid = np.linspace(max(all_vals.min() * 0.8, 0), all_vals.max() * 1.1, 700)

    fig, axes, _n_rows, _n_cols = _panel_grid(len(groups), figsize=(16, max(8.8, 4.9 * int(np.ceil(len(groups) / 2)))))
    for ax, (group_key, group_label) in zip(axes, groups):
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        if sub.empty:
            _blank_panel(ax, group_label)
            continue

        for cond in pstar_conds:
            vals = sub[cond].dropna().values
            if len(vals) < 2:
                continue
            dens = stats.gaussian_kde(vals, bw_method="scott")(x_grid)
            color = TERM_COLOR[cond]
            ax.plot(x_grid, dens, color=color, lw=2.3, ls="-", label=TERM_LABEL[cond])
            ax.fill_between(x_grid, dens, alpha=0.12, color=color)

        for cond in baseline_conds:
            vals = sub[cond].dropna().values
            if len(vals) < 2:
                continue
            dens = stats.gaussian_kde(vals, bw_method="scott")(x_grid)
            color = TERM_COLOR[cond]
            ax.plot(x_grid, dens, color=color, lw=1.9, ls="--", alpha=0.82, label=TERM_LABEL[cond])
            ax.fill_between(x_grid, dens, alpha=0.07, color=color)

        ax.set_title(group_label, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Terminal distance to {anchor_label} (MSE)", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.grid(alpha=0.22)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    handles = [
        Line2D([0], [0], color=TERM_COLOR[c], lw=2.3, ls="-" if c in pstar_conds else "--", label=TERM_LABEL[c])
        for c in all_conds
    ]
    fig.legend(handles=handles, title="Condition", fontsize=9, title_fontsize=10, loc="upper right")
    fig.suptitle(
        "Plot 15 — Terminal Distance Distribution Across Conditions by Taxonomy Group",
        fontsize=13,
    )
    fig.tight_layout(rect=_tight_layout_rect(include_legend=True))
    save_fig(fig, out_dir / "plot_15_pstar_kde_groupwise.png")


def plot_17_groupwise(df_term, df_traj, out_dir, **kw):
    pstar_conds = get_present_pstar(df_term)
    if not pstar_conds:
        print("  Skipping groupwise plot 17: no d_T_pstar_* column found.")
        return

    groups = _ordered_groups(df_term)
    baseline_conds = TERM_CONDITIONS + get_present_poe(df_term)
    all_conds = pstar_conds + baseline_conds
    anchor_label = active_logical_anchor_label(df_term, fallback="logical anchor")
    y_top = max(float(df_term[all_conds].max().max()) * 1.12, 0.60)
    x_pos = {c: float(i) for i, c in enumerate(all_conds)}
    rng = np.random.default_rng(42)

    fig, axes, n_rows, n_cols = _panel_grid(len(groups), figsize=(16, max(8.8, 4.9 * int(np.ceil(len(groups) / 2)))))
    for ax, (group_key, group_label) in zip(axes, groups):
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        if sub.empty:
            _blank_panel(ax, group_label)
            continue

        for cond in all_conds:
            vals = sub[cond].values
            jitter = rng.uniform(-0.18, 0.18, len(vals))
            color = TERM_COLOR[cond]
            x = x_pos[cond]
            ax.scatter(x + jitter, vals, color=color, s=42, alpha=0.55, linewidths=1.0, edgecolors="white", zorder=3)
            ax.plot([x - 0.28, x + 0.28], [vals.mean(), vals.mean()], color=color, lw=4.6, zorder=4)
            ax.text(x, vals.mean() + y_top * 0.025, f"{vals.mean():.3f}", ha="center", va="bottom", fontsize=8, color=color)

        ax.axvline(len(pstar_conds) - 0.5, color="#CCCCCC", lw=1.0, ls="--", zorder=1)
        ax.set_title(group_label, fontsize=11, fontweight="bold")
        ax.set_xticks([x_pos[c] for c in all_conds])
        ax.set_xticklabels([TERM_LABEL[c] for c in all_conds], fontsize=8.5, rotation=18, ha="right")
        ax.set_xlim(-0.6, len(all_conds) - 0.4)
        ax.set_ylim(bottom=0, top=y_top)
        ax.grid(axis="y", alpha=0.25)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    _set_row_ylabel(axes, n_rows, n_cols, f"Terminal distance to {anchor_label} (per-element MSE)", fontsize=10)
    fig.suptitle(f"Plot 17 — Terminal Distance to {anchor_label} by Condition and Taxonomy Group", fontsize=13)
    fig.tight_layout(rect=_tight_layout_rect())
    save_fig(fig, out_dir / "plot_17_pstar_strip_groupwise.png")


def plot_reachability_semantic_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    required_cols = ["d_T_pstar_sdipc"]
    if not all(col in df_term.columns for col in required_cols):
        print("  Skipping semantics-qualified reachability plot: d_T_pstar_sdipc is missing.")
        return

    image_df = _load_joint_image_scores(data_dir)
    if image_df is None:
        print("  Skipping semantics-qualified reachability plot: joint_probe_scores.json not found.")
        return

    groups = _ordered_groups(df_term)
    if not groups:
        print("  Skipping semantics-qualified reachability plot: taxonomy metadata is missing.")
        return

    anchor_label = active_logical_anchor_label(df_term, fallback="logical anchor")
    within_df = _resolve_within_df(data_dir=data_dir, within_and_records=kw.get("within_and_records"))
    within_col = within_anchor_column(within_df)

    mono_rows = image_df[image_df["condition"] == "mono"].copy()
    if "semantic_pass" in mono_rows.columns:
        mono_scores = mono_rows[["pair_slug", "seed", "semantic_pass", "high_confidence_pass"]].copy()
    elif "joint_correctness_score" in mono_rows.columns:
        mono_rows = mono_rows[["pair_slug", "seed", "joint_correctness_score"]].copy()
        mono_rows["semantic_pass"] = mono_rows["joint_correctness_score"] >= 0.60
        mono_rows["high_confidence_pass"] = mono_rows["joint_correctness_score"] >= 0.75
        mono_scores = mono_rows[["pair_slug", "seed", "semantic_pass", "high_confidence_pass"]]
    else:
        print("  Skipping semantics-qualified reachability plot: monolithic semantic pass flags are unavailable.")
        return
    mono_scores = mono_scores.rename(
        columns={
            "semantic_pass": "mono_semantic_pass",
            "high_confidence_pass": "mono_high_confidence_pass",
        }
    )

    filtered_term = filter_semantic_baseline_scope(
        df_term,
        data_dir=data_dir,
        scope=kw.get("semantic_baseline_scope", "pair_qualified"),
        mono_pass_threshold=kw.get("mono_pass_threshold", 0.75),
        mono_seed_gate=kw.get("mono_seed_gate", "semantic"),
    )
    merged = filtered_term.merge(mono_scores, on=["pair_slug", "seed"], how="left")
    has_mono_ref = "d_T_pstar_sdipc_to_mono" in merged.columns

    y_top = max(
        float(
            pd.concat(
                [
                    merged["d_T_pstar_sdipc"],
                    merged["d_T_pstar_sdipc_to_mono"] if has_mono_ref else merged["d_T_pstar_sdipc"],
                ]
            ).max()
        )
        * 1.15,
        0.60,
    )

    fig, axes, n_rows, n_cols = _panel_grid(len(groups), figsize=(17, max(8.8, 4.9 * int(np.ceil(len(groups) / 2)))))
    rng = np.random.default_rng(42)
    x_labels = [
        f"PoE p* → {anchor_label}\n(all seeds)",
        "PoE p* → logical anchor\n(Mono semantic-pass)",
    ]
    if has_mono_ref:
        x_labels.append("PoE p* → Mono\n(all seeds)")
    x_pos = {label: float(i) for i, label in enumerate(x_labels)}

    for ax, (group_key, group_label) in zip(axes, groups):
        sub = merged[merged["taxonomy_group_key"] == group_key]
        if sub.empty:
            _blank_panel(ax, group_label)
            continue

        vals_all = sub["d_T_pstar_sdipc"].dropna().values
        vals_pass = sub[sub["mono_semantic_pass"] == True]["d_T_pstar_sdipc"].dropna().values
        vals_mono = sub["d_T_pstar_sdipc_to_mono"].dropna().values if has_mono_ref else np.array([])

        series = [
            (x_labels[0], vals_all, TERM_COLOR["d_T_pstar_sdipc"]),
            (x_labels[1], vals_pass, TERM_COLOR["d_T_pstar_sdipc"]),
        ]
        if has_mono_ref:
            series.append((x_labels[2], vals_mono, "#6F4E7C"))
        for label, vals, color in series:
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.16, 0.16, len(vals))
            x = x_pos[label]
            ax.scatter(x + jitter, vals, color=color, s=40, alpha=0.52, linewidths=0.9, edgecolors="white", zorder=3)
            ax.plot([x - 0.24, x + 0.24], [vals.mean(), vals.mean()], color=color, lw=4.2, zorder=4)
            ax.text(x, vals.mean() + y_top * 0.022, f"{vals.mean():.3f}", ha="center", va="bottom", fontsize=8, color=color)

        if within_df is not None and not within_df.empty:
            within_vals = within_df[within_df["taxonomy_group_key"] == group_key][within_col].dropna().values
            if len(within_vals):
                w_mean = float(within_vals.mean())
                ax.axhline(w_mean, color="#777777", lw=1.2, ls="--", alpha=0.70, zorder=1)
                ax.axhspan(
                    np.percentile(within_vals, 5),
                    np.percentile(within_vals, 95),
                    color="#777777",
                    alpha=0.07,
                    zorder=0,
                )
                ax.text(2.35, w_mean + y_top * 0.015, f"within-{anchor_label} {w_mean:.3f}", fontsize=8, color="#666666")

        pass_rate = sub["mono_semantic_pass"].fillna(False).mean()
        ax.set_title(f"{group_label}\nMono semantic-pass rate: {pass_rate:.2f}", fontsize=11, fontweight="bold")
        ax.set_xticks([x_pos[label] for label in x_labels])
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_xlim(-0.5, len(x_labels) - 0.2)
        ax.set_ylim(bottom=0, top=y_top)
        ax.grid(axis="y", alpha=0.25)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    _set_row_ylabel(axes, n_rows, n_cols, "Terminal distance (per-element MSE)", fontsize=10)
    subtitle = (
        f"PoE p* distance to {anchor_label}, mono semantic-pass subset, and PoE p* distance to Mono."
        if has_mono_ref
        else f"PoE p* distance to {anchor_label} and the mono semantic-pass subset."
    )
    fig.suptitle(
        f"Semantics-Qualified Reachability by Taxonomy Group\n{subtitle}",
        fontsize=13,
    )
    fig.tight_layout(rect=_tight_layout_rect())
    save_fig(fig, out_dir / "plot_35_reachability_semantic_groupwise.png")


def plot_20_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    if not SCIPY_OK:
        print("  Skipping groupwise plot 20 (scipy required).")
        return

    within_df = _resolve_within_df(data_dir=data_dir, within_and_records=kw.get("within_and_records"))
    groups = _ordered_groups(df_term)
    pstar_conds = get_present_pstar(df_term)
    baseline_conds = TERM_CONDITIONS + get_present_poe(df_term)
    anchor_label = active_logical_anchor_label(df_term, fallback="logical anchor")
    within_col = within_anchor_column(within_df)

    fig, axes, n_rows, n_cols = _panel_grid(len(groups), figsize=(16, max(8.8, 4.9 * int(np.ceil(len(groups) / 2)))))
    for ax, (group_key, group_label) in zip(axes, groups):
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        if sub.empty:
            _blank_panel(ax, group_label)
            continue

        if within_df is not None:
            within_vals = within_df[within_df["taxonomy_group_key"] == group_key][within_col].values
            if len(within_vals):
                wx, wy = ecdf_xy(within_vals)
                ax.step(wx, wy, color="#888888", lw=2.2, ls="--", where="post", label=f"Within-{anchor_label}")
                ax.axvspan(np.percentile(within_vals, 5), np.percentile(within_vals, 95), color="#888888", alpha=0.07)
                ax.axvline(np.median(within_vals), color="#888888", lw=0.8, ls=":", alpha=0.50)

        for cond in pstar_conds:
            vals = sub[cond].values
            x, y = ecdf_xy(vals)
            ax.step(x, y, color=TERM_COLOR[cond], lw=2.4, where="post", label=TERM_LABEL[cond])
            ax.axvline(np.median(vals), color=TERM_COLOR[cond], lw=0.8, ls=":", alpha=0.45)

        for cond in baseline_conds:
            vals = sub[cond].values
            x, y = ecdf_xy(vals)
            ax.step(x, y, color=TERM_COLOR[cond], lw=2.0, ls="--", where="post", label=TERM_LABEL[cond], alpha=0.82)
            ax.axvline(np.median(vals), color=TERM_COLOR[cond], lw=0.8, ls=":", alpha=0.40)

        ax.set_title(group_label, fontsize=11, fontweight="bold")
        ax.set_xlabel(LABEL_D_T_MSE, fontsize=9)
        ax.set_ylabel(LABEL_ECDF, fontsize=10)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.20)
        hide_top_right(ax)

    for ax in axes[len(groups):]:
        ax.axis("off")

    legend_handles = []
    if within_df is not None and not within_df.empty:
        legend_handles.append(Line2D([0], [0], color="#888888", lw=2.2, ls="--", label=f"Within-{anchor_label}"))
    for cond in pstar_conds:
        legend_handles.append(Line2D([0], [0], color=TERM_COLOR[cond], lw=2.4, ls="-", label=TERM_LABEL[cond]))
    for cond in baseline_conds:
        legend_handles.append(Line2D([0], [0], color=TERM_COLOR[cond], lw=2.0, ls="--", label=TERM_LABEL[cond]))
    if legend_handles:
        fig.legend(handles=legend_handles, title="Condition", fontsize=9, title_fontsize=10, loc="upper right")

    fig.suptitle(f"Plot 20 — ECDF: Distance from the {anchor_label} Logical Anchor by Taxonomy Group", fontsize=13)
    _set_row_ylabel(axes, n_rows, n_cols, LABEL_ECDF, fontsize=10)
    fig.tight_layout(rect=_tight_layout_rect(include_legend=bool(legend_handles)))
    save_fig(fig, out_dir / "plot_20_ecdf_groupwise.png")


def plot_21_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    if not SCIPY_OK:
        print("  Skipping groupwise plot 21 (scipy required).")
        return

    within_df = _resolve_within_df(data_dir=data_dir, within_and_records=kw.get("within_and_records"))
    groups = _ordered_groups(df_term)
    if not groups:
        print("  Skipping groupwise plot 21: taxonomy metadata is missing.")
        return

    prepared = []
    global_max = 0.0
    for group_key, group_label in groups:
        sub = df_term[df_term["taxonomy_group_key"] == group_key]
        if sub.empty:
            prepared.append((group_key, group_label, None))
            continue

        cond_registry = []
        if within_df is not None:
            within_vals = within_df[within_df["taxonomy_group_key"] == group_key]["d_within_and"].values
            if len(within_vals):
                cond_registry.append(("Within-anchor", "#888888", within_vals))
        for cond in get_present_pstar(sub):
            cond_registry.append((TERM_LABEL[cond], TERM_COLOR[cond], sub[cond].values))
        for cond in TERM_CONDITIONS + get_present_poe(sub):
            cond_registry.append((TERM_LABEL[cond], TERM_COLOR[cond], sub[cond].values))

        if len(cond_registry) < 2:
            prepared.append((group_key, group_label, None))
            continue

        all_vals = np.concatenate([vals for _, _, vals in cond_registry])
        x_grid = np.linspace(max(all_vals.min() * 0.70, 0), all_vals.max() * 1.10, 1000)
        pmfs = [kde_pmf(vals, x_grid) for _, _, vals in cond_registry]
        labels = [label for label, _, _ in cond_registry]
        colors = [color for _, color, _ in cond_registry]
        mat = np.zeros((len(cond_registry), len(cond_registry)))
        for i in range(len(cond_registry)):
            for j in range(i + 1, len(cond_registry)):
                j_val = jeffreys_div(pmfs[i], pmfs[j])
                mat[i, j] = j_val
                mat[j, i] = j_val
        global_max = max(global_max, float(mat.max()))
        prepared.append((group_key, group_label, (mat, labels, colors)))

    fig, axes, _n_rows, _n_cols = _panel_grid(len(prepared), figsize=(16, max(9.2, 5.0 * int(np.ceil(len(prepared) / 2)))))
    image_artist = None
    for ax, (_group_key, group_label, payload) in zip(axes, prepared):
        if payload is None:
            _blank_panel(ax, group_label)
            continue
        mat, labels, colors = payload
        image_artist = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(global_max * 1.05, 1e-6))
        thresh = mat.max() * 0.55 if mat.max() > 0 else 0.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                txt_color = "white" if mat[i, j] > thresh else "#333333"
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        for tick, color in zip(ax.get_xticklabels(), colors):
            tick.set_color(color)
        for tick, color in zip(ax.get_yticklabels(), colors):
            tick.set_color(color)
        ax.set_title(group_label, fontsize=11, fontweight="bold")

    for ax in axes[len(prepared):]:
        ax.axis("off")

    if image_artist is not None:
        fig.colorbar(image_artist, ax=axes.tolist(), shrink=0.8, label=LABEL_JEFFREYS)

    fig.suptitle("Plot 21 — Jeffrey's Divergence Heatmap by Taxonomy Group", fontsize=13)
    fig.tight_layout(rect=_tight_layout_rect())
    save_fig(fig, out_dir / "plot_21_jeffreys_heatmap_groupwise.png")


def _phase_end_step(df_traj: pd.DataFrame) -> int:
    steps = sorted(int(x) for x in df_traj["step"].dropna().unique())
    if not steps:
        return 0
    if 17 in steps:
        return 17
    return steps[min(len(steps) - 1, max(1, len(steps) // 3))]


def _trapz_over_steps(steps: np.ndarray, values: np.ndarray) -> float:
    if len(steps) == 0 or len(values) == 0:
        return float("nan")
    if len(steps) == 1:
        return float(values[0])
    steps_f = steps.astype(float)
    values_f = values.astype(float)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(values_f, steps_f))
    return float(np.trapz(values_f, steps_f))


def _scaled_heatmap_frame(df: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    raw = df[columns].astype(float).copy()
    scaled = raw.copy()
    for col in columns:
        vals = raw[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            scaled[col] = 0.0
            continue
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if abs(hi - lo) < 1e-12:
            scaled[col] = 0.5
        else:
            scaled[col] = (raw[col] - lo) / (hi - lo)
    return scaled.to_numpy(dtype=float), raw


def _semantic_group_summary(data_dir) -> pd.DataFrame:
    rows: list[dict] = []

    try:
        from .joint_probe_bar import load_joint_probes
    except ImportError:
        from joint_probe_bar import load_joint_probes
    try:
        from .blip_vqa_bar import load_blip_vqa
    except ImportError:
        from blip_vqa_bar import load_blip_vqa

    try:
        _, joint_image_df = load_joint_probes(data_dir)
    except FileNotFoundError:
        joint_image_df = pd.DataFrame()
    if not joint_image_df.empty and {"condition", "joint_correctness_score"}.issubset(joint_image_df.columns):
        joint_pair = (
            joint_image_df[joint_image_df["condition"].isin(["mono", "poe"])]
            .groupby(["taxonomy_group_key", "pair_slug", "condition"])["joint_correctness_score"]
            .mean()
            .reset_index()
        )
        joint_group = (
            joint_pair.groupby(["taxonomy_group_key", "condition"])["joint_correctness_score"]
            .mean()
            .unstack("condition")
        )
        for group_key, row in joint_group.iterrows():
            rows.append(
                {
                    "taxonomy_group_key": group_key,
                    "joint_probe_mono": float(row.get("mono", np.nan)),
                    "joint_probe_poe": float(row.get("poe", np.nan)),
                    "joint_probe_gap": float(row.get("mono", np.nan) - row.get("poe", np.nan)),
                }
            )

    try:
        blip_df = load_blip_vqa(data_dir)
    except FileNotFoundError:
        blip_df = pd.DataFrame()
    if not blip_df.empty and {"condition", "p_c1", "p_c2"}.issubset(blip_df.columns):
        blip_df = blip_df.copy()
        blip_df["joint_coverage"] = blip_df[["p_c1", "p_c2"]].min(axis=1)
        blip_df["dominance"] = (blip_df["p_c1"] - blip_df["p_c2"]).abs()
        blip_pair = (
            blip_df[blip_df["condition"].isin(["mono", "poe"])]
            .groupby(["taxonomy_group_key", "pair_slug", "condition"])[["joint_coverage", "dominance"]]
            .mean()
            .reset_index()
        )
        blip_group = blip_pair.groupby(["taxonomy_group_key", "condition"]).mean(numeric_only=True).unstack("condition")
        for group_key, row in blip_group.iterrows():
            rows.append(
                {
                    "taxonomy_group_key": group_key,
                    "blip_joint_coverage_mono": float(row.get(("joint_coverage", "mono"), np.nan)),
                    "blip_joint_coverage_poe": float(row.get(("joint_coverage", "poe"), np.nan)),
                    "blip_vqa_gap": float(
                        row.get(("joint_coverage", "mono"), np.nan) - row.get(("joint_coverage", "poe"), np.nan)
                    ),
                    "joint_coverage_gap": float(
                        row.get(("joint_coverage", "mono"), np.nan) - row.get(("joint_coverage", "poe"), np.nan)
                    ),
                    "dominance_delta": float(
                        row.get(("dominance", "poe"), np.nan) - row.get(("dominance", "mono"), np.nan)
                    ),
                }
            )

    if not rows:
        return pd.DataFrame()
    summary = pd.DataFrame(rows)
    summary = summary.groupby("taxonomy_group_key", as_index=False).first()
    summary["taxonomy_group_label"] = summary["taxonomy_group_key"].map(GROUP_LABEL_BY_KEY)
    return summary


def _load_oracle_groupwise_summary(data_dir) -> pd.DataFrame:
    if data_dir is None:
        return pd.DataFrame()
    candidates = [
        data_dir / "metrics" / "oracle_gap_groupwise_summary.json",
        data_dir / "oracle_gap_groupwise_summary.json",
    ]
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text())
            rows = payload.get("group_summaries") if isinstance(payload, dict) else payload
            if rows:
                df = pd.DataFrame(rows)
                if "taxonomy_group_label" not in df.columns and "taxonomy_group_key" in df.columns:
                    df["taxonomy_group_label"] = df["taxonomy_group_key"].map(GROUP_LABEL_BY_KEY)
                return df
    return pd.DataFrame()


def build_temporal_gap_summary(df_term, df_traj, data_dir=None, **kw) -> dict[str, Any]:
    within_df = _resolve_within_df(data_dir=data_dir, within_and_records=kw.get("within_and_records"))
    if within_df is None or within_df.empty:
        raise ValueError("within_and_distances.json is required for temporal gap summaries.")

    within_col = within_anchor_column(within_df)
    early_end = _phase_end_step(df_traj)
    last_step = int(df_traj["step"].max())

    within_stats = (
        within_df.groupby("taxonomy_group_key")[within_col]
        .agg(["mean", "std", "median"])
        .reset_index()
        .rename(columns={"mean": "within_mean", "std": "within_std", "median": "within_median"})
    )
    within_stats["within_upper"] = within_stats["within_mean"] + within_stats["within_std"].fillna(0.0)
    within_lookup = within_stats.set_index("taxonomy_group_key").to_dict(orient="index")

    pair_seed_rows: list[dict[str, Any]] = []
    for (pair_slug, seed), sub in df_traj.groupby(["pair_slug", "seed"]):
        sub = sub.sort_values("step")
        if "d_t_mono" not in sub.columns:
            continue
        vals = sub["d_t_mono"].to_numpy(dtype=float)
        steps = sub["step"].to_numpy(dtype=int)
        base = sub.iloc[0]
        group_key = base["taxonomy_group_key"]
        noise = within_lookup.get(group_key, {})
        threshold = float(noise.get("within_upper", np.nan))
        onset = None
        if np.isfinite(threshold):
            for step, value in zip(steps, vals):
                if value > threshold:
                    onset = int(step)
                    break
        early_mask = steps <= early_end
        early_auc = _trapz_over_steps(steps[early_mask], vals[early_mask])
        full_auc = _trapz_over_steps(steps, vals)
        terminal_gap = float(vals[-1]) if len(vals) else float("nan")
        within_mean = float(noise.get("within_mean", np.nan))
        pair_seed_rows.append(
            {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": base["taxonomy_group_label"],
                "pair_slug": pair_slug,
                "pair": base["pair"],
                "seed": int(seed),
                "onset_step": onset,
                "onset_found": onset is not None,
                "early_auc": early_auc,
                "full_auc": full_auc,
                "terminal_gap": terminal_gap,
                "within_mean": within_mean,
                "within_upper": threshold,
                "terminal_norm_gap": float(terminal_gap / within_mean) if np.isfinite(within_mean) and within_mean > 0 else np.nan,
            }
        )

    pair_seed_df = pd.DataFrame(pair_seed_rows)
    if pair_seed_df.empty:
        raise ValueError("No temporal gap records could be computed from d_t_mono.")

    pair_rows = []
    for pair_slug, sub in pair_seed_df.groupby("pair_slug"):
        first = sub.iloc[0]
        onset_vals = sub["onset_step"].dropna().to_numpy(dtype=float)
        pair_rows.append(
            {
                "taxonomy_group_key": first["taxonomy_group_key"],
                "taxonomy_group_label": first["taxonomy_group_label"],
                "pair_slug": pair_slug,
                "pair": first["pair"],
                "n_seeds": int(sub["seed"].nunique()),
                "onset_step": float(np.mean(onset_vals)) if onset_vals.size else float(last_step + 1),
                "onset_found_rate": float(sub["onset_found"].mean()),
                "early_auc": float(sub["early_auc"].mean()),
                "full_auc": float(sub["full_auc"].mean()),
                "terminal_gap": float(sub["terminal_gap"].mean()),
                "within_mean": float(sub["within_mean"].mean()),
                "terminal_norm_gap": float(sub["terminal_norm_gap"].mean()),
            }
        )
    pair_df = pd.DataFrame(pair_rows)

    group_rows = []
    for group_key, sub in pair_df.groupby("taxonomy_group_key"):
        group_rows.append(
            {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": GROUP_LABEL_BY_KEY.get(group_key, group_key),
                "n_pairs": int(sub["pair_slug"].nunique()),
                "mean_onset_step": float(sub["onset_step"].mean()),
                "onset_found_rate": float(sub["onset_found_rate"].mean()),
                "early_auc": float(sub["early_auc"].mean()),
                "full_auc": float(sub["full_auc"].mean()),
                "terminal_gap": float(sub["terminal_gap"].mean()),
                "within_mean": float(sub["within_mean"].mean()),
                "terminal_norm_gap": float(sub["terminal_norm_gap"].mean()),
            }
        )
    group_df = pd.DataFrame(group_rows)
    if not group_df.empty:
        group_df = group_df.set_index("taxonomy_group_key").reindex(GROUP_ORDER).reset_index()
        group_df["taxonomy_group_label"] = group_df["taxonomy_group_key"].map(GROUP_LABEL_BY_KEY)

    return {
        "per_pair_seed": pair_seed_df,
        "per_pair": pair_df,
        "per_group": group_df,
        "within_stats": within_stats,
        "meta": {
            "logical_anchor_label": active_logical_anchor_label(df_term, fallback="logical anchor"),
            "within_anchor_column": within_col,
            "early_end_step": int(early_end),
            "last_step": int(last_step),
            "onset_threshold_rule": "first d_t_mono step above within_mean + within_std for the same taxonomy group",
            "auc_rule": "trapezoidal integration over denoising steps",
            "terminal_norm_gap_rule": "terminal_gap / within_mean",
        },
    }


def plot_direct_gap_curves_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    groups = _ordered_groups(df_traj)
    if not groups:
        print("  Skipping direct gap curves: taxonomy metadata is missing.")
        return

    summary = build_temporal_gap_summary(df_term, df_traj, data_dir=data_dir, **kw)
    within_stats = summary["within_stats"].set_index("taxonomy_group_key")
    pair_first = (
        df_traj.groupby(["taxonomy_group_key", "pair_slug", "step"])["d_t_mono"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    legend_handles = []
    max_y = 0.0

    for group_key, group_label in groups:
        sub = pair_first[pair_first["taxonomy_group_key"] == group_key]
        if sub.empty:
            continue

        pivot = sub.pivot(index="pair_slug", columns="step", values="d_t_mono").sort_index(axis=1)
        steps = pivot.columns.to_numpy(dtype=int)
        mean_vals = pivot.mean(axis=0).to_numpy(dtype=float)
        sem_vals = pivot.sem(axis=0).fillna(0.0).to_numpy(dtype=float)
        color = GROUP_COLOR_BY_KEY.get(group_key, TRAJ_COLOR["d_t_mono"])
        label = _short_group_label(group_key, group_label)

        ax.plot(steps, mean_vals, color=color, lw=2.6, label=label)
        ax.fill_between(
            steps,
            np.maximum(mean_vals - sem_vals, 0.0),
            mean_vals + sem_vals,
            color=color,
            alpha=0.12,
        )
        max_y = max(max_y, float(np.nanmax(mean_vals + sem_vals)))

        if group_key in within_stats.index:
            noise = within_stats.loc[group_key]
            within_mean = float(noise["within_mean"])
            ax.axhline(within_mean, color=color, lw=1.15, ls="--", alpha=0.35)
            max_y = max(max_y, within_mean)

        onset_row = summary["per_group"][summary["per_group"]["taxonomy_group_key"] == group_key]
        if not onset_row.empty and np.isfinite(float(onset_row.iloc[0]["mean_onset_step"])):
            onset = float(onset_row.iloc[0]["mean_onset_step"])
            onset_y = float(np.interp(onset, steps.astype(float), mean_vals.astype(float)))
            ax.scatter([onset], [onset_y], color=color, s=34, zorder=5, edgecolors="white", linewidths=0.7)

        legend_handles.append(Line2D([0], [0], color=color, lw=2.6, label=label))

    fig.suptitle(
        "Direct Semantic-vs-PoE Gap Curves by Taxonomy Group\n"
        "Solid lines show mean pair-first $d_t^{\\mathrm{mono}}$ with SEM bands; "
        "same-color dashed lines show within-anchor means; dots mark mean onset.",
        fontsize=13,
    )
    ax.set_xlabel("Denoising step", fontsize=10)
    ax.set_ylabel(LABEL_D_t_MSE, fontsize=9)
    ax.set_xlim(float(pair_first["step"].min()), float(pair_first["step"].max()))
    if max_y > 0:
        ax.set_ylim(0.0, max_y * 1.08)
    ax.grid(alpha=0.22)
    hide_top_right(ax)
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    fig.tight_layout(rect=_tight_layout_rect(include_legend=True))
    save_fig(fig, out_dir / "plot_direct_gap_curves_groupwise.png")


def plot_temporal_gap_summary(df_term, df_traj, out_dir, data_dir=None, **kw):
    try:
        summary = build_temporal_gap_summary(df_term, df_traj, data_dir=data_dir, **kw)
    except ValueError as exc:
        print(f"  Skipping temporal gap summary: {exc}")
        return

    payload = {
        "meta": summary["meta"],
        "group_summaries": summary["per_group"].to_dict(orient="records"),
        "pair_summaries": summary["per_pair"].to_dict(orient="records"),
        "pair_seed_summaries": summary["per_pair_seed"].to_dict(orient="records"),
    }
    (out_dir / "temporal_gap_summary.json").write_text(json.dumps(payload, indent=2))

    group_df = summary["per_group"].copy()
    if group_df.empty:
        print("  Skipping temporal gap summary heatmap: no group summary rows.")
        return
    columns = ["mean_onset_step", "early_auc", "full_auc", "terminal_norm_gap"]
    labels = ["Onset", "Early AUC", "Full AUC", "Terminal / noise"]
    matrix, raw = _scaled_heatmap_frame(group_df, columns)

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    image = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(group_df)))
    ax.set_yticklabels(group_df["taxonomy_group_label"].fillna(group_df["taxonomy_group_key"]), fontsize=9)
    for i in range(len(group_df)):
        for j, col in enumerate(columns):
            value = raw.iloc[i][col]
            txt = "NA" if not np.isfinite(value) else f"{value:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="#222222")
    ax.set_title("Temporal gap summary by taxonomy group", fontsize=12, fontweight="bold")
    hide_top_right(ax)
    fig.colorbar(image, ax=ax, shrink=0.85, label="Per-column min-max scaled")
    fig.tight_layout()
    save_fig(fig, out_dir / "plot_temporal_gap_summary_heatmap.png")


def plot_regime_summary(df_term, df_traj, out_dir, data_dir=None, **kw):
    try:
        temporal = build_temporal_gap_summary(df_term, df_traj, data_dir=data_dir, **kw)
    except ValueError as exc:
        print(f"  Skipping regime summary: {exc}")
        return

    group_df = temporal["per_group"].copy()
    if group_df.empty:
        print("  Skipping regime summary: no temporal group summaries available.")
        return
    group_df = group_df.rename(columns={"mean_onset_step": "onset_step"})

    if data_dir is not None:
        semantic_df = _semantic_group_summary(data_dir)
        if not semantic_df.empty:
            group_df = group_df.merge(
                semantic_df.drop(columns=["taxonomy_group_label"], errors="ignore"),
                on="taxonomy_group_key",
                how="left",
            )
        oracle_df = _load_oracle_groupwise_summary(data_dir)
        if not oracle_df.empty:
            keep_cols = [
                "taxonomy_group_key",
                "oracle_peak_mean",
                "oracle_onset_mean",
                "corr_proxy_oracle_mean",
            ]
            group_df = group_df.merge(oracle_df[keep_cols], on="taxonomy_group_key", how="left")

        basin_summary = _basin_group_summary(data_dir)
        if not basin_summary.empty:
            basin_cols = ["taxonomy_group_key"]
            for _bcol in [
                "variance_ratio_mean", "trace_cov_ratio_mean",
                "entropy_delta_mean", "wrong_basin_rate_mean",
            ]:
                if _bcol in basin_summary.columns:
                    basin_cols.append(_bcol)
            if "cluster_overlap_mean" in basin_summary.columns:
                basin_summary["basin_divergence_mean"] = 1.0 - basin_summary["cluster_overlap_mean"].fillna(1.0)
                basin_cols.append("basin_divergence_mean")
            group_df = group_df.merge(basin_summary[basin_cols], on="taxonomy_group_key", how="left")

    group_df["taxonomy_group_label"] = group_df["taxonomy_group_key"].map(GROUP_LABEL_BY_KEY)
    group_df = group_df.set_index("taxonomy_group_key").reindex(GROUP_ORDER).reset_index()

    core_columns = ["terminal_norm_gap", "onset_step", "early_auc", "joint_probe_gap", "blip_vqa_gap"]
    optional_columns = []
    _optional_labels = {
        "dominance_delta": "Dominance delta",
        "oracle_peak_mean": "Oracle peak",
        "oracle_onset_mean": "Oracle onset",
        "corr_proxy_oracle_mean": "Proxy corr",
        "variance_ratio_mean": "PoE/Mono variance",
        "trace_cov_ratio_mean": "Trace-cov ratio",
        "entropy_delta_mean": "Basin entropy Δ",
        "basin_divergence_mean": "Basin divergence",
        "wrong_basin_rate_mean": "Wrong-basin rate",
    }
    for col in [
        "dominance_delta", "oracle_peak_mean", "oracle_onset_mean", "corr_proxy_oracle_mean",
        "variance_ratio_mean", "trace_cov_ratio_mean", "entropy_delta_mean",
        "basin_divergence_mean", "wrong_basin_rate_mean",
    ]:
        if col in group_df.columns and group_df[col].notna().any():
            optional_columns.append(col)
    columns = core_columns + optional_columns
    labels = [
        "Terminal / noise",
        "Onset",
        "Early AUC",
        "Joint-probe gap",
        "BLIP coverage gap",
    ] + [_optional_labels[col] for col in optional_columns]

    matrix, raw = _scaled_heatmap_frame(group_df, columns)
    payload = {
        "meta": {
            **temporal["meta"],
            "joint_probe_gap_rule": "groupwise mean joint_correctness_score(mono) - groupwise mean joint_correctness_score(poe)",
            "blip_vqa_gap_rule": "groupwise mean joint_coverage(mono) - groupwise mean joint_coverage(poe)",
            "dominance_delta_rule": "groupwise mean dominance(poe) - groupwise mean dominance(mono)",
        },
        "group_summaries": group_df.to_dict(orient="records"),
    }
    (out_dir / "regime_summary.json").write_text(json.dumps(payload, indent=2))

    fig, ax = plt.subplots(figsize=(max(9.2, 1.2 * len(columns) + 3.5), 5.9))
    image = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_yticks(range(len(group_df)))
    ax.set_yticklabels(group_df["taxonomy_group_label"].fillna(group_df["taxonomy_group_key"]), fontsize=9)
    for i in range(len(group_df)):
        for j, col in enumerate(columns):
            value = raw.iloc[i][col]
            txt = "NA" if not np.isfinite(value) else f"{value:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="#222222")
    ax.set_title("Interaction-regime summary by taxonomy group", fontsize=12, fontweight="bold")
    hide_top_right(ax)
    fig.colorbar(image, ax=ax, shrink=0.85, label="Per-column min-max scaled")
    fig.tight_layout()
    save_fig(fig, out_dir / "plot_regime_summary_heatmap.png")


# ---------------------------------------------------------------------------
# CLIP semantic gap figures
# ---------------------------------------------------------------------------

def _load_clip_semantic_gap(data_dir) -> pd.DataFrame | None:
    if data_dir is None:
        return None
    path = Path(data_dir) / "metrics" / "clip_semantic_gap.json"
    if not path.exists():
        return None
    records = json.loads(path.read_text())
    if not records:
        return None
    return pd.DataFrame(records)


def plot_clip_semantic_gap_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    """Two-panel CLIP semantic gap figure.

    Left panel:  CLIP mono-PoE semantic gap (1 - cosine_similarity) per group.
                 Directly quantifies how semantically different the two composition
                 methods' outputs are — rises with interaction-field complexity.

    Right panel: CLIP solo coverage (mean of sim_c1 and sim_c2) per group and
                 condition (mono, poe, pstar_sdipc).
    """
    out_dir = Path(out_dir)
    df = _load_clip_semantic_gap(data_dir)
    if df is None:
        print("plot_clip_semantic_gap_groupwise: clip_semantic_gap.json not found — skipping")
        return

    groups = [
        (key, GROUP_LABEL_BY_KEY.get(key, key))
        for key in GROUP_ORDER
        if key in df["taxonomy_group_key"].values
    ]
    if not groups:
        return

    short_labels = [f"G{i+1}" for i in range(len(groups))]
    x = np.arange(len(groups))
    group_keys = [g[0] for g in groups]

    fig, (ax_gap, ax_cov) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.subplots_adjust(wspace=0.38)

    # --- Left panel: mono-PoE semantic gap per group ---
    gap_df = df[df["condition"] == "_mono_poe_gap"].copy()
    bars_gap, errs_gap = [], []
    for gkey in group_keys:
        vals = gap_df[gap_df["taxonomy_group_key"] == gkey]["clip_mono_poe_gap"].dropna()
        bars_gap.append(vals.mean() if len(vals) else float("nan"))
        errs_gap.append(vals.sem() if len(vals) > 1 else 0.0)

    group_colors = [GROUP_COLOR_BY_KEY.get(gk, "#888888") for gk in group_keys]
    ax_gap.bar(x, bars_gap, yerr=errs_gap, color=group_colors, edgecolor="white",
               linewidth=0.8, capsize=3, width=0.55, error_kw={"elinewidth": 1.2})
    for xi, val in zip(x, bars_gap):
        if np.isfinite(val):
            ax_gap.text(xi, val + max(errs_gap + [0.002]) + 0.003, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=8)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(short_labels, fontsize=10)
    ax_gap.set_ylabel("CLIP semantic gap  (1 − cos(mono, PoE))", fontsize=9)
    ax_gap.set_title("Semantic Gap Between Methods\n(higher = more interaction-field burden)",
                     fontsize=10, fontweight="bold")
    ax_gap.set_ylim(bottom=0)
    hide_top_right(ax_gap)

    # --- Right panel: CLIP solo coverage per group per condition ---
    cov_df = df[df["condition"].isin(["mono", "poe", "pstar_sdipc"])].copy()
    cond_order = ["mono", "poe", "pstar_sdipc"]
    cond_colors = {"mono": "#E15759", "poe": "#F28E2B", "pstar_sdipc": "#E8A838"}
    cond_labels = {"mono": "Mono", "poe": "PoE", "pstar_sdipc": "PoE p*"}
    n_cond = len(cond_order)
    width = 0.22
    offsets = np.linspace(-(n_cond - 1) * width / 2, (n_cond - 1) * width / 2, n_cond)

    for ci, cond in enumerate(cond_order):
        sub = cov_df[cov_df["condition"] == cond]
        means, sems = [], []
        for gkey in group_keys:
            vals = sub[sub["taxonomy_group_key"] == gkey]["joint_coverage"].dropna()
            means.append(vals.mean() if len(vals) else float("nan"))
            sems.append(vals.sem() if len(vals) > 1 else 0.0)
        ax_cov.bar(x + offsets[ci], means, yerr=sems,
                   color=cond_colors[cond], label=cond_labels[cond],
                   edgecolor="white", linewidth=0.6, capsize=2,
                   width=width, error_kw={"elinewidth": 1.0})

    ax_cov.set_xticks(x)
    ax_cov.set_xticklabels(short_labels, fontsize=10)
    ax_cov.set_ylabel("CLIP solo coverage  (mean sim to solo_a, solo_b)", fontsize=9)
    ax_cov.set_title("Concept Coverage vs Solo Endpoints\n(higher = both concepts well-preserved)",
                     fontsize=10, fontweight="bold")
    ax_cov.set_ylim(0, 1.05)
    ax_cov.legend(fontsize=8, framealpha=0.7, loc="lower left")
    hide_top_right(ax_cov)

    # Shared group legend below both panels
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=GROUP_COLOR_BY_KEY.get(gk, "#888"), label=f"G{i+1}: {gl.split(' - ', 1)[-1]}")
        for i, (gk, gl) in enumerate(groups)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.08), framealpha=0.85)

    fig.suptitle("CLIP Image-Space Semantic Analysis by Taxonomy Group",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, out_dir / "plot_clip_semantic_gap_groupwise.png")


# ---------------------------------------------------------------------------
# Corrected joint probe figure (pair-type-aware, multi-seed)
# ---------------------------------------------------------------------------

def plot_joint_probe_corrected_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    """Grouped bar chart of pair-type-aware joint correctness score by group and condition.

    Uses the corrected joint_probe_scores.json where each group is evaluated with
    semantically appropriate probes (factorized for G2, collision for G6, etc.).
    """
    out_dir = Path(out_dir)
    df_joint = _load_joint_image_scores(data_dir)
    if df_joint is None or df_joint.empty:
        print("plot_joint_probe_corrected_groupwise: joint_probe_scores not found — skipping")
        return

    if "taxonomy_group_key" not in df_joint.columns:
        print("plot_joint_probe_corrected_groupwise: taxonomy_group_key missing — skipping")
        return

    groups = [
        (key, GROUP_LABEL_BY_KEY.get(key, key))
        for key in GROUP_ORDER
        if key in df_joint["taxonomy_group_key"].values
    ]
    if not groups:
        return

    group_keys = [g[0] for g in groups]
    short_labels = [f"G{i+1}" for i in range(len(groups))]
    x = np.arange(len(groups))

    SEMANTIC_PASS_THRESHOLD = 0.58

    cond_order = ["mono", "poe", "pstar_sdipc"]
    cond_colors = {"mono": "#E15759", "poe": "#F28E2B", "pstar_sdipc": "#E8A838"}
    cond_labels = {"mono": "Mono", "poe": "PoE", "pstar_sdipc": "PoE p*"}
    n_cond = len(cond_order)
    width = 0.22
    offsets = np.linspace(-(n_cond - 1) * width / 2, (n_cond - 1) * width / 2, n_cond)

    fig, ax = plt.subplots(figsize=(10, 4.8))

    for ci, cond in enumerate(cond_order):
        sub = df_joint[df_joint["condition"] == cond] if "condition" in df_joint.columns else pd.DataFrame()
        means, sems = [], []
        for gkey in group_keys:
            if sub.empty:
                means.append(float("nan"))
                sems.append(0.0)
                continue
            vals = sub[sub["taxonomy_group_key"] == gkey]["joint_correctness_score"].dropna()
            means.append(vals.mean() if len(vals) else float("nan"))
            sems.append(vals.sem() if len(vals) > 1 else 0.0)
        ax.bar(x + offsets[ci], means, yerr=sems,
               color=cond_colors[cond], label=cond_labels[cond],
               edgecolor="white", linewidth=0.6, capsize=2,
               width=width, error_kw={"elinewidth": 1.0})

    ax.axhline(SEMANTIC_PASS_THRESHOLD, color="#444444", linewidth=1.0,
               linestyle="--", alpha=0.7, label=f"Pass threshold ({SEMANTIC_PASS_THRESHOLD})")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylabel("Joint correctness score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Unified Joint Correctness by Taxonomy Group\n"
        "(G1/G3–G6: identical 5-probe set · G2: factorized probes, shown separately)",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=9, framealpha=0.8, loc="upper right")
    hide_top_right(ax)

    # Group subtitle labels
    for i, (gk, gl) in enumerate(groups):
        short_mech = gl.split(" - ", 1)[-1] if " - " in gl else gl
        ax.text(i, -0.11, short_mech, ha="center", va="top", fontsize=6.5,
                color="#555555", transform=ax.get_xaxis_transform())

    fig.tight_layout()
    save_fig(fig, out_dir / "plot_joint_probe_corrected_groupwise.png")


# ---------------------------------------------------------------------------
# Per-probe breakdown figure (diagnostic transparency)
# ---------------------------------------------------------------------------

def plot_probe_breakdown_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    """One subplot per probe showing mean effective score per group for mono vs PoE.

    Applies only to the unified 5-probe set (G1/G3-G6). G2 is excluded because
    it uses factorized probes that are not comparable to the unified set.
    """
    out_dir = Path(out_dir)
    try:
        from .joint_probe_bar import load_joint_probes
    except ImportError:
        from joint_probe_bar import load_joint_probes
    try:
        probe_df, _ = load_joint_probes(Path(data_dir) / "metrics" if data_dir else Path("."))
    except FileNotFoundError:
        print("plot_probe_breakdown_groupwise: joint_probe_scores.json not found — skipping")
        return
    if probe_df.empty or "probe" not in probe_df.columns:
        print("plot_probe_breakdown_groupwise: no probe records — skipping")
        return

    UNIFIED_PROBES = ["a_present", "b_present", "both_present", "distinct_entities", "one_dominant"]
    PROBE_LABELS = {
        "a_present": "A present",
        "b_present": "B present",
        "both_present": "Both present",
        "distinct_entities": "Distinct entities",
        "one_dominant": "Balanced",
    }
    PROBE_POSITIVE = {
        "a_present": True, "b_present": True, "both_present": True,
        "distinct_entities": True, "one_dominant": True,
    }

    # Exclude G2 (factorized probes), exclude solo conditions
    EXCLUDE_GROUPS = {"group2_factorization"}
    sub = probe_df[
        probe_df["probe"].isin(UNIFIED_PROBES) &
        ~probe_df.get("taxonomy_group_key", pd.Series(dtype=str)).isin(EXCLUDE_GROUPS) &
        probe_df["condition"].isin(["mono", "poe"])
    ].copy()
    if sub.empty:
        print("plot_probe_breakdown_groupwise: no data for unified probes — skipping")
        return

    # Compute effective score
    sub["eff_score"] = sub.apply(
        lambda r: float(r["score"]) if PROBE_POSITIVE.get(r["probe"], True) else 1.0 - float(r["score"]),
        axis=1,
    )

    groups = [k for k in GROUP_ORDER if k != "group2_factorization" and k in sub.get("taxonomy_group_key", pd.Series()).values]
    short_labels = [f"G{GROUP_ORDER.index(g)+1}" for g in groups]
    group_colors = [GROUP_COLOR_BY_KEY.get(g, "#888888") for g in groups]

    cond_hatches = {"mono": "", "poe": "//"}
    cond_edge = {"mono": "white", "poe": "#666666"}

    n_probes = len(UNIFIED_PROBES)
    fig, axes = plt.subplots(1, n_probes, figsize=(3.2 * n_probes, 4.0), sharey=True)

    width = 0.30
    x = np.arange(len(groups))

    for pi, probe in enumerate(UNIFIED_PROBES):
        ax = axes[pi]
        probe_sub = sub[sub["probe"] == probe]
        for ci, cond in enumerate(["mono", "poe"]):
            offset = (ci - 0.5) * width
            cond_sub = probe_sub[probe_sub["condition"] == cond]
            means, sems = [], []
            for gk in groups:
                vals = cond_sub[cond_sub["taxonomy_group_key"] == gk]["eff_score"].dropna()
                means.append(vals.mean() if len(vals) else float("nan"))
                sems.append(vals.sem() if len(vals) > 1 else 0.0)
            for gi, (m, s, gc) in enumerate(zip(means, sems, group_colors)):
                ax.bar(x[gi] + offset, m, width=width, yerr=s,
                       color=gc, alpha=0.85 if cond == "mono" else 0.55,
                       hatch=cond_hatches[cond], edgecolor=cond_edge[cond],
                       linewidth=0.5, capsize=2,
                       error_kw={"elinewidth": 0.8})

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(PROBE_LABELS[probe], fontsize=8.5, fontweight="bold")
        if pi == 0:
            ax.set_ylabel("Effective score (0–1)", fontsize=8.5)
        hide_top_right(ax)

    # Legend
    from matplotlib.patches import Patch as MPatch
    legend_elems = [
        MPatch(facecolor="#888888", alpha=0.85, label="Mono"),
        MPatch(facecolor="#888888", alpha=0.55, hatch="//", edgecolor="#666666", label="PoE"),
    ]
    axes[-1].legend(handles=legend_elems, fontsize=8, loc="upper right", framealpha=0.8)

    fig.suptitle(
        "Per-Probe BLIP-VQA Effective Scores by Taxonomy Group\n"
        "(G2 excluded — uses factorized probes; solid=Mono, hatched=PoE)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, out_dir / "plot_probe_breakdown_groupwise.png")
    print(f"  → {out_dir / 'plot_probe_breakdown_groupwise.png'}")


# ---------------------------------------------------------------------------
# Representative-pair combined figure (images + pair-seed-specific probe bars)
# ---------------------------------------------------------------------------

_REP_PAIR_SEED = 2  # fixed seed shown in all panels

_REP_PAIR_SLUGS = {
    "group1_cooccurrence":                  "a_butterfly__x__a_flower_meadow",
    "group2_factorization":                 "a_dog__x__oil_painting_style",
    "group3_role_separable_object_scene":   "a_picnic_table__x__a_snowstorm",
    "group4_dual_object_composition":       "a_typewriter__x__a_cactus",
    "group5_concept_prior_entanglement":    "fluffy__x__a_stone",
    "group6_coherent_collision":            "a_cat__x__a_dog",
}

_DATA_ROOT = Path("/datasets/mmolefe/neurips2026/pilot_5seeds")


def _load_rep_probe_scores(probe_df: "pd.DataFrame", group_key: str, seed: int) -> dict:
    """Return {condition: {probe: effective_score}} for a representative pair + seed."""
    slug = _REP_PAIR_SLUGS.get(group_key, "")
    sub = probe_df[
        (probe_df.get("pair_slug", pd.Series(dtype=str)) == slug) &
        (probe_df.get("seed", pd.Series(dtype=int)) == seed)
    ]
    result: dict[str, dict[str, float]] = {}
    for _, row in sub.iterrows():
        cond = row.get("condition", "")
        probe = row.get("probe", "")
        pos = bool(row.get("probe_positive", True))
        score = float(row.get("score", 0.5))
        eff = score if pos else 1.0 - score
        result.setdefault(cond, {})[probe] = eff
    return result


def plot_representative_pair_probe_figure(
    df_term,
    df_traj,
    out_dir,
    data_dir=None,
    scorer: str = "blip",
    show_detection: bool = False,
    **kw,
):
    """3×2 grid: each panel = decoded images (bottom) + pair-seed probe bars (top).

    Parameters
    ----------
    scorer : "blip" | "vlm"
        Which probe scores to load.  "blip" loads joint_probe_scores.json
        (BLIP-VQA, existing behaviour).  "vlm" loads vlm_probe_scores.json
        (LLaVA-1.6 / InternVL2, written by eval_vlm_probes.py).
    show_detection : bool
        If True, add a compact OWL-ViT detection sub-panel between the probe
        bars and the decoded images.  Requires detection_scores.json written
        by eval_detection_probes.py.
    """
    from PIL import Image as PILImage
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches

    out_dir = Path(out_dir)
    metrics_dir = Path(data_dir) / "metrics" if data_dir else Path(".")

    try:
        from .joint_probe_bar import load_probes, load_detection_scores
    except ImportError:
        from joint_probe_bar import load_probes, load_detection_scores

    try:
        probe_df, _ = load_probes(metrics_dir, scorer=scorer)
    except FileNotFoundError as exc:
        print(f"plot_representative_pair_probe_figure: {exc} — skipping")
        return
    if probe_df.empty:
        print("plot_representative_pair_probe_figure: no probe records — skipping")
        return

    det_df = pd.DataFrame()
    if show_detection:
        det_df = load_detection_scores(metrics_dir)
        if det_df.empty:
            print(
                "plot_representative_pair_probe_figure: detection_scores.json not found "
                "or empty — drawing without detection panel"
            )
            show_detection = False

    # Determine which probes to show per group
    UNIFIED_PROBES = ["a_present", "b_present", "both_present", "distinct_entities", "one_dominant"]
    FACTORIZED_PROBES = ["content_preserved", "factor_applied"]
    PROBE_SHORT = {
        "a_present": "A\npresent", "b_present": "B\npresent",
        "both_present": "Both\npresent", "distinct_entities": "Distinct\nentities",
        "one_dominant": "Balanced",
        "content_preserved": "Content\npreserved", "factor_applied": "Factor\napplied",
    }

    groups = list(_REP_PAIR_SLUGS.keys())
    seed = _REP_PAIR_SEED

    # Layout: with detection panel we need a taller figure and an extra row per panel
    fig_h = 13.5 if show_detection else 11
    fig = plt.figure(figsize=(18, fig_h))
    outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.60, wspace=0.18)

    cond_colors = {"mono": "#E15759", "poe": "#F28E2B"}
    cond_labels = {"mono": "Mono", "poe": "PoE"}
    # Detection bar hatching colours (same hue family, hatched to distinguish)
    det_c1_color = "#2ca02c"   # green — matches c1 tick label colour
    det_c2_color = "#1f77b4"   # blue  — matches c2 tick label colour

    C1_COLOR = "#2ca02c"
    C2_COLOR = "#1f77b4"
    PROBE_CONCEPT = {
        "a_present": "c1", "content_preserved": "c1",
        "b_present": "c2", "factor_applied": "c2",
    }

    for idx, group_key in enumerate(groups):
        row_idx, col_idx = divmod(idx, 3)

        if show_detection:
            # Three sub-rows: probe bars | detection bars | image
            inner = gridspec.GridSpecFromSubplotSpec(
                3, 1, subplot_spec=outer[row_idx, col_idx],
                height_ratios=[1.0, 0.38, 1.4], hspace=0.48,
            )
            ax_bar = fig.add_subplot(inner[0])
            ax_det = fig.add_subplot(inner[1])
            ax_img = fig.add_subplot(inner[2])
        else:
            inner = gridspec.GridSpecFromSubplotSpec(
                2, 1, subplot_spec=outer[row_idx, col_idx],
                height_ratios=[1, 1.4], hspace=0.42,
            )
            ax_bar = fig.add_subplot(inner[0])
            ax_det = None
            ax_img = fig.add_subplot(inner[1])

        slug = _REP_PAIR_SLUGS[group_key]
        group_color = GROUP_COLOR_BY_KEY.get(group_key, "#888888")
        probes_to_show = FACTORIZED_PROBES if group_key == "group2_factorization" else UNIFIED_PROBES
        scores_by_cond = _load_rep_probe_scores(probe_df, group_key, seed)

        # --- Probe bar chart ---
        x = np.arange(len(probes_to_show))
        width = 0.32
        for ci, cond in enumerate(["mono", "poe"]):
            vals = [scores_by_cond.get(cond, {}).get(p, float("nan")) for p in probes_to_show]
            offset = (ci - 0.5) * width
            ax_bar.bar(x + offset, vals, width=width,
                       color=cond_colors[cond], alpha=0.85,
                       label=cond_labels[cond] if idx == 0 else "_nolegend_")

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([PROBE_SHORT.get(p, p) for p in probes_to_show],
                                fontsize=6.5, linespacing=1.2)
        ax_bar.tick_params(axis="x", pad=6)
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_yticks([0, 0.5, 1.0])
        ax_bar.tick_params(axis="y", labelsize=7)

        for tick_label, probe in zip(ax_bar.get_xticklabels(), probes_to_show):
            concept = PROBE_CONCEPT.get(probe)
            if concept == "c1":
                tick_label.set_color(C1_COLOR)
            elif concept == "c2":
                tick_label.set_color(C2_COLOR)

        # Multi-colour title: "Gn: {c1} + {c2} · seed N"
        g_num = GROUP_ORDER.index(group_key) + 1
        c1_label = slug.split("__x__")[0].replace("_", " ")
        c2_label = slug.split("__x__")[1].replace("_", " ")
        title_y = 1.08
        prefix = f"G{g_num}: "
        sep = "  +  "
        t0 = ax_bar.text(0.0, title_y, prefix, transform=ax_bar.transAxes,
                         fontsize=7, fontweight="bold", color="black",
                         ha="left", va="bottom", clip_on=False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bb0 = t0.get_window_extent(renderer=renderer)
        bb0_ax = ax_bar.transAxes.inverted().transform(bb0)
        x1 = bb0_ax[1, 0]
        t1 = ax_bar.text(x1, title_y, c1_label, transform=ax_bar.transAxes,
                         fontsize=7, fontweight="bold", color=C1_COLOR,
                         ha="left", va="bottom", clip_on=False)
        fig.canvas.draw()
        bb1 = t1.get_window_extent(renderer=renderer)
        bb1_ax = ax_bar.transAxes.inverted().transform(bb1)
        x2 = bb1_ax[1, 0]
        t2 = ax_bar.text(x2, title_y, sep, transform=ax_bar.transAxes,
                         fontsize=7, fontweight="bold", color="black",
                         ha="left", va="bottom", clip_on=False)
        fig.canvas.draw()
        bb2 = t2.get_window_extent(renderer=renderer)
        bb2_ax = ax_bar.transAxes.inverted().transform(bb2)
        x3 = bb2_ax[1, 0]
        ax_bar.text(x3, title_y, c2_label, transform=ax_bar.transAxes,
                    fontsize=7, fontweight="bold", color=C2_COLOR,
                    ha="left", va="bottom", clip_on=False)

        hide_top_right(ax_bar)

        # --- OWL-ViT detection sub-panel (optional) ---
        if show_detection and ax_det is not None:
            sub = det_df[
                (det_df.get("pair_slug", pd.Series(dtype=str)) == slug) &
                (det_df.get("seed", pd.Series(dtype=int)) == seed)
            ] if not det_df.empty else pd.DataFrame()

            is_style = (
                bool(sub["is_style_concept"].iloc[0])
                if not sub.empty and "is_style_concept" in sub.columns
                else False
            )

            if is_style:
                # G2: c2 is a style — can't detect it spatially
                ax_det.text(
                    0.5, 0.5,
                    "OWL-ViT N/A\n(style concept)",
                    ha="center", va="center",
                    fontsize=6, color="#999999",
                    transform=ax_det.transAxes,
                )
                ax_det.set_xticks([])
                ax_det.set_yticks([])
                for sp in ax_det.spines.values():
                    sp.set_visible(False)
            else:
                det_x = np.array([0.0, 1.0])  # Mono=0, PoE=1
                det_width = 0.18
                c1_vals, c2_vals = [], []
                for cond in ["mono", "poe"]:
                    row = sub[sub["condition"] == cond] if not sub.empty else pd.DataFrame()
                    c1_s = float(row["c1_score"].iloc[0]) if not row.empty and "c1_score" in row.columns else float("nan")
                    c2_s = float(row["c2_score"].iloc[0]) if not row.empty and "c2_score" in row.columns else float("nan")
                    c1_vals.append(c1_s)
                    c2_vals.append(c2_s)

                ax_det.bar(det_x - det_width * 0.6, c1_vals, width=det_width,
                           color=det_c1_color, alpha=0.55, hatch="///",
                           edgecolor=det_c1_color, linewidth=0.5,
                           label="c1 detect" if idx == 0 else "_nolegend_")
                ax_det.bar(det_x + det_width * 0.6, c2_vals, width=det_width,
                           color=det_c2_color, alpha=0.55, hatch="///",
                           edgecolor=det_c2_color, linewidth=0.5,
                           label="c2 detect" if idx == 0 else "_nolegend_")

                ax_det.set_xticks(det_x)
                ax_det.set_xticklabels(["Mono", "PoE"], fontsize=6)
                ax_det.set_ylim(0, 1.05)
                ax_det.set_yticks([0, 0.5, 1.0])
                ax_det.tick_params(axis="y", labelsize=5.5)
                ax_det.set_ylabel("OWL-ViT\npresence", fontsize=5.5, style="italic", labelpad=2)
                hide_top_right(ax_det)

        # --- Decoded images (mono | PoE side by side) ---
        pair_dir = _DATA_ROOT / f"seed_{seed}" / group_key / slug
        mono_path = pair_dir / "monolithic.png"
        poe_path = pair_dir / "poe.png"

        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_edgecolor(group_color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

        if mono_path.exists() and poe_path.exists():
            mono_img = PILImage.open(mono_path)
            poe_img = PILImage.open(poe_path)
            w, h = mono_img.size
            combined = PILImage.new("RGB", (w * 2, h), (255, 255, 255))
            combined.paste(mono_img, (0, 0))
            combined.paste(poe_img, (w, 0))
            ax_img.imshow(np.array(combined))
            ax_img.set_title("Mono  |  PoE", fontsize=7, pad=4, color="#444444")
        else:
            ax_img.text(0.5, 0.5, "Image not found", ha="center", va="center",
                        fontsize=8, transform=ax_img.transAxes, color="#999999")

    # Global legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=cond_colors["mono"], alpha=0.85, label="Mono"),
        plt.Rectangle((0, 0), 1, 1, color=cond_colors["poe"], alpha=0.85, label="PoE"),
    ]
    if show_detection:
        handles += [
            mpatches.Patch(facecolor=det_c1_color, alpha=0.55, hatch="///",
                           edgecolor=det_c1_color, label="OWL-ViT c1 presence"),
            mpatches.Patch(facecolor=det_c2_color, alpha=0.55, hatch="///",
                           edgecolor=det_c2_color, label="OWL-ViT c2 presence"),
        ]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(handles), fontsize=9,
               bbox_to_anchor=(0.5, -0.01), framealpha=0.9)

    scorer_label = "VLM" if scorer == "vlm" else "BLIP-VQA"
    det_suffix = " + OWL-ViT detection" if show_detection else ""
    fig.suptitle(
        f"{scorer_label} Probe Scores for Representative Pairs (seed {seed}){det_suffix}\n"
        "Top: per-probe effective scores for Mono and PoE · Bottom: decoded images",
        fontsize=11, fontweight="bold", y=1.01,
    )

    out_fname = f"plot_representative_pair_probes{'_vlm' if scorer == 'vlm' else ''}.png"
    save_fig(fig, out_dir / out_fname)
    print(f"  → {out_dir / out_fname}")


# ---------------------------------------------------------------------------
# Semantic basin analysis figures (variance asymmetry + cluster entropy)
# ---------------------------------------------------------------------------

def _load_semantic_variance(data_dir) -> pd.DataFrame | None:
    if data_dir is None:
        return None
    path = Path(data_dir) / "metrics" / "semantic_variance.json"
    if not path.exists():
        return None
    records = json.loads(path.read_text())
    if not records:
        return None
    return pd.DataFrame(records)


def _load_basin_entropy(data_dir) -> pd.DataFrame | None:
    if data_dir is None:
        return None
    path = Path(data_dir) / "metrics" / "basin_entropy.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if not records:
        return None
    return pd.DataFrame(records)


def _basin_group_summary(data_dir) -> pd.DataFrame:
    """Return group-level summary of variance_ratio, trace_cov_ratio, and entropy metrics."""
    var_df = _load_semantic_variance(data_dir)
    ent_df = _load_basin_entropy(data_dir)

    rows = []
    for gkey in GROUP_ORDER:
        row = {"taxonomy_group_key": gkey}

        if var_df is not None and "taxonomy_group_key" in var_df.columns:
            g = var_df[var_df["taxonomy_group_key"] == gkey]
            # Exclude ambiguous pairs from variance ratio averages
            if "ambiguous_pair" in g.columns:
                g_clean = g[~g["ambiguous_pair"].fillna(False)]
            else:
                g_clean = g
            ratios = g_clean["variance_ratio"].dropna()
            row["variance_ratio_mean"] = float(ratios.mean()) if len(ratios) else float("nan")
            row["variance_ratio_sem"] = float(ratios.sem()) if len(ratios) > 1 else 0.0
            # Full-space trace covariance ratio (present when embeddings were supplied)
            if "trace_cov_ratio" in g_clean.columns:
                trace_ratios = g_clean["trace_cov_ratio"].dropna()
                row["trace_cov_ratio_mean"] = float(trace_ratios.mean()) if len(trace_ratios) else float("nan")
                row["trace_cov_ratio_sem"] = float(trace_ratios.sem()) if len(trace_ratios) > 1 else 0.0
            # Count of ambiguous pairs per group (diagnostic)
            if "ambiguous_pair" in g.columns:
                row["n_ambiguous"] = int(g["ambiguous_pair"].sum())

        if ent_df is not None and "taxonomy_group_key" in ent_df.columns:
            g = ent_df[ent_df["taxonomy_group_key"] == gkey]
            deltas = g["entropy_delta"].dropna()
            overlaps = g["cluster_overlap"].dropna()
            row["entropy_delta_mean"] = float(deltas.mean()) if len(deltas) else float("nan")
            row["entropy_delta_sem"] = float(deltas.sem()) if len(deltas) > 1 else 0.0
            row["cluster_overlap_mean"] = float(overlaps.mean()) if len(overlaps) else float("nan")
            # wrong_basin_rate (local mode only)
            if "wrong_basin_rate" in g.columns:
                wbr = g["wrong_basin_rate"].dropna()
                row["wrong_basin_rate_mean"] = float(wbr.mean()) if len(wbr) else float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


def plot_variance_basin_groupwise(df_term, df_traj, out_dir, data_dir=None, **kw):
    """Two-panel semantic basin analysis figure.

    Left panel:  Variance asymmetry ratio (Var_CLIP(PoE) / Var_CLIP(mono)) per group.
                 Ratio > 1 means PoE is more semantically unstable across seeds.
                 Rises with interaction-field magnitude g_{12,t}.

    Right panel: Basin entropy delta (H(PoE) - H(mono)) per group.
                 Positive delta = PoE assigns different semantic clusters across seeds.
                 The secondary line shows cluster overlap (fraction of seeds where
                 mono and PoE land in the same cluster; lower = more divergent).
    """
    out_dir = Path(out_dir)
    summary = _basin_group_summary(data_dir)

    has_variance = "variance_ratio_mean" in summary.columns and summary["variance_ratio_mean"].notna().any()
    has_entropy = "entropy_delta_mean" in summary.columns and summary["entropy_delta_mean"].notna().any()

    if not has_variance and not has_entropy:
        print("plot_variance_basin_groupwise: no semantic_variance.json or basin_entropy.json found — skipping")
        return

    groups = [(key, GROUP_LABEL_BY_KEY.get(key, key)) for key in GROUP_ORDER]
    short_labels = [f"G{i+1}" for i in range(len(groups))]
    group_keys = [g[0] for g in groups]
    group_colors = [GROUP_COLOR_BY_KEY.get(gk, "#888888") for gk in group_keys]
    x = np.arange(len(groups))

    fig, (ax_var, ax_ent) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.subplots_adjust(wspace=0.38)

    # --- Left panel: variance asymmetry ratio (scalar proxy + trace overlay) ---
    if has_variance:
        idx_df = summary.set_index("taxonomy_group_key").reindex(group_keys)
        means = idx_df["variance_ratio_mean"].fillna(0).tolist()
        errs = idx_df["variance_ratio_sem"].fillna(0).tolist()
        ax_var.bar(x, means, yerr=errs, color=group_colors, edgecolor="white",
                   linewidth=0.8, capsize=3, width=0.55, error_kw={"elinewidth": 1.2},
                   label="Var ratio (scalar proxy, ambiguous pairs excluded)")
        for xi, val in zip(x, means):
            if np.isfinite(val) and val > 0:
                ax_var.text(xi, val + max(errs) + 0.02, f"{val:.2f}",
                            ha="center", va="bottom", fontsize=8)
        ax_var.axhline(1.0, color="#444444", linewidth=1.0, linestyle="--",
                       alpha=0.6, label="Ratio = 1 (equal stability)")
        # Overlay trace-of-covariance ratio when available
        if "trace_cov_ratio_mean" in idx_df.columns and idx_df["trace_cov_ratio_mean"].notna().any():
            trace_means = idx_df["trace_cov_ratio_mean"].tolist()
            ax_var_r = ax_var.twinx()
            ax_var_r.plot(x, trace_means, color="#59A14F", marker="s", linewidth=1.5,
                          markersize=5, linestyle="--", label="Var ratio (768-dim trace)")
            ax_var_r.set_ylabel("Trace-covariance ratio (full CLIP space)", fontsize=7.5,
                                color="#59A14F")
            ax_var_r.tick_params(axis="y", labelcolor="#59A14F")
            ax_var_r.legend(fontsize=7.5, framealpha=0.7, loc="upper right")
        ax_var.legend(fontsize=8, framealpha=0.7, loc="upper left")
    else:
        ax_var.text(0.5, 0.5, "semantic_variance.json not found",
                    ha="center", va="center", transform=ax_var.transAxes, fontsize=10)

    ax_var.set_xticks(x)
    ax_var.set_xticklabels(short_labels, fontsize=10)
    ax_var.set_ylabel("Var(PoE coverage) / Var(Mono coverage)", fontsize=9)
    ax_var.set_title(
        "Semantic Variance Asymmetry\n(higher = PoE more metastable → larger g_{12,t})",
        fontsize=10, fontweight="bold",
    )
    ax_var.set_ylim(bottom=0)
    hide_top_right(ax_var)

    # --- Right panel: entropy delta + cluster overlap + wrong-basin rate ---
    if has_entropy:
        idx_ent = summary.set_index("taxonomy_group_key").reindex(group_keys)
        e_means = idx_ent["entropy_delta_mean"].fillna(0).tolist()
        e_errs = idx_ent["entropy_delta_sem"].fillna(0).tolist()
        ax_ent.bar(x, e_means, yerr=e_errs, color=group_colors, edgecolor="white",
                   linewidth=0.8, capsize=3, width=0.55, error_kw={"elinewidth": 1.2},
                   label="Entropy delta H(PoE) − H(Mono)")
        ax_ent.axhline(0.0, color="#444444", linewidth=1.0, linestyle="--", alpha=0.6)

        # Secondary axis: cluster overlap and/or wrong-basin rate
        has_overlap = "cluster_overlap_mean" in idx_ent.columns
        has_wbr = "wrong_basin_rate_mean" in idx_ent.columns and idx_ent["wrong_basin_rate_mean"].notna().any()

        if has_overlap or has_wbr:
            ax2 = ax_ent.twinx()
            ax2.set_ylim(0, 1.05)
            ax2.set_ylabel("Fraction (0–1)", fontsize=8, color="#555555")
            ax2.tick_params(axis="y", labelcolor="#555555")
            if has_overlap:
                overlaps = idx_ent["cluster_overlap_mean"].tolist()
                ax2.plot(x, overlaps, color="#4E79A7", marker="o", linewidth=1.5,
                         markersize=5, label="Basin overlap (mono∩PoE)")
            if has_wbr:
                wbr = idx_ent["wrong_basin_rate_mean"].tolist()
                ax2.plot(x, wbr, color="#E15759", marker="^", linewidth=1.5,
                         markersize=5, linestyle=":", label="Wrong-basin rate (PoE)")
            ax2.legend(fontsize=8, framealpha=0.7, loc="upper right")

        ax_ent.legend(fontsize=8, framealpha=0.7, loc="upper left")
    else:
        ax_ent.text(0.5, 0.5, "basin_entropy.json not found",
                    ha="center", va="center", transform=ax_ent.transAxes, fontsize=10)

    ax_ent.set_xticks(x)
    ax_ent.set_xticklabels(short_labels, fontsize=10)
    ax_ent.set_ylabel("Basin entropy delta  H(PoE) − H(Mono)", fontsize=9)
    ax_ent.set_title(
        "Semantic Basin Entropy by Group\n(positive = PoE spreads across multiple basins → metastability)",
        fontsize=10, fontweight="bold",
    )
    hide_top_right(ax_ent)

    # Shared group legend
    legend_handles = [
        Patch(facecolor=GROUP_COLOR_BY_KEY.get(gk, "#888"), label=f"G{i+1}: {gl.split(' - ', 1)[-1]}")
        for i, (gk, gl) in enumerate(groups)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.08), framealpha=0.85)

    fig.suptitle(
        "Semantic Basin Analysis: PoE Metastability by Taxonomy Group\n"
        "Both metrics rise with interaction-field magnitude  g_{12,t}",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, out_dir / "plot_variance_basin_groupwise.png")
