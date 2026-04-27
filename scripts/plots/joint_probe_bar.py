"""
Pair-type-aware joint-probe grouped bar charts.

Produces the corrected output-level grouped bars used to complement BLIP-VQA
cue-presence diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from plots.utils import (
        GROUP_ORDER,
        GROUP_LABEL_BY_KEY,
        hide_top_right,
        save_fig,
        enrich_taxonomy_dataframe,
    )
except ImportError:
    from utils import (
        GROUP_ORDER,
        GROUP_LABEL_BY_KEY,
        hide_top_right,
        save_fig,
        enrich_taxonomy_dataframe,
    )

_COND_COLOR = {
    "c1": "#4E79A7",
    "c2": "#59A14F",
    "mono": "#E15759",
    "poe": "#F28E2B",
    "pstar_sdipc": "#E8A838",
}

_COND_LABEL = {
    "c1": "A",
    "c2": "B",
    "mono": r"A$\wedge$B",
    "poe": "PoE",
    "pstar_sdipc": r"PoE $p^\star$",
}

_BASE_CONDITIONS = ["c1", "c2", "mono", "poe"]


def condition_color_map() -> dict[str, str]:
    """Expose the canonical joint-probe/group-hybrid condition colors."""
    return dict(_COND_COLOR)


def condition_label_map() -> dict[str, str]:
    """Expose the canonical grouped-bar labels."""
    return dict(_COND_LABEL)


def load_vlm_probes(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load vlm_probe_scores.json — same return type as load_joint_probes().

    Written by eval_vlm_probes.py.  Falls back to metrics/ subdirectory like
    load_joint_probes() does.
    """
    for candidate in [
        data_dir / "metrics" / "vlm_probe_scores.json",
        data_dir / "vlm_probe_scores.json",
    ]:
        if candidate.exists():
            path = candidate
            break
    else:
        raise FileNotFoundError(
            f"vlm_probe_scores.json not found under {data_dir}.\n"
            "Run: python scripts/eval_vlm_probes.py --data-dir <run>"
        )
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        probe_df = pd.DataFrame(payload.get("probe_records", []))
        image_df = pd.DataFrame(payload.get("image_scores", []))
    else:
        probe_df = pd.DataFrame(payload)
        image_df = probe_df.copy()
    probe_df = enrich_taxonomy_dataframe(probe_df)
    image_df = enrich_taxonomy_dataframe(image_df)
    if not probe_df.empty and not image_df.empty and "probe" in probe_df.columns:
        cue_rows = probe_df[probe_df["probe"].isin(["a_present", "b_present", "content_preserved", "factor_applied"])].copy()
        if not cue_rows.empty:
            merge_keys = [key for key in ["pair_slug", "seed", "condition"] if key in cue_rows.columns and key in image_df.columns]
            if merge_keys:
                cue_pivot = (
                    cue_rows.pivot_table(
                        index=merge_keys,
                        columns="probe",
                        values="score",
                        aggfunc="mean",
                    )
                    .reset_index()
                )
                cue_pivot["score_a"] = cue_pivot.get("a_present")
                cue_pivot["score_b"] = cue_pivot.get("b_present")
                if "content_preserved" in cue_pivot.columns:
                    cue_pivot["score_a"] = cue_pivot["score_a"].fillna(cue_pivot["content_preserved"])
                if "factor_applied" in cue_pivot.columns:
                    cue_pivot["score_b"] = cue_pivot["score_b"].fillna(cue_pivot["factor_applied"])
                image_df = image_df.merge(
                    cue_pivot[merge_keys + ["score_a", "score_b"]],
                    on=merge_keys,
                    how="left",
                )
    return probe_df, image_df


def load_detection_scores(data_dir: Path) -> pd.DataFrame:
    """Load detection_scores.json written by eval_detection_probes.py.

    Returns a flat DataFrame with columns:
        pair_slug, taxonomy_group_key, pair_type, c1, c2,
        seed, condition, c1_score, c2_score, c1_box, c2_box, is_style_concept
    Returns an empty DataFrame if the file does not exist.
    """
    for candidate in [
        data_dir / "metrics" / "detection_scores.json",
        data_dir / "detection_scores.json",
    ]:
        if candidate.exists():
            path = candidate
            break
    else:
        return pd.DataFrame()

    payload = json.loads(path.read_text())
    records = payload.get("records", payload) if isinstance(payload, dict) else payload
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def load_probes(data_dir: Path, scorer: str = "blip") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unified loader: scorer='blip' → load_joint_probes, scorer='vlm' → load_vlm_probes."""
    if scorer == "vlm":
        return load_vlm_probes(data_dir)
    return load_joint_probes(data_dir)


def load_joint_probes(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate = data_dir / "metrics" / "joint_probe_scores.json"
    if candidate.exists():
        path = candidate
    else:
        path = data_dir / "joint_probe_scores.json"
    if not path.exists():
        raise FileNotFoundError(
            f"joint_probe_scores.json not found under {data_dir}.\n"
            "Run: python scripts/eval_joint_probes.py --data-dir <run>"
        )
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        probe_df = pd.DataFrame(payload.get("probe_records", []))
        image_df = pd.DataFrame(payload.get("image_scores", []))
    else:
        probe_df = pd.DataFrame(payload)
        image_df = probe_df.copy()
    probe_df = enrich_taxonomy_dataframe(probe_df)
    image_df = enrich_taxonomy_dataframe(image_df)
    if not probe_df.empty and not image_df.empty and "probe" in probe_df.columns:
        cue_rows = probe_df[probe_df["probe"].isin(["a_present", "b_present", "content_preserved", "factor_applied"])].copy()
        if not cue_rows.empty:
            merge_keys = [key for key in ["pair_slug", "seed", "condition"] if key in cue_rows.columns and key in image_df.columns]
            if merge_keys:
                cue_pivot = (
                    cue_rows.pivot_table(
                        index=merge_keys,
                        columns="probe",
                        values="score",
                        aggfunc="mean",
                    )
                    .reset_index()
                )
                cue_pivot["score_a"] = cue_pivot.get("a_present")
                cue_pivot["score_b"] = cue_pivot.get("b_present")
                if "content_preserved" in cue_pivot.columns:
                    cue_pivot["score_a"] = cue_pivot["score_a"].fillna(cue_pivot["content_preserved"])
                if "factor_applied" in cue_pivot.columns:
                    cue_pivot["score_b"] = cue_pivot["score_b"].fillna(cue_pivot["factor_applied"])
                image_df = image_df.merge(
                    cue_pivot[merge_keys + ["score_a", "score_b"]],
                    on=merge_keys,
                    how="left",
                )
    return probe_df, image_df


def plot_joint_probe_grouped_bar(
    df_scores: pd.DataFrame,
    out_dir: Path,
    pstar: bool = False,
    faceted: bool = True,
) -> None:
    conditions = list(_BASE_CONDITIONS)
    if pstar:
        conditions = conditions + ["pstar_sdipc"]

    groups = [g for g in GROUP_ORDER if g in df_scores["taxonomy_group_key"].values]
    if not groups:
        print("Warning: no recognised taxonomy groups in joint-probe data — skipping bar chart.")
        return

    n_groups = len(groups)
    if faceted:
        if n_groups <= 2:
            nrows, ncols = 1, n_groups
        elif n_groups <= 4:
            nrows, ncols = 2, 2
        else:
            nrows, ncols = int(np.ceil(n_groups / 2)), 2
    else:
        nrows, ncols = 1, max(1, n_groups)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.2 * nrows), sharey=True)
    axes_flat = np.array(axes).flatten() if n_groups > 1 else [axes]

    bar_width = 0.72
    gap = 0.28

    for ax_idx, (group_key, ax) in enumerate(zip(groups, axes_flat)):
        group_df = df_scores[df_scores["taxonomy_group_key"] == group_key]
        x_centers = np.arange(len(conditions)) * (bar_width + gap)
        for cond_idx, cond in enumerate(conditions):
            cond_df = group_df[group_df["condition"] == cond]
            if cond_df.empty:
                continue
            per_pair = cond_df.groupby("pair_slug")["joint_correctness_score"].mean()
            mean_score = float(per_pair.mean())
            sem_score = float(per_pair.sem()) if len(per_pair) > 1 else 0.0
            ax.bar(
                x_centers[cond_idx],
                mean_score,
                width=bar_width,
                color=_COND_COLOR.get(cond, "#888888"),
                alpha=0.88,
                yerr=sem_score,
                capsize=3,
                error_kw={"linewidth": 1.0, "ecolor": "#333333"},
            )

        ax.set_xticks(x_centers)
        ax.set_xticklabels([_COND_LABEL.get(c, c) for c in conditions], fontsize=9)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Joint correctness score" if ax_idx % ncols == 0 else "", fontsize=9)
        ax.set_title(GROUP_LABEL_BY_KEY.get(group_key, group_key), fontsize=10, fontweight="bold")
        hide_top_right(ax)

    for ax in axes_flat[n_groups:]:
        ax.set_visible(False)

    fig.suptitle(
        "Pair-type-aware joint-correctness probes",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    suffix = "_pstar" if pstar else ""
    out_path = out_dir / f"joint_probe_grouped_bar{suffix}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_fig(fig, out_path)


def plot_balance_grouped_bar(image_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot mean joint_coverage and dominance per group × condition.

    Requires ``score_a`` and ``score_b`` columns in *image_df*. If missing,
    the function returns silently without writing any file.
    """
    if "score_a" not in image_df.columns or "score_b" not in image_df.columns:
        return

    df = image_df.copy()
    df["joint_coverage"] = df[["score_a", "score_b"]].min(axis=1)
    df["dominance"] = (df["score_a"] - df["score_b"]).abs()

    groups = [g for g in GROUP_ORDER if g in df["taxonomy_group_key"].values]
    if not groups:
        return

    preferred_order = ["mono", "poe", "pstar_sdipc", "c1", "c2"]
    conditions = []
    if "condition" in df.columns:
        available = set(df["condition"].dropna().tolist())
        for cond in preferred_order:
            cond_sub = df[df["condition"] == cond]
            if cond in available and not cond_sub[["score_a", "score_b"]].dropna(how="any").empty:
                conditions.append(cond)
    if not conditions:
        return

    metrics = [("joint_coverage", "Joint coverage (min score)"), ("dominance", "Dominance (|A − B|)")]
    n_groups = len(groups)
    fig, axes = plt.subplots(len(metrics), n_groups, figsize=(3.8 * n_groups, 4.5 * len(metrics)), sharey="row")
    if n_groups == 1:
        axes = axes.reshape(-1, 1)

    bar_width = 0.65
    gap = 0.22
    x_centers = np.arange(len(conditions)) * (bar_width + gap)

    for row_idx, (metric_col, metric_label) in enumerate(metrics):
        for col_idx, group_key in enumerate(groups):
            ax = axes[row_idx, col_idx]
            sub = df[df["taxonomy_group_key"] == group_key]
            for cond_idx, cond in enumerate(conditions):
                cond_sub = sub[sub["condition"] == cond] if "condition" in sub.columns else sub
                if cond_sub.empty:
                    continue
                per_pair = cond_sub.groupby("pair_slug")[metric_col].mean() if "pair_slug" in cond_sub.columns else cond_sub[metric_col]
                mean_val = float(per_pair.mean())
                sem_val = float(per_pair.sem()) if len(per_pair) > 1 else 0.0
                ax.bar(
                    x_centers[cond_idx],
                    mean_val,
                    width=bar_width,
                    color=_COND_COLOR.get(cond, "#888888"),
                    alpha=0.88,
                    yerr=sem_val,
                    capsize=3,
                    error_kw={"linewidth": 1.0, "ecolor": "#333333"},
                )
            ax.set_xticks(x_centers)
            ax.set_xticklabels([_COND_LABEL.get(c, c) for c in conditions], fontsize=8.5)
            ax.set_ylim(0.0, 1.0)
            if col_idx == 0:
                ax.set_ylabel(metric_label, fontsize=9)
            if row_idx == 0:
                ax.set_title(GROUP_LABEL_BY_KEY.get(group_key, group_key), fontsize=9.5, fontweight="bold")
            hide_top_right(ax)

    fig.suptitle("Semantic balance groupwise summary: joint coverage and dominance", fontsize=11, fontweight="bold", y=1.01)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_fig(fig, out_dir / "plot_joint_balance_grouped_bar.png")


def plot_joint_probe_group_on_axis(
    ax,
    df_scores: pd.DataFrame,
    group_key: str,
    *,
    pstar: bool = False,
    show_ylabel: bool = True,
    show_title: bool = True,
    title: str | None = None,
) -> None:
    """Render a single taxonomy group's joint-probe grouped bars on a supplied axis."""
    conditions = list(_BASE_CONDITIONS)
    if pstar:
        conditions = conditions + ["pstar_sdipc"]

    group_df = df_scores[df_scores["taxonomy_group_key"] == group_key]
    if group_df.empty:
        raise ValueError(f"No joint-probe rows found for taxonomy group '{group_key}'.")

    bar_width = 0.72
    gap = 0.28
    x_centers = np.arange(len(conditions)) * (bar_width + gap)

    for cond_idx, cond in enumerate(conditions):
        cond_df = group_df[group_df["condition"] == cond]
        if cond_df.empty:
            continue
        per_pair = cond_df.groupby("pair_slug")["joint_correctness_score"].mean()
        mean_score = float(per_pair.mean())
        sem_score = float(per_pair.sem()) if len(per_pair) > 1 else 0.0
        ax.bar(
            x_centers[cond_idx],
            mean_score,
            width=bar_width,
            color=_COND_COLOR.get(cond, "#888888"),
            alpha=0.88,
            yerr=sem_score,
            capsize=3,
            error_kw={"linewidth": 1.0, "ecolor": "#333333"},
        )

    ax.set_xticks(x_centers)
    ax.set_xticklabels([_COND_LABEL.get(c, c) for c in conditions], fontsize=8.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Joint correctness score" if show_ylabel else "", fontsize=8.5)
    if show_title:
        ax.set_title(title or GROUP_LABEL_BY_KEY.get(group_key, group_key), fontsize=9.5, fontweight="bold")
    hide_top_right(ax)
