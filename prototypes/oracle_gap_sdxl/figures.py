from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .export import ensure_dir, save_array, save_tensor_png


def _normalize(series: np.ndarray) -> np.ndarray:
    if series.size == 0:
        return series
    mx = float(series.max())
    if mx <= 1e-12:
        return np.zeros_like(series)
    return series / mx


def save_pair_artifacts(
    *,
    pair_output_dir: Path,
    pair_slug: str,
    peak_step: int,
    poe_image_tensor,
    joint_image_tensor,
    peak_heatmap: np.ndarray,
    save_raw_arrays: bool,
    poe_trajectory: np.ndarray,
    joint_trajectory: np.ndarray,
) -> dict[str, str]:
    ensure_dir(pair_output_dir)
    poe_img_path = pair_output_dir / "poe_endpoint.png"
    joint_img_path = pair_output_dir / "oracle_endpoint.png"
    peak_timeline_path = pair_output_dir / "oracle_gap_peak_step.png"
    heatmap_path = pair_output_dir / "oracle_gap_heatmap_peak.png"
    raw_path = pair_output_dir / "oracle_gap_heatmap_peak.npy"
    traj_poe_path = pair_output_dir / "trajectory_poe.npy"
    traj_joint_path = pair_output_dir / "trajectory_oracle.npy"

    save_tensor_png(poe_image_tensor, poe_img_path)
    save_tensor_png(joint_image_tensor, joint_img_path)
    save_array(traj_poe_path, poe_trajectory)
    save_array(traj_joint_path, joint_trajectory)
    if save_raw_arrays:
        save_array(raw_path, peak_heatmap.astype(np.float32))

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.axvline(peak_step, color="crimson", linewidth=2)
    ax.set_title(f"{pair_slug}: peak oracle-gap step = {peak_step}")
    ax.set_xlabel("Step")
    ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(peak_timeline_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(peak_heatmap, cmap="magma")
    ax.set_title(f"{pair_slug}: peak oracle-gap heatmap")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(heatmap_path, dpi=180)
    plt.close(fig)

    return {
        "poe_endpoint": str(poe_img_path),
        "oracle_endpoint": str(joint_img_path),
        "oracle_gap_peak_step": str(peak_timeline_path),
        "oracle_gap_heatmap_peak": str(heatmap_path),
        "oracle_gap_heatmap_peak_npy": str(raw_path) if save_raw_arrays else "",
        "trajectory_poe": str(traj_poe_path),
        "trajectory_oracle": str(traj_joint_path),
    }


def render_oracle_gap_timeline(
    *,
    timeseries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    ensure_dir(out_path.parent)
    groups = sorted({row["taxonomy_group_key"] for row in timeseries})
    if not groups:
        return

    fig, axes = plt.subplots(len(groups), 1, figsize=(8, 3 * len(groups)), sharex=True)
    if len(groups) == 1:
        axes = [axes]

    for ax, group in zip(axes, groups):
        rows = [r for r in timeseries if r["taxonomy_group_key"] == group]
        steps = sorted({int(r["step"]) for r in rows})
        resid = []
        proxy = []
        for step in steps:
            vals_r = [float(r["oracle_residual_l2"]) for r in rows if int(r["step"]) == step]
            vals_p = [float(r["disagreement_proxy_t"]) for r in rows if int(r["step"]) == step]
            resid.append(np.mean(vals_r))
            proxy.append(np.mean(vals_p))
        resid = np.array(resid, dtype=np.float64)
        proxy = np.array(proxy, dtype=np.float64)
        ax.plot(steps, resid, color="crimson", linewidth=2, label="Oracle residual L2")
        ax2 = ax.twinx()
        ax2.plot(steps, _normalize(proxy), color="royalblue", linewidth=2, linestyle="--", label="Proxy (normalized)")
        ax.set_title(group)
        ax.set_ylabel("Oracle residual")
        ax2.set_ylabel("Proxy")
        lines = ax.get_lines() + ax2.get_lines()
        labels = [line.get_label() for line in lines]
        ax.legend(lines, labels, loc="upper left")

    axes[-1].set_xlabel("Diffusion step")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _project_to_2d(arrays: list[np.ndarray]) -> list[np.ndarray]:
    shapes = [a.shape[0] for a in arrays]
    stacked = np.concatenate([a.reshape(a.shape[0], -1) for a in arrays], axis=0).astype(np.float32)
    centered = stacked - stacked.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    proj = u[:, :2] * s[:2]
    result = []
    offset = 0
    for n in shapes:
        result.append(proj[offset : offset + n])
        offset += n
    return result


def render_trajectory_divergence(
    *,
    seed_summaries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    ensure_dir(out_path.parent)
    chosen = sorted(seed_summaries, key=lambda x: x["oracle_peak_value"], reverse=True)[:3]
    if not chosen:
        return
    fig, axes = plt.subplots(1, len(chosen), figsize=(6 * len(chosen), 5))
    if len(chosen) == 1:
        axes = [axes]

    for ax, summary in zip(axes, chosen):
        poe = np.load(summary["artifact_paths"]["trajectory_poe"])
        oracle = np.load(summary["artifact_paths"]["trajectory_oracle"])
        poe_2d, oracle_2d = _project_to_2d([poe, oracle])
        onset = int(summary["oracle_onset_step"])
        ax.plot(poe_2d[:, 0], poe_2d[:, 1], color="darkorange", linewidth=2, label="PoE")
        ax.plot(oracle_2d[:, 0], oracle_2d[:, 1], color="seagreen", linewidth=2, label="Oracle")
        onset = min(onset, poe_2d.shape[0] - 1)
        ax.scatter(poe_2d[onset, 0], poe_2d[onset, 1], color="crimson", s=50, zorder=5, label="Onset")
        ax.scatter(poe_2d[0, 0], poe_2d[0, 1], color="black", s=30, zorder=5)
        ax.set_title(summary["pair_slug"])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_heatmap_panel(
    *,
    seed_summaries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    ensure_dir(out_path.parent)
    chosen = sorted(seed_summaries, key=lambda x: x["oracle_peak_value"], reverse=True)[:3]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = np.array([axes])

    for row_axes, summary in zip(axes, chosen):
        poe = np.array(Image.open(summary["artifact_paths"]["poe_endpoint"]).convert("RGB"))
        oracle = np.array(Image.open(summary["artifact_paths"]["oracle_endpoint"]).convert("RGB"))
        heat = np.array(Image.open(summary["artifact_paths"]["oracle_gap_heatmap_peak"]).convert("RGB"))

        for ax, img, title in zip(row_axes, [poe, oracle, heat], ["PoE endpoint", "Oracle endpoint", "Peak heatmap"]):
            ax.imshow(img)
            ax.set_title(f"{summary['pair_slug']} — {title}")
            ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


from PIL import Image  # late import to keep module load order simple


def plot_groupwise_oracle_summary(oracle_records: list[dict], out_dir: Path) -> None:
    """Aggregate per-pair oracle_gap_summary records by taxonomy group and plot.

    Each record must contain at minimum:
      ``pair_slug``, ``taxonomy_group_key``, ``oracle_peak_mean``,
      ``oracle_onset_mean``, ``corr_proxy_oracle_mean``.

    Writes:
      * ``out_dir / oracle_gap_groupwise_summary.json``
      * ``out_dir / plot_oracle_gap_groupwise.png``
    """
    import json

    try:
        from scripts.taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER
    except ImportError:
        try:
            from taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER
        except ImportError:
            GROUP_ORDER = sorted({r.get("taxonomy_group_key", "") for r in oracle_records} - {""})
            GROUP_LABEL_BY_KEY = {k: k for k in GROUP_ORDER}

    ensure_dir(out_dir)

    # Build groupwise summary
    group_summaries = []
    for group_key in GROUP_ORDER:
        rows = [r for r in oracle_records if r.get("taxonomy_group_key") == group_key]
        if not rows:
            continue
        peak_vals = [float(r["oracle_peak_mean"]) for r in rows]
        onset_vals = [float(r["oracle_onset_mean"]) for r in rows]
        corr_vals = [float(r["corr_proxy_oracle_mean"]) for r in rows]
        n = len(peak_vals)
        mean_std = lambda vals: (
            sum(vals) / n,
            float((sum((x - sum(vals) / n) ** 2 for x in vals) / max(1, n - 1)) ** 0.5) if n > 1 else 0.0,
        )
        peak_mean, peak_std = mean_std(peak_vals)
        onset_mean, onset_std = mean_std(onset_vals)
        corr_mean, corr_std = mean_std(corr_vals)
        group_summaries.append(
            {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": GROUP_LABEL_BY_KEY.get(group_key, group_key),
                "n_pairs": len({r.get("pair_slug") for r in rows}),
                "oracle_peak_mean": peak_mean,
                "oracle_peak_std": peak_std,
                "oracle_onset_mean": onset_mean,
                "oracle_onset_std": onset_std,
                "corr_proxy_oracle_mean": corr_mean,
                "corr_proxy_oracle_std": corr_std,
            }
        )

    payload = {
        "n_records": len(oracle_records),
        "n_groups": len(group_summaries),
        "group_summaries": group_summaries,
    }
    (out_dir / "oracle_gap_groupwise_summary.json").write_text(json.dumps(payload, indent=2))

    if not group_summaries:
        return

    labels = [g["taxonomy_group_label"] for g in group_summaries]
    x = np.arange(len(group_summaries))

    panels = [
        ("oracle_peak_mean", "oracle_peak_std", "Oracle residual peak", "#D7191C"),
        ("oracle_onset_mean", "oracle_onset_std", "Oracle onset step", "#F28E2B"),
        ("corr_proxy_oracle_mean", "corr_proxy_oracle_std", "Proxy-oracle correlation", "#4E79A7"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharex=True)
    for ax, (mean_col, std_col, title, color) in zip(axes, panels):
        means = [g[mean_col] for g in group_summaries]
        stds = [g[std_col] for g in group_summaries]
        ax.bar(x, means, yerr=stds, color=color, alpha=0.86, capsize=4)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.24)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Oracle-vs-PoE diagnostics by taxonomy group", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "plot_oracle_gap_groupwise.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
