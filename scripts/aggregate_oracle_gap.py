#!/usr/bin/env python3
"""Aggregate oracle-vs-PoE diagnostics across taxonomy groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER
except ImportError:
    from scripts.taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate oracle gap summaries across taxonomy groups.")
    parser.add_argument(
        "--input-root",
        required=True,
        help="Directory containing one or more oracle_gap_summary.json files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for oracle_gap_groupwise_summary.json and plot_oracle_gap_groupwise.png.",
    )
    return parser.parse_args()


def _discover_summary_paths(root: Path) -> list[Path]:
    direct = root / "oracle_gap_summary.json"
    if direct.exists():
        return [direct]
    return sorted(root.glob("**/oracle_gap_summary.json"))


def _load_pair_rows(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        payload = json.loads(path.read_text())
        for row in payload.get("pair_summaries", []):
            rows.append(
                {
                    **row,
                    "source_path": str(path),
                }
            )
    return pd.DataFrame(rows)


def _build_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_key in GROUP_ORDER:
        sub = df[df["taxonomy_group_key"] == group_key]
        if sub.empty:
            continue
        rows.append(
            {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": GROUP_LABEL_BY_KEY.get(group_key, group_key),
                "n_pairs": int(sub["pair_slug"].nunique()),
                "oracle_peak_mean": float(sub["oracle_peak_mean"].mean()),
                "oracle_peak_std": float(sub["oracle_peak_mean"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "oracle_onset_mean": float(sub["oracle_onset_mean"].mean()),
                "oracle_onset_std": float(sub["oracle_onset_mean"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "corr_proxy_oracle_mean": float(sub["corr_proxy_oracle_mean"].mean()),
                "corr_proxy_oracle_std": float(sub["corr_proxy_oracle_mean"].std(ddof=1)) if len(sub) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _plot_groupwise(df_group: pd.DataFrame, out_path: Path) -> None:
    if df_group.empty:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.axis("off")
        ax.set_title("Oracle-vs-PoE groupwise summary", fontsize=12, fontweight="bold")
        ax.text(0.5, 0.5, "No grouped oracle summaries were found.", ha="center", va="center", fontsize=10, transform=ax.transAxes)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return

    x = np.arange(len(df_group))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharex=True)
    panels = [
        ("oracle_peak_mean", "oracle_peak_std", "Oracle residual peak"),
        ("oracle_onset_mean", "oracle_onset_std", "Oracle onset step"),
        ("corr_proxy_oracle_mean", "corr_proxy_oracle_std", "Proxy-oracle correlation"),
    ]
    colors = ["#D7191C", "#F28E2B", "#4E79A7"]

    for ax, (mean_col, std_col, title), color in zip(axes, panels, colors):
        ax.bar(x, df_group[mean_col], yerr=df_group[std_col], color=color, alpha=0.86, capsize=4)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(df_group["taxonomy_group_label"], rotation=20, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.24)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Oracle-vs-PoE diagnostics by taxonomy group", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_paths = _discover_summary_paths(input_root)
    if not summary_paths:
        raise SystemExit(f"No oracle_gap_summary.json files found under {input_root}")

    pair_df = _load_pair_rows(summary_paths)
    group_df = _build_group_summary(pair_df)
    payload = {
        "input_root": str(input_root),
        "n_summary_files": len(summary_paths),
        "n_pair_rows": int(len(pair_df)),
        "group_summaries": group_df.to_dict(orient="records"),
        "source_paths": [str(path) for path in summary_paths],
    }
    (output_dir / "oracle_gap_groupwise_summary.json").write_text(json.dumps(payload, indent=2))
    _plot_groupwise(group_df, output_dir / "plot_oracle_gap_groupwise.png")
    print(f"Wrote oracle gap summaries to {output_dir}")


if __name__ == "__main__":
    main()
