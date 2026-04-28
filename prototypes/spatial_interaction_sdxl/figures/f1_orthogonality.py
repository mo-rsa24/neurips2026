"""F1 — Embedding orthogonality across the taxonomy.

Reads ``metrics/d1_rho.json``. Plots:

- One bar per group per metric (pooled, seq_mean, seq_frob).
- Error bars are 95% bootstrap CIs from D1 summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import (
    GROUP_COLORS,
    GROUP_ORDER,
    save_fig,
    short_label,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 — Orthogonality bars")
    parser.add_argument("--rho-json", required=True, help="Path to metrics/d1_rho.json")
    parser.add_argument("--summary-json", required=True, help="Path to metrics/d1_rho_summary.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = read_json(args.summary_json)["by_group"]

    import matplotlib.pyplot as plt

    metrics = ["rho_pooled", "rho_seq_mean", "rho_seq_frob"]
    metric_labels = ["pooled (1280-d)", "seq-mean (2048-d)", "seq-Frobenius"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, metric, ml in zip(axes, metrics, metric_labels):
        xs = np.arange(len(GROUP_ORDER))
        means, lows, highs, colors = [], [], [], []
        for g in GROUP_ORDER:
            entry = summary.get(g, {})
            mean = entry.get(f"{metric}_mean", float("nan"))
            lo = entry.get(f"{metric}_ci_lo", mean)
            hi = entry.get(f"{metric}_ci_hi", mean)
            means.append(mean)
            lows.append(mean - lo)
            highs.append(hi - mean)
            colors.append(GROUP_COLORS.get(g, "gray"))
        bars = ax.bar(xs, means, yerr=[lows, highs], color=colors, capsize=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([short_label(g) for g in GROUP_ORDER], rotation=0)
        ax.set_title(ml)
        ax.set_ylim(0.0, 1.0)
        ax.axhline(0.5, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
    axes[0].set_ylabel(r"$\rho = \|d_J^\perp\| / \|d_J\|$")
    fig.suptitle("F1 — Embedding orthogonality across the taxonomy")
    save_fig(fig, Path(args.output))
    print(f"F1 — wrote {args.output}")


if __name__ == "__main__":
    main()
