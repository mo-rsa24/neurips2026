"""F2 — Score recovery from synthesizer (capacity sweep).

Reads ``metrics/d2_recovery_summary.json``. Produces a per-group bar chart
of recovery medians for each architecture, with the capacity ordering on
x-axis.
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
    parser = argparse.ArgumentParser(description="F2 — Score recovery curve")
    parser.add_argument("--summary-json", required=True, help="metrics/d2_recovery_summary.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="recovery_median", choices=["recovery_median", "cos_median", "proj_median"])
    args = parser.parse_args()

    summary = read_json(args.summary_json)
    archs = list(summary.keys())
    if not archs:
        raise RuntimeError("Empty D2 summary; nothing to plot.")

    capacity_order = ["linear", "residual_mlp", "gated_attn"]
    archs_ordered = [a for a in capacity_order if a in archs] + [a for a in archs if a not in capacity_order]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.12
    xs_base = np.arange(len(archs_ordered))
    for i, group in enumerate(GROUP_ORDER):
        ys = []
        for a in archs_ordered:
            entry = summary.get(a, {}).get(group, {})
            ys.append(entry.get(args.metric, float("nan")))
        offset = (i - (len(GROUP_ORDER) - 1) / 2) * width
        ax.bar(xs_base + offset, ys, width=width, label=short_label(group), color=GROUP_COLORS.get(group, "gray"))
    ax.set_xticks(xs_base)
    ax.set_xticklabels(archs_ordered)
    ax.set_xlabel("Synthesizer architecture (low → high capacity)")
    ax.set_ylabel(args.metric)
    ax.set_title("F2 — Score recovery from embedding synthesizer (D2)")
    ax.axhline(0.0, color="black", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    save_fig(fig, Path(args.output))
    print(f"F2 — wrote {args.output}")


if __name__ == "__main__":
    main()
