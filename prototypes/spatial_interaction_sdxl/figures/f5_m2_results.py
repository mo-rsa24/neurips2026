"""F5 — M2 success rate vs PoE/mono baselines per group.

Reads ``aggregated_method_scores.json`` and plots grouped bars by group
for the labels {poe, mono, m2_replace, m2_correction}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import (
    GROUP_ORDER,
    save_fig,
    short_label,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="F5 — M2 success rate")
    parser.add_argument("--aggregated-json", required=True, help="aggregated_method_scores.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", default=["poe", "monolithic", "m2_replace", "m2_correction"])
    args = parser.parse_args()

    data = read_json(args.aggregated_json)["summary"]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.18
    xs = np.arange(len(GROUP_ORDER))
    method_colors = {
        "poe": "#666666",
        "monolithic": "#2a9d8f",
        "m2_replace": "#3a7ca5",
        "m2_correction": "#7b9bd1",
    }
    for i, method in enumerate(args.methods):
        means = []
        for g in GROUP_ORDER:
            entry = data.get(method, {}).get(g, {})
            means.append(entry.get("mean", float("nan")))
        offset = (i - (len(args.methods) - 1) / 2) * width
        ax.bar(xs + offset, means, width=width, label=method, color=method_colors.get(method, None))
    ax.set_xticks(xs)
    ax.set_xticklabels([short_label(g) for g in GROUP_ORDER])
    ax.set_ylabel("joint_correctness_score")
    ax.set_title("F5 — M2 vs baselines, per group")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0.0, 1.0)
    save_fig(fig, Path(args.output))
    print(f"F5 — wrote {args.output}")


if __name__ == "__main__":
    main()
