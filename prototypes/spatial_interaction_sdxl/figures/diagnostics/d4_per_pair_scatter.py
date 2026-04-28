"""D4 per-pair decomposition scatter.

Reads ``metrics/d4_split.json``. Aggregates over snapshots and seeds to
produce one (alpha_M2, alpha_spatial) point per pair_slug, colored by group.
The summary F4 figure averages across pairs; this scatter exposes outliers
that drive the decision gate (e.g. one cat × dog pair behaving very
differently from the G6 mean).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    parser = argparse.ArgumentParser(description="D4 per-pair decomposition scatter")
    parser.add_argument("--split-json", required=True, help="metrics/d4_split.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    records = read_json(args.split_json)["records"]
    if not records:
        raise RuntimeError("Empty D4 split JSON.")

    by_pair: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pair_group: dict[str, str] = {}
    for r in records:
        key = str(r["pair_slug"])
        by_pair[key]["alpha_m2"].append(float(r["alpha_m2"]))
        by_pair[key]["alpha_spatial"].append(float(r["alpha_spatial"]))
        pair_group[key] = str(r["taxonomy_group_key"])

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    handles_seen: set[str] = set()
    for slug, vals in by_pair.items():
        a = float(np.mean(vals["alpha_m2"]))
        b = float(np.mean(vals["alpha_spatial"]))
        group = pair_group[slug]
        color = GROUP_COLORS.get(group, "gray")
        label = short_label(group) if group not in handles_seen else None
        if label is not None:
            handles_seen.add(group)
        ax.scatter(a, b, color=color, s=70, edgecolors="black", linewidths=0.4, alpha=0.85, label=label)
        ax.annotate(slug.split("_x_")[0][:18], (a, b), fontsize=6, alpha=0.6)
    # Diagonal: a + b = 1 (everything explained, no orthogonal residual)
    xs = np.linspace(0, 1, 64)
    ax.plot(xs, 1.0 - xs, color="black", linewidth=0.6, linestyle="--", alpha=0.4, label=r"$\alpha_{M2} + \alpha_{spatial} = 1$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$\alpha_{M2}$ — embedding-explainable fraction")
    ax.set_ylabel(r"$\alpha_{spatial}$ — attention-explainable fraction")
    ax.set_title("D4 per-pair decomposition (mean over snapshots)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    save_fig(fig, Path(args.output))
    print(f"[d4_per_pair_scatter] wrote {args.output}")


if __name__ == "__main__":
    main()
