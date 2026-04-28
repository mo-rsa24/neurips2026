"""F6 — M3 (AD-PoE) success + attention-overlap reduction.

Two panels:
- Left: per-group joint_correctness_score for {poe, m3}.
- Right: per-pair attention-overlap before/after under M3, aggregated by group.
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
    parser = argparse.ArgumentParser(description="F6 — AD-PoE success + overlap reduction")
    parser.add_argument("--aggregated-json", required=True, help="aggregated_method_scores.json")
    parser.add_argument("--m3-run-manifest", required=True, help="$RUN/m3/run_manifest.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = read_json(args.aggregated_json)["summary"]
    m3_records = read_json(args.m3_run_manifest)["records"]

    # per-group overlap before/after
    by_group: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_group_names: dict[str, str] = {}
    for r in m3_records:
        before = r.get("mean_overlap_before")
        after = r.get("mean_overlap_after")
        group = r.get("taxonomy_group_key", "unknown")
        if before is None or after is None:
            continue
        if np.isnan(before) or np.isnan(after):
            continue
        by_group[group].append((float(before), float(after)))
        by_group_names[group] = short_label(group)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Left: PoE vs M3 score by group
    ax = axes[0]
    width = 0.35
    xs = np.arange(len(GROUP_ORDER))
    for i, method in enumerate(["poe", "m3"]):
        means = [data.get(method, {}).get(g, {}).get("mean", float("nan")) for g in GROUP_ORDER]
        ax.bar(xs + (i - 0.5) * width, means, width=width, label=method)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_label(g) for g in GROUP_ORDER])
    ax.set_ylim(0.0, 1.0)
    ax.set_title("F6a — Joint correctness: PoE vs M3 (AD-PoE)")
    ax.set_ylabel("joint_correctness_score")
    ax.legend(loc="upper right")

    # Right: overlap reduction per group
    ax = axes[1]
    for i, group in enumerate(GROUP_ORDER):
        pts = by_group.get(group, [])
        if not pts:
            continue
        before = np.mean([p[0] for p in pts])
        after = np.mean([p[1] for p in pts])
        ax.plot([0, 1], [before, after], color=GROUP_COLORS.get(group, "gray"), marker="o", label=short_label(group))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["before AD-PoE", "after AD-PoE"])
    ax.set_ylabel("mean attention overlap (active steps)")
    ax.set_title("F6b — Overlap reduction by group")
    ax.legend(loc="best", fontsize=8, ncol=2)
    save_fig(fig, Path(args.output))
    print(f"F6 — wrote {args.output}")


if __name__ == "__main__":
    main()
