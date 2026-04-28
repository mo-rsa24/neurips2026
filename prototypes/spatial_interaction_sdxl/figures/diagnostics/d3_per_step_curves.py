"""D3 overlap-vs-timestep curves.

Reads ``metrics/d3_overlap.json`` and plots median overlap (with IQR band)
across snapshots per group, for one chosen overlap metric and resolution.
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
    parser = argparse.ArgumentParser(description="D3 per-step overlap curves")
    parser.add_argument("--overlap-json", required=True, help="metrics/d3_overlap.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="iou_soft", choices=["iou_soft", "js", "mass"])
    parser.add_argument("--res", type=int, default=16)
    args = parser.parse_args()

    records = read_json(args.overlap_json)["records"]
    records = [r for r in records if int(r.get("res", -1)) == args.res]
    if not records:
        raise RuntimeError(f"No D3 records at res={args.res}.")

    by_group_step: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_group_step[r["taxonomy_group_key"]][int(r["step_index"])].append(float(r[args.metric]))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for key in GROUP_ORDER:
        if key not in by_group_step:
            continue
        steps = sorted(by_group_step[key].keys())
        med = np.array([np.median(by_group_step[key][s]) for s in steps])
        p25 = np.array([np.quantile(by_group_step[key][s], 0.25) for s in steps])
        p75 = np.array([np.quantile(by_group_step[key][s], 0.75) for s in steps])
        color = GROUP_COLORS.get(key, "gray")
        ax.plot(steps, med, color=color, linewidth=2, label=short_label(key))
        ax.fill_between(steps, p25, p75, color=color, alpha=0.18)
    ax.set_xlabel("step index")
    ax.set_ylabel(f"branch-wise attention overlap ({args.metric})")
    ax.set_title(f"D3 overlap vs t (res={args.res}) — median + IQR")
    ax.legend(loc="best", fontsize=9, ncol=3)
    save_fig(fig, Path(args.output))
    print(f"[d3_per_step_curves] wrote {args.output}")


if __name__ == "__main__":
    main()
