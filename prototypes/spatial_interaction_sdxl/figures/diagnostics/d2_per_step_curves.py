"""D2 per-step recovery curves.

Reads ``metrics/d2_recovery_per_step.json``. For each (group, arch),
plots the median (and IQR shading) of ``recovery`` and ``cos_synth_oracle``
as functions of timestep across the saved snapshots.

Useful for distinguishing "synthesizer recovers early-step layout but
late-step detail is lost" vs the reverse.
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
    parser = argparse.ArgumentParser(description="D2 per-step recovery curves")
    parser.add_argument("--per-step-json", required=True, help="metrics/d2_recovery_per_step.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="recovery", choices=["recovery", "cos_synth_oracle", "proj_fraction"])
    parser.add_argument("--arch", default=None, help="Filter to a specific synthesizer arch (default: residual_mlp).")
    args = parser.parse_args()

    records = read_json(args.per_step_json)["records"]
    arch = args.arch or "residual_mlp"
    records = [r for r in records if r["arch"] == arch]
    if not records:
        raise RuntimeError(f"No records found for arch={arch}.")

    # group -> step -> [values]
    by_group_step: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_group_step[r["taxonomy_group_key"]][int(r["step_index"])].append(float(r[args.metric]))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for key in GROUP_ORDER:
        if key not in by_group_step:
            continue
        steps_sorted = sorted(by_group_step[key].keys())
        med = np.array([np.median(by_group_step[key][s]) for s in steps_sorted])
        p25 = np.array([np.quantile(by_group_step[key][s], 0.25) for s in steps_sorted])
        p75 = np.array([np.quantile(by_group_step[key][s], 0.75) for s in steps_sorted])
        color = GROUP_COLORS.get(key, "gray")
        ax.plot(steps_sorted, med, color=color, label=short_label(key), linewidth=2)
        ax.fill_between(steps_sorted, p25, p75, color=color, alpha=0.18)

    ax.set_xlabel("step index")
    ax.set_ylabel(args.metric)
    ax.set_title(f"D2 per-step {args.metric} ({arch}) — median + IQR")
    ax.axhline(0.0, color="black", linewidth=0.5, alpha=0.5)
    ax.legend(loc="best", fontsize=9, ncol=3)
    save_fig(fig, Path(args.output))
    print(f"[d2_per_step_curves] wrote {args.output}")


if __name__ == "__main__":
    main()
