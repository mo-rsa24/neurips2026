"""AD-PoE step-trace visualization.

Reads ``summary_m3.json`` for one (pair, seed) cell and plots:

- ``overlap_before`` and ``overlap_after`` per active step;
- the active vs skipped vs inactive timestep mask underneath as a strip;
- the inner-iters histogram in a side panel.

This is the most direct evidence that AD-PoE is doing what it claims:
overlap should drop after each inner loop, with overlap-before > overlap-after
on the active steps and equality on skipped steps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import save_fig


def main() -> None:
    parser = argparse.ArgumentParser(description="AD-PoE step-trace")
    parser.add_argument("--summary-json", required=True, help="$RUN/m3/pairs/<pair>/seed_<n>/summary_m3.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = read_json(args.summary_json)
    step_records = summary.get("step_records", [])
    if not step_records:
        raise RuntimeError("summary_m3.json has no step_records.")

    steps = np.array([r["step_index"] for r in step_records])
    before = np.array([float(r.get("overlap_before", float("nan"))) for r in step_records])
    after = np.array([float(r.get("overlap_after", float("nan"))) for r in step_records])
    inner_iters = np.array([int(r.get("inner_iters", 0)) for r in step_records])
    skipped = np.array([bool(r.get("skipped", False)) for r in step_records])

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(2, 2, height_ratios=[5, 0.5], width_ratios=[3, 1], hspace=0.05, wspace=0.2)
    ax_main = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(gs[1, 0], sharex=ax_main)
    ax_hist = fig.add_subplot(gs[:, 1])

    ax_main.plot(steps, before, "o-", label="overlap before", color="#d7191c", markersize=4)
    ax_main.plot(steps, after, "o-", label="overlap after", color="#3a7ca5", markersize=4)
    ax_main.set_ylabel("attention overlap")
    pair = summary.get("pair", ["A", "B"])
    ax_main.set_title(
        f"AD-PoE step trace — {summary.get('pair_slug', 'pair')} seed={summary.get('seed', '?')}"
        f"  ({pair[0]} × {pair[1]})"
    )
    ax_main.legend(loc="best", fontsize=9)
    ax_main.grid(True, alpha=0.3)

    # strip: active = green, skipped = orange, inactive (no inner) = gray
    state = np.full_like(steps, fill_value="gray", dtype=object)
    state[~skipped] = "green"
    state[skipped & (inner_iters == 0)] = "lightgray"
    state[skipped & (inner_iters > 0)] = "orange"
    for s, c in zip(steps, state):
        ax_strip.axvspan(s - 0.5, s + 0.5, color=c, alpha=0.7)
    ax_strip.set_yticks([])
    ax_strip.set_xlabel("step index")

    inner_active = inner_iters[~skipped]
    if inner_active.size:
        ax_hist.hist(inner_active, bins=range(0, inner_active.max() + 2), color="#3a7ca5")
    ax_hist.set_xlabel("inner iterations")
    ax_hist.set_ylabel("count")
    ax_hist.set_title("inner-iter histogram\n(active steps)")

    save_fig(fig, Path(args.output))
    print(f"[m3_step_trace] wrote {args.output}")


if __name__ == "__main__":
    main()
