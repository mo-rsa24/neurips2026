"""F3 — Attention overlap predicts PoE failure.

Reads ``metrics/d3_overlap.json`` and the master joint-probe scores. Plots
a per-group scatter (one point per pair-seed) of attention overlap (mean
over saved snapshots) against ``1 - joint_correctness_score``. Each group
gets a sub-axis with a Spearman-rank annotation.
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


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or y.size < 3 or x.size != y.size:
        return float("nan")
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    if denom < 1e-12:
        return float("nan")
    return float((rx @ ry) / denom)


def main() -> None:
    parser = argparse.ArgumentParser(description="F3 — Attention overlap vs. PoE failure")
    parser.add_argument("--overlap-json", required=True, help="metrics/d3_overlap.json")
    parser.add_argument("--joint-probe-json", required=True, help="joint_probe_scores.json from pilot")
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="iou_soft", choices=["iou_soft", "js", "mass"])
    parser.add_argument("--res", type=int, default=16)
    args = parser.parse_args()

    overlap = read_json(args.overlap_json)["records"]
    probe_data = read_json(args.joint_probe_json)
    probes = probe_data.get("image_scores") or probe_data.get("records") or []

    # Build (slug, seed) -> mean overlap (over snapshots) at chosen res.
    by_pair_seed: dict[tuple[str, int], list[float]] = defaultdict(list)
    pair_seed_group: dict[tuple[str, int], str] = {}
    for r in overlap:
        if int(r.get("res", -1)) != args.res:
            continue
        key = (str(r["pair_slug"]), int(r["seed"]))
        by_pair_seed[key].append(float(r[args.metric]))
        pair_seed_group[key] = str(r["taxonomy_group_key"])

    correctness = {(str(r.get("pair_slug")), int(r.get("seed") or -1)): float(r.get("joint_correctness_score") or r.get("score") or 0.0)
                   for r in probes if str(r.get("condition")) == "poe"}

    by_group_xy: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for key, vals in by_pair_seed.items():
        if not vals:
            continue
        score = correctness.get(key)
        if score is None:
            continue
        x = float(np.mean(vals))
        y = float(1.0 - score)
        by_group_xy[pair_seed_group[key]].append((x, y))

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, group in zip(axes.flat, GROUP_ORDER):
        pts = by_group_xy.get(group, [])
        if pts:
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            ax.scatter(xs, ys, color=GROUP_COLORS.get(group, "gray"), s=24, alpha=0.7)
            rho = _spearman(xs, ys)
            ax.set_title(f"{short_label(group)}  ρ = {rho:.2f}")
        else:
            ax.set_title(f"{short_label(group)}  no data")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    fig.text(0.5, 0.02, f"attention overlap ({args.metric}, res={args.res})", ha="center")
    fig.text(0.02, 0.5, "1 - joint_correctness_score (PoE)", va="center", rotation="vertical")
    fig.suptitle("F3 — Attention overlap predicts PoE failure (per group)")
    save_fig(fig, Path(args.output))
    print(f"F3 — wrote {args.output}")


if __name__ == "__main__":
    main()
