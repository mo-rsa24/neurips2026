"""F7 — Combined M2+M3 results plus G6 boundary characterization.

Two panels:
- Left: per-group joint_correctness_score for {poe, m2_replace, m3, m23}.
- Right (G6 only): scatter of x_T latent norm vs joint_correctness for the
  combined method, with a line annotating the regime where the prior is
  insufficient.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import (
    GROUP_ORDER,
    save_fig,
    short_label,
)


def _g6_boundary_records(m23_run_dir: Path, joint_probe_path: Path) -> list[tuple[str, int, float, float]]:
    """Pair x_T latent norm with M23 joint correctness for G6 cells."""
    records = []
    if not joint_probe_path.exists():
        return records
    probes = json.loads(joint_probe_path.read_text())
    image_scores = probes.get("image_scores") or probes.get("records") or []
    by_key = {(str(r.get("pair_slug")), int(r.get("seed") or -1)): float(r.get("joint_correctness_score") or 0.0) for r in image_scores if str(r.get("condition")) == "poe"}

    pairs_root = m23_run_dir / "pairs"
    if not pairs_root.exists():
        return records
    for pair_dir in pairs_root.iterdir():
        if not pair_dir.is_dir():
            continue
        for seed_dir in pair_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            seed = int(seed_dir.name.split("_", 1)[1])
            traj_path = seed_dir / "trajectory_flat_m23.npy"
            if not traj_path.exists():
                continue
            traj = np.load(str(traj_path))
            x_T = traj[0]
            norm = float(np.linalg.norm(x_T))
            score = by_key.get((pair_dir.name, seed))
            if score is None:
                continue
            records.append((pair_dir.name, seed, norm, score))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="F7 — Combined M2+M3 + G6 boundary")
    parser.add_argument("--aggregated-json", required=True)
    parser.add_argument("--m23-run-dir", required=True)
    parser.add_argument("--joint-probe-json", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = read_json(args.aggregated_json)["summary"]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    methods = ["poe", "m2_replace", "m3", "m23"]
    method_colors = {"poe": "#666666", "m2_replace": "#3a7ca5", "m3": "#f4a261", "m23": "#9b5de5"}
    width = 0.18
    xs = np.arange(len(GROUP_ORDER))
    for i, method in enumerate(methods):
        means = [data.get(method, {}).get(g, {}).get("mean", float("nan")) for g in GROUP_ORDER]
        axes[0].bar(xs + (i - (len(methods) - 1) / 2) * width, means, width=width, label=method, color=method_colors.get(method))
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([short_label(g) for g in GROUP_ORDER])
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("joint_correctness_score")
    axes[0].set_title("F7a — Method comparison by group")
    axes[0].legend(fontsize=9)

    g6_records = _g6_boundary_records(Path(args.m23_run_dir), Path(args.joint_probe_json))
    if g6_records:
        norms = [r[2] for r in g6_records]
        scores = [r[3] for r in g6_records]
        axes[1].scatter(norms, scores, color="#D7191C", alpha=0.7)
    axes[1].set_xlabel(r"$\|x_T\|$")
    axes[1].set_ylabel("M23 joint_correctness")
    axes[1].set_title("F7b — G6 boundary (prior insufficiency at x_T)")
    axes[1].set_ylim(0, 1)
    save_fig(fig, Path(args.output))
    print(f"F7 — wrote {args.output}")


if __name__ == "__main__":
    main()
