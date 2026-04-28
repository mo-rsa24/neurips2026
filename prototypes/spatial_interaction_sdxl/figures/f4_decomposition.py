"""F4 — Stacked decomposition of g_{12,t} into M2 + spatial + residual.

Reads ``metrics/d4_split_summary.json``.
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
    parser = argparse.ArgumentParser(description="F4 — g_{12,t} decomposition by group")
    parser.add_argument("--summary-json", required=True, help="metrics/d4_split_summary.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = read_json(args.summary_json)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.arange(len(GROUP_ORDER))
    m2 = [summary.get(g, {}).get("alpha_m2_mean", 0.0) for g in GROUP_ORDER]
    sp = [summary.get(g, {}).get("alpha_spatial_mean", 0.0) for g in GROUP_ORDER]
    rest = [max(0.0, 1.0 - a - b) for a, b in zip(m2, sp)]

    ax.bar(xs, m2, label=r"$\alpha_{M2}$ (embedding)", color="#3a7ca5")
    ax.bar(xs, sp, bottom=m2, label=r"$\alpha_{spatial}$ (attention)", color="#f4a261")
    ax.bar(xs, rest, bottom=np.add(m2, sp), label="orthogonal residual (M1 + non-spatial M3)", color="#cfd2d6")
    ax.set_xticks(xs)
    ax.set_xticklabels([short_label(g) for g in GROUP_ORDER])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(r"fraction of $\|g_{12,t}\|^2$ explained")
    ax.set_title("F4 — Operational decomposition of g_{12,t}")
    ax.legend(loc="upper right", fontsize=9)
    save_fig(fig, Path(args.output))
    print(f"F4 — wrote {args.output}")


if __name__ == "__main__":
    main()
