"""F8 — Qualitative grid (representative pairs × methods).

Builds an N×K grid where rows are representative pairs (one per group, or
G6 only depending on flags) and columns are methods. Reads decoded PNGs
from the pilot dir and per-method run dirs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.figures._common import save_fig, short_label
from prototypes.spatial_interaction_sdxl.runtime import discover_pilot_pair_seeds


def _find_pilot_image(pair_dir: Path, label: str) -> Path | None:
    candidates = [pair_dir / f"{label}.png", pair_dir / f"solo_{label}.png"]
    for c in candidates:
        if c.exists():
            return c
    return None


def _find_method_image(run_dir: Path, pair_slug: str, seed: int, stem: str) -> Path | None:
    p = run_dir / "pairs" / pair_slug / f"seed_{seed}" / f"{stem}.png"
    return p if p.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="F8 — Qualitative method grid")
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--m2-run-dir", default=None)
    parser.add_argument("--m3-run-dir", default=None)
    parser.add_argument("--m23-run-dir", default=None)
    parser.add_argument("--m2-stem", default="m2_replace")
    parser.add_argument("--m3-stem", default="m3")
    parser.add_argument("--m23-stem", default="m23")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-filter", nargs="*", default=["group6_coherent_collision"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = RunConfig()
    pilot_dir = Path(args.pilot_dir or cfg.paths.pilot_dir)
    pilot = discover_pilot_pair_seeds(pilot_dir, seed_filter=[args.seed], group_filter=args.group_filter)
    if not pilot:
        raise RuntimeError(f"No pilot pairs found at {pilot_dir} for seed={args.seed} groups={args.group_filter}")

    columns = ["pair_a", "pair_b", "monolithic", "poe"]
    method_columns = []
    if args.m2_run_dir:
        method_columns.append(("m2", Path(args.m2_run_dir), args.m2_stem))
    if args.m3_run_dir:
        method_columns.append(("m3", Path(args.m3_run_dir), args.m3_stem))
    if args.m23_run_dir:
        method_columns.append(("m23", Path(args.m23_run_dir), args.m23_stem))
    columns_total = columns + [c[0] for c in method_columns]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(pilot), len(columns_total), figsize=(2.8 * len(columns_total), 3 * len(pilot)))
    if len(pilot) == 1:
        axes = [axes]
    for row_idx, cell in enumerate(pilot):
        row_axes = axes[row_idx]
        for col_idx, label in enumerate(columns_total):
            ax = row_axes[col_idx]
            ax.axis("off")
            if label in ("pair_a", "pair_b"):
                img_path = _find_pilot_image(cell.pair_dir, label.replace("pair_", ""))
            elif label in ("monolithic", "poe"):
                img_path = _find_pilot_image(cell.pair_dir, label)
            else:
                run_dir, stem = next((rd, st) for name, rd, st in method_columns if name == label)
                img_path = _find_method_image(run_dir, cell.pair_slug, cell.seed, stem)
            if img_path is not None and img_path.exists():
                ax.imshow(Image.open(img_path))
            if row_idx == 0:
                ax.set_title(label, fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(f"{short_label(cell.taxonomy_group_key)}\n{cell.pair_slug}", fontsize=8)
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle("F8 — Qualitative method comparison")
    save_fig(fig, Path(args.output))
    print(f"F8 — wrote {args.output}")


if __name__ == "__main__":
    main()
