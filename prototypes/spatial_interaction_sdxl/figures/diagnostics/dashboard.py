"""One-pair end-to-end diagnostic dashboard.

Combines outputs for *one* representative (pair, seed) cell into a single
panel:

- top-left: PoE decoded endpoint, with mono / synthesizer endpoints if available;
- top-right: D3 attention overlap vs t for this pair, with the
  active-window range shaded;
- middle-left: D2 recovery vs t for this pair (residual_mlp arch);
- middle-right: D4 alpha_M2 / alpha_spatial / alpha_orthogonal vs t for
  this pair;
- bottom: M3 step trace (overlap before/after, active mask) if an M3 run
  exists for this pair-seed.

Use this *before* launching the full pilot to confirm that every
diagnostic is producing plausible outputs end-to-end.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import save_fig


def _filter_records(records: list[dict], pair_slug: str, seed: int) -> list[dict]:
    return [r for r in records if str(r.get("pair_slug")) == pair_slug and int(r.get("seed", -1)) == seed]


def _panel_endpoints(ax, *, pair_dir: Path, m2_run_dir: Optional[Path], pair_slug: str, seed: int) -> None:
    from PIL import Image

    candidates: list[tuple[str, Path]] = [
        ("PoE", pair_dir / "poe.png"),
        ("mono", pair_dir / "monolithic.png"),
    ]
    if m2_run_dir is not None:
        m2_path = m2_run_dir / "pairs" / pair_slug / f"seed_{seed}" / "m2_replace.png"
        if m2_path.exists():
            candidates.append(("M2-replace", m2_path))

    valid = [(label, p) for label, p in candidates if p.exists()]
    if not valid:
        ax.axis("off")
        ax.set_title("(no decoded endpoints found)")
        return
    n = len(valid)
    sub_axes = ax.figure.subplots(1, n, gridspec_kw=dict(left=0.0, right=0.4, bottom=0.7, top=0.97, wspace=0.05))
    if n == 1:
        sub_axes = [sub_axes]
    for sa, (label, path) in zip(sub_axes, valid):
        sa.imshow(Image.open(path))
        sa.set_title(label, fontsize=9)
        sa.axis("off")
    ax.axis("off")


def _panel_d3(ax, d3_records: list[dict], pair_slug: str, seed: int, *, metric: str = "iou_soft") -> None:
    rows = _filter_records(d3_records, pair_slug, seed)
    if not rows:
        ax.text(0.5, 0.5, "no D3 records", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    # If multiple resolutions, pick the smallest (16 default).
    min_res = min(int(r.get("res", 16)) for r in rows)
    rows = [r for r in rows if int(r.get("res", 16)) == min_res]
    rows.sort(key=lambda r: int(r["step_index"]))
    xs = [int(r["step_index"]) for r in rows]
    ys = [float(r[metric]) for r in rows]
    ax.plot(xs, ys, marker="o", color="#d7191c")
    ax.set_xlabel("step index")
    ax.set_ylabel(f"D3 overlap ({metric}, res={min_res})")
    ax.set_title("D3: attention overlap vs t")
    ax.grid(True, alpha=0.3)


def _panel_d2(ax, d2_records: list[dict], pair_slug: str, seed: int, *, arch: str = "residual_mlp") -> None:
    rows = [r for r in d2_records if str(r.get("pair_slug")) == pair_slug and int(r.get("seed", -1)) == seed and r.get("arch") == arch]
    if not rows:
        ax.text(0.5, 0.5, f"no D2 records for arch={arch}", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    rows.sort(key=lambda r: int(r["step_index"]))
    xs = [int(r["step_index"]) for r in rows]
    ax.plot(xs, [float(r["recovery"]) for r in rows], "o-", color="#3a7ca5", label="recovery")
    ax.plot(xs, [float(r["cos_synth_oracle"]) for r in rows], "o-", color="#f4a261", label="cos(r_synth, r_oracle)")
    ax.set_xlabel("step index")
    ax.set_ylim(-1, 1)
    ax.set_title("D2: synthesizer score recovery vs t")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def _panel_d4(ax, d4_records: list[dict], pair_slug: str, seed: int) -> None:
    rows = _filter_records(d4_records, pair_slug, seed)
    if not rows:
        ax.text(0.5, 0.5, "no D4 records", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    rows.sort(key=lambda r: int(r["step_index"]))
    xs = np.array([int(r["step_index"]) for r in rows])
    a_m2 = np.array([float(r["alpha_m2"]) for r in rows])
    a_sp = np.array([float(r["alpha_spatial"]) for r in rows])
    a_or = np.array([float(r["alpha_orthogonal"]) for r in rows])
    ax.stackplot(xs, a_m2, a_sp, a_or, labels=[r"$\alpha_{M2}$", r"$\alpha_{spatial}$", "orthogonal"], colors=["#3a7ca5", "#f4a261", "#cfd2d6"], alpha=0.85)
    ax.set_xlabel("step index")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1)
    ax.set_title("D4: $g_{12,t}$ decomposition vs t")
    ax.legend(loc="upper right", fontsize=8)


def _panel_m3(ax, m3_summary_path: Optional[Path]) -> None:
    if m3_summary_path is None or not m3_summary_path.exists():
        ax.text(0.5, 0.5, "no M3 summary", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    summary = read_json(m3_summary_path)
    rows = summary.get("step_records", [])
    if not rows:
        ax.text(0.5, 0.5, "M3 summary has no step_records", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    xs = [r["step_index"] for r in rows]
    before = [float(r.get("overlap_before", float("nan"))) for r in rows]
    after = [float(r.get("overlap_after", float("nan"))) for r in rows]
    skipped = [bool(r.get("skipped", False)) for r in rows]
    ax.plot(xs, before, "o-", label="overlap before", color="#d7191c", markersize=3)
    ax.plot(xs, after, "o-", label="overlap after", color="#3a7ca5", markersize=3)
    for s, sk in zip(xs, skipped):
        if not sk:
            ax.axvspan(s - 0.5, s + 0.5, color="green", alpha=0.06)
    ax.set_xlabel("step index")
    ax.set_ylabel("attention overlap")
    ax.set_title("M3: AD-PoE step trace")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-pair diagnostic dashboard")
    parser.add_argument("--pair-slug", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pair-dir", required=True, help="Pilot pair-seed directory (with poe.png etc.)")
    parser.add_argument("--d2-per-step", required=True, help="d2_recovery_per_step.json")
    parser.add_argument("--d3-overlap", required=True, help="d3_overlap.json")
    parser.add_argument("--d4-split", required=True, help="d4_split.json")
    parser.add_argument("--m2-run-dir", default=None)
    parser.add_argument("--m3-summary", default=None, help="Path to summary_m3.json for this (pair, seed).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arch", default="residual_mlp")
    args = parser.parse_args()

    d2_records = read_json(args.d2_per_step)["records"]
    d3_records = read_json(args.d3_overlap)["records"]
    d4_records = read_json(args.d4_split)["records"]

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.45, wspace=0.25)
    ax_endpoints = fig.add_subplot(gs[0, 0])
    ax_d3 = fig.add_subplot(gs[0, 1])
    ax_d2 = fig.add_subplot(gs[1, 0])
    ax_d4 = fig.add_subplot(gs[1, 1])
    ax_m3 = fig.add_subplot(gs[2, :])

    _panel_endpoints(ax_endpoints, pair_dir=Path(args.pair_dir), m2_run_dir=Path(args.m2_run_dir) if args.m2_run_dir else None, pair_slug=args.pair_slug, seed=args.seed)
    _panel_d3(ax_d3, d3_records, args.pair_slug, args.seed)
    _panel_d2(ax_d2, d2_records, args.pair_slug, args.seed, arch=args.arch)
    _panel_d4(ax_d4, d4_records, args.pair_slug, args.seed)
    _panel_m3(ax_m3, Path(args.m3_summary) if args.m3_summary else None)

    fig.suptitle(f"Diagnostic dashboard — {args.pair_slug} seed={args.seed}", fontsize=14)
    save_fig(fig, Path(args.output))
    print(f"[dashboard] wrote {args.output}")


if __name__ == "__main__":
    main()
