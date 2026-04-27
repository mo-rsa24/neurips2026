#!/usr/bin/env python3
"""
Per-seed regression scatter: Γ^ref (x) vs semantic gap (y) with per-group OLS lines.

Layout (1 row × 2 panels):
  Left  — x = gamma_ref_uniform (integrated oracle burden), y = semantic_gap
  Right — x = disagreement_proxy_t at step 0 (joint-free marginal proxy), y = semantic_gap

Each panel shows:
  - Group-coloured scatter dots (one per pair-seed record)
  - Per-group OLS line in group colour
  - Per-group r² annotated at right edge of line (in group colour)
  - Global dashed OLS line in dark grey (context)

The right panel (step-0 proxy) is the key predictive claim:
"Before a single denoising step, the marginal score disagreement already predicts
semantic composition failure."

Usage
-----
python scripts/plot_per_seed_regression_scatter.py \\
    --bridge-json  results/sdxl_interaction_gap_bundle/metrics/reference_gap_semantic_bridge.json \\
    --clip-json    results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json \\
    --oracle-ts    results/sdxl_pilot_bundle/metrics/oracle_gap_timeseries.json \\
    --output-dir   paper/figures
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
)

GROUP_LABEL_BY_KEY = {s["key"]: s["label"] for s in GROUP_SPECS}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_bridge(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def load_clip_gap(path: Path) -> dict[tuple[str, int], float]:
    """Returns {(pair_slug, seed): clip_gap}."""
    records = json.loads(path.read_text())
    out: dict[tuple[str, int], float] = {}
    for r in records:
        slug = r.get("qualitative_pair_slug") or r.get("pair_slug")
        seed = r.get("seed")
        gap  = r.get("clip_gap") or r.get("clip_semantic_gap") or r.get("gap")
        if slug and seed is not None and gap is not None:
            out[(slug, int(seed))] = float(gap)
    return out


def load_proxy_step0(path: Path) -> dict[tuple[str, int], float]:
    """Returns {(pair_slug, seed): mean disagreement_proxy_t at step 0}."""
    records = json.loads(path.read_text())
    # Aggregate: there may be multiple records per (pair, seed) at step 0 if seeds vary
    accum: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in records:
        if r.get("step") != 0:
            continue
        slug  = r.get("pair_slug")
        seed  = r.get("seed")
        proxy = r.get("disagreement_proxy_t")
        if slug and seed is not None and proxy is not None:
            accum[(slug, int(seed))].append(float(proxy))
    return {k: float(np.mean(v)) for k, v in accum.items()}


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def ols_line(x: np.ndarray, y: np.ndarray):
    """Returns (slope, intercept, r2, x_range)."""
    if len(x) < 2 or np.std(x) < 1e-10:
        return None, None, None, None
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(slope), float(intercept), float(r2), (float(x.min()), float(x.max()))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _scatter_panel(
    ax: plt.Axes,
    records: list[dict],
    x_key: str,
    x_label: str,
    y_key: str = "semantic_gap",
    title: str = "",
) -> None:
    """Draw one scatter panel with per-group OLS lines and r² annotations."""
    # Collect per-group (x, y) arrays
    by_group: dict[str, tuple[list, list]] = {gk: ([], []) for gk in GROUP_ORDER}
    all_x, all_y = [], []

    for r in records:
        gk = r.get("taxonomy_group_key")
        xv = r.get(x_key)
        yv = r.get(y_key)
        if gk not in by_group or xv is None or yv is None:
            continue
        by_group[gk][0].append(float(xv))
        by_group[gk][1].append(float(yv))
        all_x.append(float(xv))
        all_y.append(float(yv))

    # Global OLS
    if len(all_x) > 2:
        ax_all = np.array(all_x)
        ay_all = np.array(all_y)
        sl, ic, r2g, xr = ols_line(ax_all, ay_all)
        if sl is not None:
            xs = np.linspace(xr[0], xr[1], 200)
            ax.plot(xs, sl * xs + ic, color="#333333", lw=1.3, ls="--",
                    alpha=0.5, zorder=1, label=f"Global OLS (r²={r2g:.2f})")

    # Per-group scatter + OLS
    for gk in GROUP_ORDER:
        xs_list, ys_list = by_group[gk]
        if not xs_list:
            continue
        color = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")
        xarr  = np.array(xs_list)
        yarr  = np.array(ys_list)

        ax.scatter(xarr, yarr, color=color, alpha=0.72, s=22, zorder=3,
                   label=short, edgecolors="none")

        sl, ic, r2, xr = ols_line(xarr, yarr)
        if sl is not None:
            xl = np.linspace(xr[0], xr[1], 200)
            ax.plot(xl, sl * xl + ic, color=color, lw=2.0, zorder=4)
            # Annotate r² at right edge of line
            x_ann = xr[1]
            y_ann = sl * x_ann + ic
            ax.annotate(f"r²={r2:.2f}", xy=(x_ann, y_ann),
                        xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=color, va="center")

    ax.axhline(0, color="#aaaaaa", lw=0.8, ls=":")

    # G2 negative-control annotation: label the G2 cluster explicitly
    g2_key = "group2_factorization"
    g2_color = GROUP_COLOR_BY_KEY.get(g2_key, "#aaaaaa")
    g2_pts = by_group.get(g2_key, ([], []))
    if g2_pts[0]:
        xc = float(np.mean(g2_pts[0]))
        yc = float(np.mean(g2_pts[1]))
        ax.annotate(
            "G2 neg. ctrl\n(style⊥content)",
            xy=(xc, yc),
            xytext=(6, 12), textcoords="offset points",
            fontsize=6.5, color=g2_color,
            arrowprops=dict(arrowstyle="-", color=g2_color, lw=0.8),
        )

    ax.set_xlabel(x_label, fontsize=9)
    ax.set_ylabel("Semantic gap\n(joint score mono − PoE)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def render(
    bridge_records: list[dict],
    proxy_records: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor("white")

    _scatter_panel(
        axes[0], bridge_records,
        x_key="gamma_ref_uniform",
        x_label="Integrated reference burden Γ^ref\n(oracle score residual, cumulative)",
        title="Interaction burden predicts semantic degradation\n(per pair-seed; per-group OLS lines)",
    )

    _scatter_panel(
        axes[1], proxy_records,
        x_key="proxy_step0",
        x_label="Step-0 marginal disagreement proxy\n(computed at pure noise, no joint model needed)",
        title="Step-0 proxy predicts failure before denoising\n(joint-free; per-group OLS lines)",
    )

    # Shared legend (from left panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        "Per-seed interaction burden vs semantic composition gap\n"
        "Left: oracle-based metric  ·  Right: marginal-only proxy at t=T (pure noise)",
        fontsize=11, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-json",  required=True)
    ap.add_argument("--clip-json",    required=True)
    ap.add_argument("--oracle-ts",    required=True)
    ap.add_argument("--output-dir",   required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    bridge_path = Path(args.bridge_json).expanduser().resolve()
    oracle_path = Path(args.oracle_ts).expanduser().resolve()
    out_dir     = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading bridge records …")
    bridge = load_bridge(bridge_path)
    print(f"  {len(bridge)} bridge records")

    print("Loading step-0 proxy …")
    proxy_map = load_proxy_step0(oracle_path)
    print(f"  {len(proxy_map)} proxy records at step 0")

    # Merge proxy into bridge records for right panel
    proxy_records = []
    for r in bridge:
        slug  = r.get("pair_slug")
        seed  = r.get("seed")
        proxy = proxy_map.get((slug, int(seed))) if slug and seed is not None else None
        if proxy is not None:
            proxy_records.append({**r, "proxy_step0": proxy})

    print(f"  {len(proxy_records)} merged proxy records (pair_slug+seed matched)")

    # Print per-group r² summary
    print("\nPer-group within-group r² summary:")
    print(f"  {'Group':<45}  {'r²(Γ^ref)':>10}  {'r²(proxy)':>10}  {'N':>6}")
    print("  " + "-" * 75)
    for gk in GROUP_ORDER:
        label = GROUP_LABEL_BY_KEY.get(gk, gk)
        b_sub = [(r["gamma_ref_uniform"], r["semantic_gap"])
                 for r in bridge if r.get("taxonomy_group_key") == gk
                 and r.get("gamma_ref_uniform") is not None and r.get("semantic_gap") is not None]
        p_sub = [(r["proxy_step0"], r["semantic_gap"])
                 for r in proxy_records if r.get("taxonomy_group_key") == gk
                 and r.get("proxy_step0") is not None and r.get("semantic_gap") is not None]
        def _r2(pairs):
            if len(pairs) < 3:
                return float("nan")
            x = np.array([p[0] for p in pairs])
            y = np.array([p[1] for p in pairs])
            _, _, r2, _ = ols_line(x, y)
            return r2 if r2 is not None else float("nan")
        r2_b = _r2(b_sub)
        r2_p = _r2(p_sub)
        r2_b_s = f"{r2_b:.3f}" if not np.isnan(r2_b) else "n/a"
        r2_p_s = f"{r2_p:.3f}" if not np.isnan(r2_p) else "n/a"
        print(f"  {label:<45}  {r2_b_s:>10}  {r2_p_s:>10}  {len(b_sub):>6}")

    render(bridge, proxy_records, out_dir / "plot_per_seed_regression_scatter.png")


if __name__ == "__main__":
    main()
