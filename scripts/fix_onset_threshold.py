#!/usr/bin/env python3
"""
Fix onset threshold for temporal gap summary.

Uses the Γ_t^ref curves from reference_gap_group_summary.json (not raw
trajectory distances) to compute onset.

Algorithm:
  1. For each group, load the gamma_t_ref_curve (list of {step, mean, sem}).
  2. Compute a "baseline" = mean of gamma_t_ref_mean over the first N_BASELINE
     steps (default 3; typically steps 0-2, before semantic content forms).
  3. Onset = first step t (t >= ONSET_START_STEP) where:
         gamma_t_ref_mean[t] > baseline_mean + k * baseline_sem
     where baseline_sem = std of the baseline window values / sqrt(N_BASELINE).
  4. Also compute:
     - Early AUC: trapezoidal integral over steps 0-EARLY_END (default 14)
     - Full AUC: integral over all steps
     - Peak-step-normalised AUC: full AUC normalised by (peak_val * n_steps)
     - Terminal SNR: peak_ref_mean / gamma_t_ref_sem at peak step

Expected results:
  G4 (Dual-Object):        onset ≈ 3-8   (structural slot conflict, early)
  G6 (Coherent Collision): onset ≈ 8-15  (style dominance)
  G5 (Prior Entanglement): onset ≈ 15-25 (identity conflict, late)
  G1/G2:                   onset ≈ 30+   (low burden throughout)

Usage
-----
python scripts/fix_onset_threshold.py \\
    --group-summary  results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json \\
    --traj-json      results/sdxl_pilot_bundle/metrics/trajectory_distances.json \\
    --output-dir     results/sdxl_pilot_bundle/metrics \\
    --figure-dir     paper/figures \\
    --k 1.5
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

# Failure mode label per group (for peak annotation)
_FAILURE_MODE: dict[str, str] = {
    "group1_cooccurrence":               "layout\n(low burden)",
    "group2_factorization":              "style⊥content\n(neg. control)",
    "group3_object_scene":               "borderline\ncomposition",
    "group4_dual_object":                "slot conflict\n(early peak)",
    "group5_concept_prior_entanglement": "identity bind\n(late peak)",
    "group6_coherent_collision":         "style dominant\n(early peak)",
}

_THEORY_BOX = (
    r"$\Gamma_t^{\mathrm{ref}}$ = per-element MSE between the" "\n"
    r"monolithic $P(A{\wedge}B)$ latent and the PoE latent at step $t$." "\n"
    r"High $\Gamma$ $\Rightarrow$ structurally different states $\Rightarrow$" "\n"
    "different decoded images.\n"
    "Peak step encodes the failure mechanism:\n"
    "  early peak  →  layout / slot assignment failure\n"
    "  late peak   →  semantic identity binding failure\n"
    r"G2 is the key negative control: moderate $\Gamma$," "\n"
    "but PoE still works because style \u22a5 content."
)

N_BASELINE      = 3      # steps 0,1,2 used as "pure noise" baseline
ONSET_START     = 3      # do not report onset before step 3


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_group_summary(path: Path) -> dict:
    """Returns dict keyed by taxonomy_group_key."""
    records = json.loads(path.read_text())
    return {r["taxonomy_group_key"]: r for r in records}


def load_traj(path: Path) -> list[dict]:
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_onset_metrics(
    group_summary: dict,
    traj_records: list[dict],
    k: float = 1.5,
    early_end_step: int = 14,
) -> dict:
    """
    Returns dict keyed by group_key with onset, auc, and snr metrics.

    Onset is computed from gamma_t_ref_curve (Γ_t^ref — interaction field proxy).
    Terminal SNR is computed from trajectory_distances (d_t_mono signal / within-pair noise).
    """
    # -----------------------------------------------------------
    # Precompute terminal SNR from trajectory distances
    # -----------------------------------------------------------
    group_step_pair: dict[str, dict[int, dict[str, list[float]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    for r in traj_records:
        gk   = r.get("taxonomy_group_key")
        step = r.get("step")
        d    = r.get("d_t_mono") or r.get("d_t_mono_to_poe")
        slug = r.get("qualitative_pair_slug") or r.get("pair_slug")
        if gk and step is not None and d is not None and slug:
            group_step_pair[gk][step][slug].append(float(d))

    # Terminal step index
    all_steps_in_traj: set[int] = set()
    for step_dict in group_step_pair.values():
        all_steps_in_traj.update(step_dict.keys())
    terminal_step = max(all_steps_in_traj) if all_steps_in_traj else 49

    # -----------------------------------------------------------
    # Per-group onset + AUC from Γ_t^ref curve
    # -----------------------------------------------------------
    results: dict = {}

    for gk in GROUP_ORDER:
        gsumm = group_summary.get(gk)
        if gsumm is None:
            results[gk] = {
                "onset": None, "early_auc": None, "full_auc": None,
                "terminal_snr": None, "steps": [], "gamma_mean": [], "gamma_sem": [],
            }
            continue

        curve = gsumm["gamma_t_ref_curve"]   # list of {step, gamma_t_ref_mean, gamma_t_ref_sem, n}
        curve_sorted = sorted(curve, key=lambda x: x["step"])
        steps_arr  = np.array([c["step"]          for c in curve_sorted], dtype=float)
        mean_arr   = np.array([c["gamma_t_ref_mean"] for c in curve_sorted], dtype=float)
        sem_arr    = np.array([c["gamma_t_ref_sem"]  for c in curve_sorted], dtype=float)

        # Baseline: first N_BASELINE steps
        baseline_vals = mean_arr[:N_BASELINE]
        baseline_mean = float(baseline_vals.mean())
        baseline_sem  = float(baseline_vals.std(ddof=1) / np.sqrt(N_BASELINE)) if N_BASELINE > 1 else float(sem_arr[0])

        threshold = baseline_mean + k * baseline_sem

        # Onset: first step >= ONSET_START where mean exceeds threshold
        onset = None
        for i, t in enumerate(steps_arr):
            if t < ONSET_START:
                continue
            if mean_arr[i] > threshold:
                onset = int(t)
                break
        if onset is None:
            onset = int(steps_arr[-1]) + 1

        # AUC (trapezoidal)
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        early_mask = steps_arr <= early_end_step
        early_auc = float(_trapz(mean_arr[early_mask], steps_arr[early_mask])) if early_mask.sum() > 1 else 0.0
        full_auc  = float(_trapz(mean_arr, steps_arr)) if len(steps_arr) > 1 else 0.0

        # Normalised AUC: divide by (peak_mean * n_steps) for cross-group comparison
        peak_mean = float(gsumm.get("peak_ref_mean", mean_arr.max()))
        n_steps   = float(steps_arr[-1] - steps_arr[0]) if len(steps_arr) > 1 else 1.0
        norm_auc  = full_auc / (peak_mean * n_steps) if peak_mean > 0 else 0.0

        # Terminal SNR from d_t_mono: signal = group mean d_T, noise = mean within-pair std
        step_data_t = group_step_pair.get(gk, {}).get(terminal_step, {})
        terminal_vals = np.array([
            v for slug_vals in step_data_t.values() for v in slug_vals
        ], dtype=float)
        within_stds = [
            float(np.std(v, ddof=1))
            for v in step_data_t.values()
            if len(v) > 1
        ]
        snr = (float(terminal_vals.mean()) / np.mean(within_stds)
               if len(within_stds) > 0 and np.mean(within_stds) > 0
               else float("nan"))

        results[gk] = {
            "onset":        onset,
            "early_auc":    early_auc,
            "full_auc":     full_auc,
            "norm_auc":     norm_auc,
            "terminal_snr": snr,
            "peak_step":    float(gsumm.get("peak_step_ref_mean", float("nan"))),
            "peak_mean":    peak_mean,
            "steps":        [int(s) for s in steps_arr],
            "gamma_mean":   mean_arr.tolist(),
            "gamma_sem":    sem_arr.tolist(),
        }

    return results


# ---------------------------------------------------------------------------
# Heatmap figure
# ---------------------------------------------------------------------------

def render_heatmap(metrics: dict, out_path: Path) -> None:
    groups    = [gk for gk in GROUP_ORDER if gk in metrics]
    col_keys  = ["onset", "peak_step", "early_auc", "norm_auc", "terminal_snr"]
    col_labels = [
        "Onset\n(Γ_t threshold)",
        "Peak\nstep",
        "Early AUC\n(steps 0-14)",
        "Norm. AUC\n(÷ peak×steps)",
        "Terminal SNR\n(d_T / within-σ)",
    ]
    short_labels = [
        f"G{i+1} – {GROUP_LABEL_BY_KEY.get(gk,'').split(' - ')[-1]}"
        + (" ★ neg.ctrl" if gk == "group2_factorization" else "")
        for i, gk in enumerate(groups)
    ]

    data = np.zeros((len(groups), len(col_keys)), dtype=np.float32)
    for i, gk in enumerate(groups):
        m = metrics.get(gk, {})
        for j, ck in enumerate(col_keys):
            v = m.get(ck)
            data[i, j] = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0.0

    # Invert onset column for colour (lower onset = higher burden = darker)
    normed = np.zeros_like(data)
    for j in range(data.shape[1]):
        col = data[:, j]
        lo, hi = col.min(), col.max()
        if hi - lo > 1e-8:
            n = (col - lo) / (hi - lo)
            normed[:, j] = (1.0 - n) if j == 0 else n  # invert onset

    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(normed, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(col_keys)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(short_labels, fontsize=8)

    for i in range(len(groups)):
        for j in range(len(col_keys)):
            v = data[i, j]
            txt = f"{v:.1f}" if not np.isnan(v) else "n/a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if normed[i, j] > 0.6 else "black")

    fig.colorbar(im, ax=ax, label="Relative rank (onset: inverted)", fraction=0.03, pad=0.02)
    ax.set_title(
        "Temporal gap summary — Γ_t^ref based onset\n"
        "(onset = first step Γ_t^ref > baseline + k·baseline_sem, k=1.5)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved heatmap: {out_path}")


def render_gamma_curves(metrics: dict, out_path: Path) -> None:
    """Γ_t^ref curves per group: mean±SEM, onset markers, peak annotations, theory box."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for gk in GROUP_ORDER:
        m = metrics.get(gk)
        if not m or not m["steps"]:
            continue
        steps = np.array(m["steps"])
        mean  = np.array(m["gamma_mean"])
        sem   = np.array(m["gamma_sem"])
        c     = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")
        ax.plot(steps, mean, color=c, lw=2.0, label=short)
        ax.fill_between(steps, mean - sem, mean + sem, color=c, alpha=0.15)

        # Onset vertical dashed
        onset = m.get("onset")
        if onset is not None and onset <= steps[-1]:
            ax.axvline(onset, color=c, lw=1.0, ls="--", alpha=0.65)

        # Peak annotation: vertical dotted + failure mode label
        pk = m.get("peak_step")
        if pk is not None and not np.isnan(pk):
            pk_idx = int(np.argmin(np.abs(steps - pk)))
            pk_y   = float(mean[pk_idx])
            ax.axvline(pk, color=c, lw=1.2, ls=":", alpha=0.8)
            ax.annotate(
                _FAILURE_MODE.get(gk, f"peak t={pk:.0f}"),
                xy=(pk, pk_y),
                xytext=(4, 6),
                textcoords="offset points",
                fontsize=6.0,
                color=c,
                va="bottom",
                annotation_clip=True,
            )

    ax.set_xlabel("Denoising step t", fontsize=9)
    ax.set_ylabel(r"$\Gamma_t^{\mathrm{ref}}$  (mean ± SEM)", fontsize=9)
    ax.set_title(
        r"$\Gamma_t^{\mathrm{ref}}$ curves — onset (dashed) and peak (dotted) per group",
        fontsize=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.7)

    # Theory box
    ax.text(
        0.995, 0.97, _THEORY_BOX,
        transform=ax.transAxes,
        fontsize=6.5,
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f9f9f9",
                  edgecolor="#bbbbbb", alpha=0.92),
    )

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved gamma curves: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group-summary", required=True,
                    help="reference_gap_group_summary.json")
    ap.add_argument("--traj-json",     required=True,
                    help="trajectory_distances.json (for terminal SNR)")
    ap.add_argument("--output-dir",    required=True)
    ap.add_argument("--figure-dir",    required=True)
    ap.add_argument("--k",             type=float, default=1.5,
                    help="Threshold multiplier k (default 1.5)")
    ap.add_argument("--early-end",     type=int, default=14)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    grp_path = Path(args.group_summary).expanduser().resolve()
    traj_path = Path(args.traj_json).expanduser().resolve()
    out_dir  = Path(args.output_dir).expanduser().resolve()
    fig_dir  = Path(args.figure_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading group summary (Γ_t^ref curves) …")
    group_summary = load_group_summary(grp_path)
    print(f"  {len(group_summary)} groups loaded")

    print("Loading trajectory distances …")
    traj = load_traj(traj_path)
    print(f"  {len(traj)} records loaded")

    print(f"Computing onset metrics (k={args.k}) …")
    metrics = compute_onset_metrics(group_summary, traj, k=args.k, early_end_step=args.early_end)

    # Print summary table
    hdr = f"\n{'Group':<55} {'Onset':>7} {'PkStep':>8} {'EarlyAUC':>10} {'NormAUC':>9} {'SNR':>7}"
    print(hdr)
    print("-" * 100)
    for gk in GROUP_ORDER:
        if gk not in metrics:
            continue
        m = metrics[gk]
        label = GROUP_LABEL_BY_KEY.get(gk, gk)
        onset = m["onset"] if m["onset"] is not None else "N/A"
        ps    = f"{m['peak_step']:.1f}" if m.get("peak_step") is not None else "n/a"
        early = f"{m['early_auc']:.1f}" if m.get("early_auc") is not None else "n/a"
        norm  = f"{m['norm_auc']:.3f}"  if m.get("norm_auc")  is not None else "n/a"
        snr   = f"{m['terminal_snr']:.2f}" if m.get("terminal_snr") is not None and not np.isnan(m["terminal_snr"]) else "n/a"
        print(f"{label:<55} {str(onset):>7} {ps:>8} {early:>10} {norm:>9} {snr:>7}")

    # Write JSON (strip large arrays from output)
    out_payload = {
        gk: {ck: cv for ck, cv in m.items() if ck not in ("steps", "gamma_mean", "gamma_sem")}
        for gk, m in metrics.items()
    }
    json_path = out_dir / "temporal_gap_summary_fixed.json"
    json_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nWrote: {json_path}")

    render_heatmap(metrics, fig_dir / "plot_temporal_gap_summary_heatmap_fixed.png")
    render_gamma_curves(metrics, fig_dir / "plot_gamma_curves_with_onset.png")


if __name__ == "__main__":
    main()
