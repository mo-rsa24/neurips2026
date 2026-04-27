#!/usr/bin/env python3
"""
4-row mechanistic summary panel: G1 (co-occurrence) vs G6 (collision), side by side.

This is the single technically complete figure for reviewers. Each column (G1, G6)
shows the full mechanistic chain for the representative pair:

  Row 1 — Cross-attention timeline: 11 timestep heatmaps for the two concept tokens.
           (Uses stored PoE endpoint decoded images as background if available.)
  Row 2 — Γ_t^ref curve (mean ± SEM over seeds) from reference_gap_group_summary.json.
           Overlaid dashed: disagreement_proxy_t (joint-free marginal proxy).
           Grey band: within-PoE noise floor (from score_disagreement.json).
           Vertical marker at peak step.
  Row 3 — Score landscape 1D slice (oracle residual along PoE→mono direction).
           From score_landscape_g1g2g3.json (G1) and score_landscape_g4g5g6.json (G6).
  Row 4 — 5-seed PoE endpoint images, coloured border.
           Annotated with mean joint_correctness_poe ± std.

Usage
-----
python scripts/plot_mechanistic_summary_pair.py \\
    --oracle-ts        results/sdxl_pilot_bundle/metrics/oracle_gap_timeseries.json \\
    --group-summary    results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json \\
    --pair-summary     results/sdxl_interaction_gap_bundle/metrics/reference_gap_pair_summary.json \\
    --score-disagree   results/sdxl_pilot_bundle/metrics/score_disagreement.json \\
    --landscape-g1g2g3 results/sdxl_pilot_bundle/metrics/score_landscape_g1g2g3.json \\
    --landscape-g4g5g6 results/sdxl_pilot_bundle/metrics/score_landscape_g4g5g6.json \\
    --pilot-dir        /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output-dir       paper/figures \\
    --seed             42
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import (
    GROUP_COLOR_BY_KEY,
    GROUP_ORDER,
    GROUP_SHORT_LABEL_BY_KEY,
    GROUP_SPECS,
    qualitative_pair_slug,
    PILOT_SEEDS,
)

GROUP_LABEL_BY_KEY = {s["key"]: s["label"] for s in GROUP_SPECS}
_REP_PAIRS         = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

FOCUS_GROUPS = ["group1_cooccurrence", "group6_coherent_collision"]

# Monolithic prompt and concept token hints per group (used for attention index lookup)
_GROUP_CFG: dict[str, dict] = {
    "group1_cooccurrence": {
        "tokens_a": ["butterfly"],
        "tokens_b": ["flower", "meadow"],
        "mono_prompt": "a butterfly and a flower meadow",
    },
    "group2_factorization": {
        "tokens_a": ["watercolor"],
        "tokens_b": ["dog"],
        "mono_prompt": "a dog in watercolor style",
    },
    "group3_object_scene": {
        "tokens_a": ["snowstorm"],
        "tokens_b": ["table"],
        "mono_prompt": "a snowstorm and a picnic table",
    },
    "group4_dual_object": {
        "tokens_a": ["typewriter"],
        "tokens_b": ["cactus"],
        "mono_prompt": "a typewriter and a cactus",
    },
    "group5_concept_prior_entanglement": {
        "tokens_a": ["fluffy"],
        "tokens_b": ["stone"],
        "mono_prompt": "fluffy and a stone",
    },
    "group6_coherent_collision": {
        "tokens_a": ["cat"],
        "tokens_b": ["dog"],
        "mono_prompt": "a cat and a dog",
    },
}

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


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_json(path: Path):
    return json.loads(path.read_text())


def load_group_curves(path: Path) -> dict[str, dict]:
    """Returns {group_key: {steps, mean, sem, peak_step_ref_mean}}."""
    rows = _load_json(path)
    out = {}
    for r in rows:
        gk = r.get("taxonomy_group_key")
        if gk is None:
            continue
        curve = r.get("gamma_t_ref_curve", [])
        out[gk] = {
            "steps":              [int(item["step"]) for item in curve],
            "mean":               [float(item["gamma_t_ref_mean"]) for item in curve],
            "sem":                [float(item["gamma_t_ref_sem"]) for item in curve],
            "peak_step_ref_mean": float(r.get("peak_step_ref_mean", 0.0)),
        }
    return out


def load_proxy_curves(oracle_ts_path: Path) -> dict[str, dict[int, dict]]:
    """Returns {group_key: {step: {proxy_mean, proxy_sem}}}."""
    records = _load_json(oracle_ts_path)
    by_gs: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        gk = r.get("taxonomy_group_key")
        s  = r.get("step")
        p  = r.get("disagreement_proxy_t")
        if gk and s is not None and p is not None:
            by_gs[gk][s].append(float(p))
    out = {}
    for gk, step_map in by_gs.items():
        out[gk] = {}
        for step, vals in step_map.items():
            v = np.array(vals)
            out[gk][step] = {
                "proxy_mean": float(v.mean()),
                "proxy_sem":  float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
            }
    return out


def load_noise_floor_curves(score_disagree_path: Path) -> dict[str, dict[int, dict]]:
    """Returns {group_key: {step: {floor_mean, floor_sem}}}."""
    records = _load_json(score_disagree_path)
    by_gs: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        gk = r.get("taxonomy_group_key")
        s  = r.get("step")
        f  = r.get("within_poe_noise_floor")
        if gk and s is not None and f is not None:
            by_gs[gk][s].append(float(f))
    out = {}
    for gk, step_map in by_gs.items():
        out[gk] = {}
        for step, vals in step_map.items():
            v = np.array(vals)
            out[gk][step] = {
                "floor_mean": float(v.mean()),
                "floor_sem":  float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
            }
    return out


def load_landscape_slice(landscape_path: Path, group_key: str) -> dict | None:
    """Returns {alphas, oracle_residual_l2} for the requested group, or None."""
    data = _load_json(landscape_path)
    groups = data.get("groups", {})
    g = groups.get(group_key)
    if g is None:
        return None
    return {
        "alphas":            g["slice_1d"]["alphas"],
        "oracle_residual":   g["slice_1d"]["oracle_residual_l2"],
        "displacement_l2":   g.get("displacement_l2", 0.0),
    }


def load_joint_correctness(pair_summary_path: Path, group_key: str) -> dict:
    """Returns {mean_poe, std_poe, mean_mono, std_mono} for the group."""
    records = _load_json(pair_summary_path)
    poe_vals  = [float(r["joint_correctness_poe"])  for r in records
                 if r.get("taxonomy_group_key") == group_key
                 and r.get("joint_correctness_poe") is not None]
    mono_vals = [float(r["joint_correctness_mono"]) for r in records
                 if r.get("taxonomy_group_key") == group_key
                 and r.get("joint_correctness_mono") is not None]
    def _ms(v): return (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else (float(np.mean(v)), 0.0) if v else (float("nan"), 0.0)
    pm, ps = _ms(poe_vals)
    mm, ms_ = _ms(mono_vals)
    return {"mean_poe": pm, "std_poe": ps, "mean_mono": mm, "std_mono": ms_}


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _imshow_bordered(ax, img_path, color, lw=3.5):
    if img_path is not None and Path(img_path).exists():
        ax.imshow(plt.imread(str(img_path)))
    else:
        ax.set_facecolor("#dddddd")
        ax.text(0.5, 0.5, "?", ha="center", va="center",
                fontsize=8, color="#888", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(lw); sp.set_visible(True)


def _find_image(pilot_dir, group_key, seed, condition="poe"):
    if pilot_dir is None:
        return None
    c1, c2 = _REP_PAIRS[group_key]
    slug   = qualitative_pair_slug(c1, c2)
    if condition == "poe":
        fname = "poe.png"
    elif condition in ("mono", "monolithic"):
        fname = "monolithic.png"
    else:
        fname = f"{condition}.png"
    p = pilot_dir / f"seed_{seed}" / group_key / slug / fname
    return p if p.exists() else None


# ---------------------------------------------------------------------------
# Row renderers
# ---------------------------------------------------------------------------

def _load_attn_snapshots(
    pilot_dir: Optional[Path],
    group_key: str,
    seed: int,
    n_cols: int = 11,
    total_steps: int = 50,
) -> Optional[list]:
    """
    Load precomputed monolithic cross-attention snapshots and latents.

    Attention: grid_assets/attention/monolithic_step_{i:02d}_attn.npy
    Latent:    grid_assets/attention/monolithic_step_{i:02d}_latent.npy  (if present)
               OR grid_assets/trajectory_flat_monolithic.npy row si      (fallback)
               The trajectory file has shape (T+1, C*H*W); C=4, H=W=128 for SDXL 1024px.

    Returns list of (step_idx, attn_arr, latent_arr_or_None) sorted by step_idx,
    or None if no attn files are found.
    """
    if pilot_dir is None:
        return None
    c1, c2    = _REP_PAIRS[group_key]
    slug      = qualitative_pair_slug(c1, c2)
    pair_dir  = pilot_dir / f"seed_{seed}" / group_key / slug
    attn_dir  = pair_dir / "grid_assets" / "attention"
    if not attn_dir.exists():
        return None

    # Pre-load trajectory latents if available (shape: T+1, flat)
    traj_path = pair_dir / "grid_assets" / "trajectory_flat_monolithic.npy"
    traj = None
    if traj_path.exists():
        traj = np.load(str(traj_path))  # (T+1, C*H*W)

    indices = [int(round(i * (total_steps - 1) / (n_cols - 1))) for i in range(n_cols)]
    snaps = []
    for si in indices:
        fa = attn_dir / f"monolithic_step_{si:02d}_attn.npy"
        if not fa.exists():
            continue
        attn = np.load(str(fa))  # (res, res, seq_len)

        # Latent: prefer saved-per-step file, fall back to trajectory row
        fl = attn_dir / f"monolithic_step_{si:02d}_latent.npy"
        if fl.exists():
            latent = np.load(str(fl))  # (1, C, H, W)
        elif traj is not None and si < traj.shape[0]:
            flat = traj[si].astype(np.float32)   # (C*H*W,)
            # Infer C and spatial size: SDXL 1024px → C=4, H=W=128
            n = flat.shape[0]
            c = 4
            hw = n // c
            s = int(round(hw ** 0.5))
            latent = flat.reshape(1, c, s, s)
        else:
            latent = None

        snaps.append((si, attn, latent))
    return snaps if snaps else None


def _composite_attn_over_image(
    image_rgb: np.ndarray,   # (H, W, 3) uint8
    attn_map: np.ndarray,    # (res, res) float [0,1]
    alpha: float = 0.55,
) -> np.ndarray:
    """Overlay normalised attention heatmap on RGB image. Returns uint8 (H, W, 3)."""
    from PIL import Image as _PILImage
    H, W = image_rgb.shape[:2]
    attn_pil = _PILImage.fromarray((attn_map * 255).astype(np.uint8), mode="L")
    attn_up  = np.array(attn_pil.resize((W, H), _PILImage.BILINEAR)) / 255.0
    cmap     = plt.get_cmap("hot")
    heat_rgb = (cmap(attn_up)[:, :, :3] * 255).astype(np.float32)
    out = alpha * heat_rgb + (1 - alpha) * image_rgb.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _decode_latent_vae(vae, latent_np: np.ndarray, device, dtype) -> np.ndarray:
    """VAE-decode a saved latent to uint8 RGB (H, W, 3). Always runs in fp32."""
    import torch
    vae.to(device=device, dtype=torch.float32)
    lat = torch.from_numpy(latent_np).to(device=device, dtype=torch.float32)
    if lat.ndim == 3:
        lat = lat.unsqueeze(0)
    lat = torch.nan_to_num(lat, nan=0.0, posinf=0.0, neginf=0.0)
    shift = getattr(vae.config, "shift_factor", None) or 0.0
    with torch.no_grad():
        decoded = vae.decode(lat / vae.config.scaling_factor + shift).sample
    decoded = torch.nan_to_num(decoded, nan=0.0, posinf=1.0, neginf=-1.0)
    img = decoded[0].float().cpu().numpy()
    img = np.clip((img * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))  # (H, W, 3)


def _render_row1_attn(fig, gs_row, group_key, pilot_dir, seed, color,
                      attn_res=16, vae=None, device="cpu"):
    """
    Row 1: cross-attention filmstrip — 2 rows (concept A / concept B) × 11 timestep columns.

    Loads monolithic_step_{i:02d}_attn.npy  (up-layer cross-attn, shape res×res×77)
    and monolithic_step_{i:02d}_latent.npy  (shape 1×C×H×W)
    produced by scripts/compute_attention_snapshots.py --overwrite.

    Normalization: standard min-max per token map (no mean subtraction needed
    when maps come from UP layers only — those have genuine spatial contrast).
    """
    n_cols = 11
    total_steps = 50
    c1, c2 = _REP_PAIRS[group_key]
    snaps  = _load_attn_snapshots(pilot_dir, group_key, seed, n_cols, total_steps)

    cfg         = _GROUP_CFG.get(group_key, {})
    mono_prompt = cfg.get("mono_prompt", f"{c1} and {c2}")
    tokens_a    = cfg.get("tokens_a", [c1.split()[-1]])
    tokens_b    = cfg.get("tokens_b", [c2.split()[-1]])

    # Resolve token indices using the local attention_utils get_token_groups
    try:
        from transformers import CLIPTokenizer
        _tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "plots"))
        from attention_utils import get_token_groups
        grp_a = get_token_groups(_tok, mono_prompt, tokens_a)
        grp_b = get_token_groups(_tok, mono_prompt, tokens_b)
        # Use the full span for multi-token phrases (average over phrase tokens)
        idx_a = grp_a[0] if grp_a and grp_a[0] else [1]
        idx_b = grp_b[0] if grp_b and grp_b[0] else [2]
    except Exception:
        idx_a, idx_b = [1], [2]

    # (list-of-token-indices per concept, name)
    tok_spans  = [idx_a, idx_b]
    tok_names  = [tokens_a[0], tokens_b[0]]

    inner = gridspec.GridSpecFromSubplotSpec(2, n_cols, subplot_spec=gs_row,
                                             wspace=0.03, hspace=0.03)
    step_indices = [int(round(i * (total_steps - 1) / (n_cols - 1))) for i in range(n_cols)]
    snap_map = {si: (attn, lat) for si, attn, lat in snaps} if snaps else {}

    for ci, si in enumerate(step_indices):
        noise_frac = 1.0 - si / max(total_steps - 1, 1)
        for ri in range(2):
            ax = fig.add_subplot(inner[ri, ci])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(color); sp.set_linewidth(0.8); sp.set_visible(True)

            entry = snap_map.get(si)
            if entry is not None:
                amap, latent = entry   # amap: (res, res, seq_len)
                span = tok_spans[ri]
                valid = [idx for idx in span if 0 < idx < amap.shape[2]]
                if valid:
                    # Average over all tokens in the phrase span
                    raw = np.stack([amap[:, :, idx] for idx in valid],
                                   axis=0).mean(axis=0).astype(np.float32)
                else:
                    raw = np.zeros((attn_res, attn_res), dtype=np.float32)

                # Standard min-max normalisation (UP layers have real spatial contrast)
                lo, hi = raw.min(), raw.max()
                if hi - lo > 1e-8:
                    raw = (raw - lo) / (hi - lo)
                else:
                    raw = np.zeros_like(raw)

                # Plain heatmap — matches Prompt-to-Prompt reference style.
                # RdBu_r: blue=low attention, red/white=high attention.
                ax.imshow(raw, cmap="RdBu_r", vmin=0, vmax=1,
                          aspect="equal", interpolation="bilinear")
            else:
                ax.set_facecolor("#222222")
                if ri == 0 and ci == n_cols // 2:
                    ax.text(0.5, 0.5, "run compute_attention\n_snapshots.py\n--overwrite",
                            ha="center", va="center", fontsize=4, color="#aaa",
                            transform=ax.transAxes)

            if ri == 0:
                ax.set_title(f"{noise_frac:.0%}T", fontsize=5.5, pad=1)
            if ci == 0:
                ax.set_ylabel(tok_names[ri], fontsize=7, rotation=0,
                              ha="right", va="center", labelpad=3, color=color)


def _render_row2_oracle(fig, gs_row, group_key, group_curves, proxy_curves,
                        noise_floor, color):
    """Row 2: Γ_t^ref curve + proxy dashed + noise floor band."""
    ax = fig.add_subplot(gs_row)
    d  = group_curves.get(group_key, {})
    steps = np.array(d.get("steps", []))
    mean  = np.array(d.get("mean",  []))
    sem   = np.array(d.get("sem",   []))

    if len(steps):
        ax.plot(steps, mean, color=color, lw=2.2, label=r"$\Gamma_t^{\mathrm{ref}}$ (oracle)")
        ax.fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.18)
        pk = d.get("peak_step_ref_mean", 0)
        pk_idx = int(np.argmin(np.abs(steps - pk)))
        pk_y   = float(mean[pk_idx])
        ax.axvline(pk, color=color, lw=1.0, ls=":", alpha=0.8)
        failure_lbl = _FAILURE_MODE.get(group_key, f"peak t={pk:.0f}")
        ax.annotate(
            failure_lbl,
            xy=(pk, pk_y),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=6.0,
            color=color,
            va="bottom",
            annotation_clip=True,
        )

    # Proxy (dashed)
    pcurve = proxy_curves.get(group_key, {})
    if pcurve:
        ps = sorted(pcurve.keys())
        pm = np.array([pcurve[s]["proxy_mean"] for s in ps])
        # Scale proxy to same y range as oracle for overlay readability
        if mean.max() > 0 and pm.max() > 0:
            pm_scaled = pm * (mean.max() / pm.max())
        else:
            pm_scaled = pm
        ax.plot(ps, pm_scaled, color=color, lw=1.2, ls="--", alpha=0.65,
                label="Proxy (marginals only, scaled)")

    # Noise floor (grey band)
    nf = noise_floor.get(group_key, {})
    if nf:
        nf_steps = sorted(nf.keys())
        nf_mean  = np.array([nf[s]["floor_mean"] for s in nf_steps])
        nf_sem   = np.array([nf[s]["floor_sem"]  for s in nf_steps])
        # Scale from cosine distance (0-2) to oracle y range
        scale = mean.max() / nf_mean.max() if mean.max() > 0 and nf_mean.max() > 0 else 1.0
        ax.fill_between(nf_steps,
                        (nf_mean - nf_sem) * scale,
                        (nf_mean + nf_sem) * scale,
                        color="#aaaaaa", alpha=0.20, label="Noise floor (PoE seeds)")

    ax.set_xlabel("Denoising step t", fontsize=8)
    ax.set_ylabel(r"$\Gamma_t^{\mathrm{ref}}$", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.85)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.text(
        0.99, 0.97, _THEORY_BOX,
        transform=ax.transAxes,
        fontsize=5.5,
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9f9f9",
                  edgecolor="#bbbbbb", alpha=0.90),
    )


def _render_row3_landscape(fig, gs_row, group_key, landscape, color):
    """Row 3: score landscape 1D slice."""
    ax = fig.add_subplot(gs_row)
    if landscape is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "Score landscape\nnot available",
                ha="center", va="center", fontsize=9, transform=ax.transAxes, color="#888")
        return
    alphas = np.array(landscape["alphas"])
    res    = np.array(landscape["oracle_residual"])
    ax.plot(alphas, res, color=color, lw=2.0)
    ax.axvline(0.0, color="#333", lw=0.8)
    ax.axvline(1.0, color="#888", lw=0.8, ls="--")
    ax.text(0.01, 0.97, "PoE", fontsize=7, transform=ax.transAxes, va="top", color="#333")
    ax.text(0.99, 0.97, "mono", fontsize=7, transform=ax.transAxes, va="top", ha="right", color="#666")
    # Row explanation annotation (inside axes, bottom-right)
    ax.text(
        0.98, 0.04,
        "α=0: PoE endpoint  |  α=1: mono endpoint\n"
        "High residual at α=0 ⟹ joint score disagrees with PoE\n"
        "⟹ PoE sits in the wrong attractor basin",
        transform=ax.transAxes,
        fontsize=5.5, ha="right", va="bottom", color="#444444",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5",
                  edgecolor="#cccccc", alpha=0.85),
    )
    ax.set_xlabel("α  (0=PoE → 1=mono)", fontsize=8)
    ax.set_ylabel("‖ε_joint − ε_PoE‖₂", fontsize=7.5)
    ax.set_title("Score basin slice", fontsize=8, pad=3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(
    group_curves:   dict,
    proxy_curves:   dict,
    noise_floor:    dict,
    landscapes:     dict,
    jc_stats:       dict,
    pilot_dir:      Optional[Path],
    out_path:       Path,
    seed:           int = 42,
    vae=None,
    device:         str = "cpu",
) -> None:
    seeds = PILOT_SEEDS

    fig = plt.figure(figsize=(18, 24))
    fig.patch.set_facecolor("white")

    # 4 rows × 2 columns (G1 left, G6 right).
    # Row 1: cross-attention filmstrip (offline snapshots or placeholder)
    # Row 2: Γ_t^ref curves + proxy + noise floor
    # Row 3: score basin slice
    # Row 4: mono + PoE endpoint seed sheet
    outer = gridspec.GridSpec(
        4, 2, figure=fig,
        height_ratios=[2.2, 3.0, 2.8, 3.4],
        hspace=0.38, wspace=0.14,
    )

    for col, gk in enumerate(FOCUS_GROUPS):
        color = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")

        # Row 1: attention filmstrip
        _render_row1_attn(fig, outer[0, col], gk, pilot_dir, seed, color,
                          vae=vae, device=device)
        ax0 = fig.axes[-1]
        ax0.set_title(
            f"{short}  |  monolithic P(A∧B) cross-attention"
            "\nconcept-A token (top row) · concept-B token (bottom row)",
            fontsize=7.5, fontweight="bold", pad=3, color=color,
        )

        # Row 2: Γ_t^ref curve + proxy + noise floor
        _render_row2_oracle(fig, outer[1, col], gk, group_curves, proxy_curves,
                            noise_floor, color)
        ax2 = fig.axes[-1]
        ax2.set_title(
            r"$\Gamma_t^{\mathrm{ref}}$: interaction burden (solid) · "
            "marginal proxy (dashed) · within-PoE noise floor (grey band)",
            fontsize=7.5, pad=4, color=color,
        )

        # Row 3: score basin
        _render_row3_landscape(fig, outer[2, col], gk, landscapes.get(gk), color)

        # Row 4: seed sheet — mono (top) + PoE (bottom)
        inner4 = gridspec.GridSpecFromSubplotSpec(2, len(seeds), subplot_spec=outer[3, col],
                                                  wspace=0.04, hspace=0.06)
        jc  = jc_stats.get(gk, {})
        mp  = jc.get("mean_poe", float("nan"))
        sp_ = jc.get("std_poe", 0.0)
        ax4_poe_last = None
        for ci, s in enumerate(seeds):
            ax4_mono = fig.add_subplot(inner4[0, ci])
            _imshow_bordered(ax4_mono, _find_image(pilot_dir, gk, s, "mono"), "#888888", lw=2.0)
            ax4_mono.set_title(f"s{s}", fontsize=6.0, pad=2, color="#555")

            ax4_poe = fig.add_subplot(inner4[1, ci])
            _imshow_bordered(ax4_poe, _find_image(pilot_dir, gk, s, "poe"), color)
            ax4_poe_last = ax4_poe

            if ci == 0:
                ax4_mono.set_ylabel("mono\n(joint)", fontsize=6.5, rotation=0,
                                    ha="right", va="center", labelpad=4, color="#555")
                poe_lbl = (f"PoE\n({mp:.2f}±{sp_:.2f})" if not np.isnan(mp) else "PoE")
                ax4_poe.set_ylabel(poe_lbl, fontsize=6.5, rotation=0,
                                   ha="right", va="center", labelpad=4, color=color)

        if ax4_poe_last is not None:
            ax4_poe_last.set_xlabel(_FAILURE_MODE.get(gk, ""), fontsize=6.5, color=color, labelpad=3)

        # Seed sheet panel title
        fig.axes[-(len(seeds) * 2)].set_title(
            "endpoints across 5 seeds — same seed per column",
            fontsize=7.0, pad=3, color="#333",
        )

    fig.suptitle(
        "Mechanistic summary: G1 Co-occurrence (left) vs G6 Coherent Collision (right)\n"
        "Row 1: P(A∧B) attention filmstrip  ·  "
        "Row 2: interaction burden Γ_t^ref  ·  "
        "Row 3: score basin slice  ·  "
        "Row 4: mono vs PoE endpoints across seeds",
        fontsize=10, fontweight="bold", y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oracle-ts",        required=True)
    ap.add_argument("--group-summary",    required=True)
    ap.add_argument("--pair-summary",          required=True)
    ap.add_argument("--pair-summary-fallback", default=None,
                    help="Secondary pair-summary JSON to try for groups missing from primary")
    ap.add_argument("--score-disagree",   required=True)
    ap.add_argument("--landscape-g1g2g3", required=True)
    ap.add_argument("--landscape-g4g5g6", required=True)
    ap.add_argument("--pilot-dir",        default=None)
    ap.add_argument("--output-dir",       required=True)
    ap.add_argument("--seed",             type=int, default=42)
    ap.add_argument("--model-id",         default="stabilityai/stable-diffusion-xl-base-1.0",
                    help="SDXL model ID for VAE decode (used for attention overlay). "
                         "Requires GPU. Omit to skip composite overlay.")
    ap.add_argument("--device",           default="cuda")
    ap.add_argument("--no-vae",           action="store_true",
                    help="Skip VAE loading; show plain attention heatmaps.")
    return ap.parse_args()


def main() -> None:
    args    = parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot   = Path(args.pilot_dir).expanduser().resolve() if args.pilot_dir else None

    print("Loading group summary curves …")
    group_curves = load_group_curves(Path(args.group_summary))
    print(f"  {len(group_curves)} groups")

    print("Loading proxy curves …")
    proxy_curves = load_proxy_curves(Path(args.oracle_ts))

    print("Loading noise floor …")
    noise_floor = load_noise_floor_curves(Path(args.score_disagree))

    print("Loading score landscapes …")
    ls_g1g2g3 = _load_json(Path(args.landscape_g1g2g3))
    ls_g4g5g6 = _load_json(Path(args.landscape_g4g5g6))
    landscapes = {}
    for gk in FOCUS_GROUPS:
        for ls in (ls_g1g2g3, ls_g4g5g6):
            g = ls.get("groups", {}).get(gk)
            if g:
                landscapes[gk] = {
                    "alphas":          g["slice_1d"]["alphas"],
                    "oracle_residual": g["slice_1d"]["oracle_residual_l2"],
                    "displacement_l2": g.get("displacement_l2", 0.0),
                }
                break

    print("Loading joint correctness stats …")
    jc_stats = {}
    pair_path = Path(args.pair_summary)
    # Also try the raw pair_summary as fallback for groups missing from bridge
    fallback_paths = []
    if args.pair_summary_fallback:
        fallback_paths.append(Path(args.pair_summary_fallback))
    for gk in FOCUS_GROUPS:
        jc_stats[gk] = load_joint_correctness(pair_path, gk)
        # Fallback: try secondary path if primary returned nans
        if np.isnan(jc_stats[gk]["mean_poe"]):
            for fb_path in fallback_paths:
                fb_stats = load_joint_correctness(fb_path, gk)
                if not np.isnan(fb_stats["mean_poe"]):
                    jc_stats[gk] = fb_stats
                    break
        print(f"  {GROUP_SHORT_LABEL_BY_KEY[gk].replace(chr(10),' ')}: "
              f"PoE={jc_stats[gk]['mean_poe']:.3f}±{jc_stats[gk]['std_poe']:.3f}  "
              f"Mono={jc_stats[gk]['mean_mono']:.3f}±{jc_stats[gk]['std_mono']:.3f}")

    vae = None
    device = args.device
    if not args.no_vae and pilot is not None:
        # Check if any latent source exists (per-step files OR trajectory npy)
        _c1, _c2 = _REP_PAIRS[FOCUS_GROUPS[0]]
        _slug = qualitative_pair_slug(_c1, _c2)
        _pair_dir = pilot / f"seed_{args.seed}" / FOCUS_GROUPS[0] / _slug
        _has_latents = (
            (_pair_dir / "grid_assets" / "attention" / "monolithic_step_00_latent.npy").exists()
            or (_pair_dir / "grid_assets" / "trajectory_flat_monolithic.npy").exists()
        )
        # Also check G6 (the focus group that already has attention files)
        _c1b, _c2b = _REP_PAIRS[FOCUS_GROUPS[1]]
        _slugb = qualitative_pair_slug(_c1b, _c2b)
        _pair_dir_b = pilot / f"seed_{args.seed}" / FOCUS_GROUPS[1] / _slugb
        _has_latents = _has_latents or (
            (_pair_dir_b / "grid_assets" / "trajectory_flat_monolithic.npy").exists()
        )
        if _has_latents:
            print(f"Loading VAE from {args.model_id} for composite overlay …")
            import torch
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae",
                                                torch_dtype=torch.float32).to(device)
            vae.eval()
        else:
            print("  No latent files found — skipping VAE load.")

    render(
        group_curves=group_curves,
        proxy_curves=proxy_curves,
        noise_floor=noise_floor,
        landscapes=landscapes,
        jc_stats=jc_stats,
        pilot_dir=pilot,
        out_path=out_dir / "plot_mechanistic_summary_pair.png",
        seed=args.seed,
        vae=vae,
        device=device,
    )


if __name__ == "__main__":
    main()
