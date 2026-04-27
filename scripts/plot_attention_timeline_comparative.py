#!/usr/bin/env python3
"""
3-group comparative attention timeline: G1 (co-occurrence), G5 (prior entanglement), G6 (collision).

For each group, shows how the cross-attention maps for the two concept tokens evolve
across 11 evenly-spaced denoising timesteps, run on the monolithic P(A∧B) prompt.

Two operating modes:
  --mode offline  Load precomputed attention .npy snapshots from grid_assets/attention/
                  in pair directories. Skips groups where snapshots are missing.
  --mode online   Run live SDXL UNet forward passes with attention hooks to capture maps.
                  Requires --model-id and a GPU.

Figure layout:
  3 groups × 2 token-rows per group × 11 timestep columns
  + small sub-axis below each group showing ρ_t (spatial attention correlation)
  + right column: PoE endpoint image with coloured border

Additional annotations per group row:
  Γ^ref AUC and CLIP gap from pair-summary JSON (if --pair-summary provided)
  Vertical dashed line at onset step (if --onset-json provided)

Ported attention infrastructure from:
  eccv2026/scripts/visualize_attention_maps.py  (run_denoising_with_attention_capture,
    ConditionAttentionData, StepAttentionSnapshot, composite_attn_over_image,
    decode_latent, _norm_map, _snapshot_map_for_group)
  eccv2026/scripts/plots/attention_utils.py  (SDXLAttentionStore, register_hooks,
    capture_attention_at_step, aggregate_cross_attn, token_attn_map, get_token_groups)

Usage — offline mode (no GPU needed if .npy snapshots exist):
  python scripts/plot_attention_timeline_comparative.py \\
      --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
      --output-dir paper/figures \\
      --mode offline

Usage — online mode (GPU required):
  python scripts/plot_attention_timeline_comparative.py \\
      --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
      --output-dir paper/figures \\
      --mode online \\
      --model-id stabilityai/stable-diffusion-xl-base-1.0 \\
      --seed 42
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# Attention utils ported from eccv2026
sys.path.insert(0, str(Path(__file__).resolve().parent / "plots"))
from attention_utils import (
    SDXLAttentionStore,
    capture_attention_at_step,
    aggregate_cross_attn,
    token_attn_map,
    get_token_groups,
    CONDITION_COLORS,
)

GROUP_LABEL_BY_KEY = {s["key"]: s["label"] for s in GROUP_SPECS}
_REP_PAIRS         = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

# Groups and tokens for the three-group comparative panel
COMPARE_GROUPS = [
    {
        "group_key":  "group1_cooccurrence",
        "rep_pair":   ("a butterfly", "a flower meadow"),
        "tokens_a":   ["butterfly"],
        "tokens_b":   ["flower", "meadow"],
        "mono_prompt": "a butterfly and a flower meadow",
    },
    {
        "group_key":  "group5_concept_prior_entanglement",
        "rep_pair":   ("fluffy", "a stone"),
        "tokens_a":   ["fluffy"],
        "tokens_b":   ["stone"],
        "mono_prompt": "fluffy and a stone",
    },
    {
        "group_key":  "group6_coherent_collision",
        "rep_pair":   ("a cat", "a dog"),
        "tokens_a":   ["cat"],
        "tokens_b":   ["dog"],
        "mono_prompt": "a cat and a dog",
    },
]

N_TIMELINE_STEPS = 11   # 100%T, 90%T, …, 0%T


# ---------------------------------------------------------------------------
# Data structures (ported from eccv2026)
# ---------------------------------------------------------------------------

@dataclass
class StepAttentionSnapshot:
    step_index: int
    timestep:   int
    cross_attn_map: np.ndarray   # (attn_res, attn_res, seq_len)
    latent: Optional[np.ndarray] = None


@dataclass
class ConditionAttentionData:
    condition:              str
    snapshots:              List[StepAttentionSnapshot] = field(default_factory=list)
    concept_a_mass_per_step: List[float] = field(default_factory=list)
    concept_b_mass_per_step: List[float] = field(default_factory=list)
    timesteps:              List[int]   = field(default_factory=list)
    full_maps_per_step:     List[np.ndarray] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Attention image helpers (ported from eccv2026)
# ---------------------------------------------------------------------------

def _norm_map(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _snapshot_map_for_group(
    snap: Optional[StepAttentionSnapshot],
    token_group: List[int],
    attn_res: int,
) -> np.ndarray:
    if snap is None or not token_group:
        return np.zeros((attn_res, attn_res), dtype=np.float32)
    valid = [idx for idx in token_group if 0 < idx < snap.cross_attn_map.shape[2]]
    if not valid:
        return np.zeros((attn_res, attn_res), dtype=np.float32)
    return snap.cross_attn_map[:, :, valid].mean(axis=2)


def composite_attn_over_image(
    image_rgb: np.ndarray,
    attn_map: np.ndarray,
    alpha: float = 0.55,
    cmap_name: str = "hot",
) -> np.ndarray:
    from PIL import Image as _PIL
    H, W = image_rgb.shape[:2]
    attn_pil = _PIL.fromarray((attn_map * 255).astype(np.uint8), mode="L")
    attn_up  = np.array(attn_pil.resize((W, H), _PIL.BILINEAR)) / 255.0
    cmap     = plt.get_cmap(cmap_name)
    heat_rgb = (cmap(attn_up) * 255).astype(np.uint8)[:, :, :3]
    out = alpha * heat_rgb.astype(float) + (1 - alpha) * image_rgb.astype(float)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Offline snapshot loader
# ---------------------------------------------------------------------------

def _load_offline_snapshots(
    pilot_dir: Path,
    group_key: str,
    seed: int,
    group_cfg: dict,
    n_steps: int = N_TIMELINE_STEPS,
) -> Optional[ConditionAttentionData]:
    """Try to load precomputed .npy attention snapshots from pair grid_assets."""
    c1, c2  = group_cfg["rep_pair"]
    slug    = qualitative_pair_slug(c1, c2)
    pair_dir = pilot_dir / f"seed_{seed}" / group_key / slug
    attn_dir = pair_dir / "grid_assets" / "attention"
    if not attn_dir.exists():
        return None

    # Expect files named: monolithic_step_{i:02d}_attn.npy  and optionally _latent.npy
    cdata = ConditionAttentionData(condition="monolithic")
    step_files = sorted(attn_dir.glob("monolithic_step_*_attn.npy"))
    if not step_files:
        return None

    total_steps = 50
    # Pick n_steps evenly spaced indices
    indices = [int(round(i * (total_steps - 1) / (n_steps - 1))) for i in range(n_steps)]

    for f in step_files:
        parts = f.stem.split("_")
        try:
            step_idx = int(parts[parts.index("step") + 1])
        except (ValueError, IndexError):
            continue
        if step_idx not in indices:
            continue
        attn_arr = np.load(str(f))  # (res, res, seq_len)
        latent_f = f.parent / f.name.replace("_attn.npy", "_latent.npy")
        latent   = np.load(str(latent_f)) if latent_f.exists() else None
        cdata.snapshots.append(StepAttentionSnapshot(
            step_index=step_idx,
            timestep=int(round(981 - step_idx * (981 / (total_steps - 1)))),
            cross_attn_map=attn_arr,
            latent=latent,
        ))
        cdata.timesteps.append(step_idx)

    if not cdata.snapshots:
        return None

    cdata.snapshots.sort(key=lambda s: s.step_index)
    return cdata


# ---------------------------------------------------------------------------
# Online capture (requires SDXL loaded)
# ---------------------------------------------------------------------------

def _run_online_capture(
    group_cfg: dict,
    model_id: str,
    seed: int,
    n_steps: int = N_TIMELINE_STEPS,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    attn_res: int = 16,
    device: str = "cuda",
    dtype_str: str = "float16",
) -> Optional[ConditionAttentionData]:
    """Capture monolithic attention maps online using diffusers SDXL."""
    import torch
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler

    dtype = torch.float16 if dtype_str == "float16" else torch.float32
    print(f"  Loading SDXL model {model_id} …")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id, torch_dtype=dtype, use_safetensors=True,
    ).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(50)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    text_encoder_2 = pipe.text_encoder_2
    tokenizer_2 = pipe.tokenizer_2
    unet = pipe.unet
    vae  = pipe.vae

    mono_prompt = group_cfg["mono_prompt"]
    tokens_a    = group_cfg["tokens_a"]
    tokens_b    = group_cfg["tokens_b"]

    # Encode
    @torch.no_grad()
    def _encode(prompt):
        tok_out = tokenizer(
            [prompt], padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        tok_out2 = tokenizer_2(
            [prompt], padding="max_length", max_length=tokenizer_2.model_max_length,
            truncation=True, return_tensors="pt",
        )
        emb1 = text_encoder(tok_out.input_ids.to(device))[0]
        emb2_out = text_encoder_2(tok_out2.input_ids.to(device), output_hidden_states=True)
        emb2 = emb2_out.hidden_states[-2]
        pooled = emb2_out[0]
        enc   = torch.cat([emb1, emb2], dim=-1)
        add_kw = {
            "text_embeds": pooled,
            "time_ids": torch.tensor([[height, width, 0, 0, height, width]],
                                     dtype=dtype, device=device),
        }
        return enc, add_kw

    @torch.no_grad()
    def _encode_uncond():
        return _encode("")

    mono_emb,  mono_kw  = _encode(mono_prompt)
    uncond_emb, uncond_kw = _encode_uncond()

    # Token positions for monolithic prompt
    token_groups_a = get_token_groups(tokenizer, mono_prompt, tokens_a)
    token_groups_b = get_token_groups(tokenizer, mono_prompt, tokens_b)

    # Evenly-spaced snapshot steps
    total = len(pipe.scheduler.timesteps)
    snapshot_indices = set(int(round(i * (total - 1) / (n_steps - 1))) for i in range(n_steps))

    torch.manual_seed(seed)
    latents = torch.randn(1, unet.config.in_channels, height // 8, width // 8,
                          dtype=dtype, device=device)

    cdata = ConditionAttentionData(condition="monolithic")

    for i, t in enumerate(pipe.scheduler.timesteps):
        lmi   = pipe.scheduler.scale_model_input(latents, t)
        store = capture_attention_at_step(unet, lmi, t, mono_emb, added_cond_kwargs=mono_kw)

        if i in snapshot_indices:
            agg_map = aggregate_cross_attn(store, res=attn_res).numpy()
            cdata.snapshots.append(StepAttentionSnapshot(
                step_index=i,
                timestep=int(t.item()),
                cross_attn_map=agg_map,
                latent=latents.float().cpu().numpy(),
            ))
            cdata.timesteps.append(i)

        # Actual step
        with torch.no_grad():
            n_uncond = unet(lmi, t, encoder_hidden_states=uncond_emb,
                            added_cond_kwargs=uncond_kw).sample
            n_cond   = unet(lmi, t, encoder_hidden_states=mono_emb,
                            added_cond_kwargs=mono_kw).sample
            n_pred   = n_uncond + guidance_scale * (n_cond - n_uncond)
        latents = pipe.scheduler.step(n_pred, t, latents).prev_sample

    cdata.snapshots.sort(key=lambda s: s.step_index)
    del pipe
    import gc; gc.collect()
    if "cuda" in device:
        torch.cuda.empty_cache()
    return cdata


# ---------------------------------------------------------------------------
# ρ_t computation
# ---------------------------------------------------------------------------

def compute_rho_t(
    snapshots: List[StepAttentionSnapshot],
    token_groups_a: List[List[int]],
    token_groups_b: List[List[int]],
    attn_res: int = 16,
) -> Tuple[List[int], List[float]]:
    """
    ρ_t = spatial correlation between concept-A and concept-B attention maps.
    High ρ = both tokens attending to same spatial regions (competition / collision).
    Low ρ = spatially separated (successful layout).
    """
    steps, rhos = [], []
    for snap in snapshots:
        map_a = _snapshot_map_for_group(snap, token_groups_a[0] if token_groups_a else [], attn_res)
        map_b = _snapshot_map_for_group(snap, token_groups_b[0] if token_groups_b else [], attn_res)
        fa, fb = map_a.flatten(), map_b.flatten()
        if fa.std() > 1e-8 and fb.std() > 1e-8:
            rho = float(np.corrcoef(fa, fb)[0, 1])
        else:
            rho = 0.0
        steps.append(snap.step_index)
        rhos.append(rho)
    return steps, rhos


# ---------------------------------------------------------------------------
# Pair-level annotations from JSON
# ---------------------------------------------------------------------------

def _load_pair_annotations(pair_summary_path: Optional[Path]) -> dict[tuple[str, str], dict]:
    """Returns {(group_key, pair_slug): {gamma_ref_uniform, ...}}."""
    if pair_summary_path is None or not pair_summary_path.exists():
        return {}
    records = json.loads(pair_summary_path.read_text())
    out = {}
    for r in records:
        gk   = r.get("taxonomy_group_key")
        slug = r.get("pair_slug")
        if gk and slug:
            out[(gk, slug)] = r
    return out


def _load_onset(onset_json: Optional[Path]) -> dict[str, int]:
    if onset_json is None or not onset_json.exists():
        return {}
    data = json.loads(onset_json.read_text())
    return {gk: v.get("onset") for gk, v in data.items() if v.get("onset") is not None}


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(
    group_attention: dict[str, Optional[ConditionAttentionData]],
    group_cfgs: list[dict],
    pilot_dir: Optional[Path],
    pair_annotations: dict,
    onset_map: dict[str, int],
    out_path: Path,
    seed: int = 42,
    attn_res: int = 16,
) -> None:
    n_groups   = len(group_cfgs)
    n_cols_attn = N_TIMELINE_STEPS
    # Figure: each group gets 3 sub-rows: token_a map, token_b map, ρ_t curve
    # Plus right endpoint column
    fig = plt.figure(figsize=(22, 3.8 * n_groups))
    fig.patch.set_facecolor("white")

    outer = gridspec.GridSpec(n_groups, 1, figure=fig, hspace=0.35)

    for gi, cfg in enumerate(group_cfgs):
        gk    = cfg["group_key"]
        color = GROUP_COLOR_BY_KEY[gk]
        short = GROUP_SHORT_LABEL_BY_KEY[gk].replace("\n", " ")
        cdata = group_attention.get(gk)
        tokens_a = cfg["tokens_a"]
        tokens_b = cfg["tokens_b"]

        # Sub-grid: 3 rows (token_a, token_b, rho) × (n_cols_attn + 1 for endpoint)
        inner = gridspec.GridSpecFromSubplotSpec(
            3, n_cols_attn + 1,
            subplot_spec=outer[gi],
            wspace=0.04, hspace=0.06,
            width_ratios=[1.0] * n_cols_attn + [1.2],
        )

        # Group label
        fig.text(0.01, 0.5, short, transform=fig.transFigure, fontsize=9,
                 va="center", ha="left", color=color, fontweight="bold",
                 clip_on=False)

        if cdata is None or not cdata.snapshots:
            # No data — fill with placeholder
            ax = fig.add_subplot(inner[0, :n_cols_attn])
            ax.axis("off")
            ax.text(0.5, 0.5, "No attention data available for this group",
                    ha="center", va="center", fontsize=10, transform=ax.transAxes, color="#888")
            continue

        mono_prompt = cfg["mono_prompt"]
        # We need a tokenizer to get token groups — try to import or use stored indices
        # For rendering we use pre-stored snapshots, so token group indices must be reconstructed
        # We'll use position-based fallback: token 1 for first word, token 2 for second
        # (works for simple single-word prompts like "butterfly", "cat", "dog")
        try:
            # Try to get tokenizer from diffusers without loading full model
            from transformers import CLIPTokenizer
            _tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
            token_groups_a = get_token_groups(_tok, mono_prompt, tokens_a)
            token_groups_b = get_token_groups(_tok, mono_prompt, tokens_b)
        except Exception:
            # Fallback: manually set positions based on prompt structure
            token_groups_a = [[1]]  # First content token
            token_groups_b = [[2]]  # Second content token

        snap_by_step = {s.step_index: s for s in cdata.snapshots}
        sorted_snaps = sorted(cdata.snapshots, key=lambda s: s.step_index)
        total_steps = 50

        # Compute ρ_t
        rho_steps, rho_vals = compute_rho_t(sorted_snaps, token_groups_a, token_groups_b, attn_res)

        for ci, snap in enumerate(sorted_snaps):
            frac = 1.0 - snap.step_index / max(total_steps - 1, 1)
            col_title = f"{frac:.0%}T"

            for row_i, (token_groups, color_key, tok_name) in enumerate([
                (token_groups_a, "solo_a", tokens_a[0]),
                (token_groups_b, "solo_b", tokens_b[0]),
            ]):
                ax = fig.add_subplot(inner[row_i, ci])
                raw = _snapshot_map_for_group(snap, token_groups[0] if token_groups else [], attn_res)
                if np.any(raw):
                    normed = _norm_map(raw)
                    ax.imshow(normed, cmap="hot", vmin=0, vmax=1,
                              aspect="equal", interpolation="nearest")
                else:
                    ax.imshow(np.zeros((attn_res, attn_res)), cmap="hot",
                              vmin=0, vmax=1, aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor(CONDITION_COLORS.get(color_key, "#888"))
                    sp.set_linewidth(1.2)
                    sp.set_visible(True)
                if ci == 0:
                    ax.set_ylabel(tok_name, fontsize=7.5, rotation=0,
                                  ha="right", va="center", labelpad=3,
                                  color=CONDITION_COLORS.get(color_key, "#888"))
                if row_i == 0:
                    ax.set_title(col_title, fontsize=6.5, pad=2)

                # Onset marker
                onset = onset_map.get(gk)
                if onset is not None and snap.step_index == onset:
                    for sp in ax.spines.values():
                        sp.set_edgecolor("#ffcc00")
                        sp.set_linewidth(2.5)

        # Row 3: ρ_t curve
        ax_rho = fig.add_subplot(inner[2, :n_cols_attn])
        if rho_steps:
            ax_rho.plot(rho_steps, rho_vals, color=color, lw=1.5)
            ax_rho.axhline(0, color="#aaaaaa", lw=0.6, ls=":")
            ax_rho.fill_between(rho_steps, 0, rho_vals,
                                where=np.array(rho_vals) > 0,
                                alpha=0.18, color=color)
        ax_rho.set_xlim(0, total_steps - 1)
        ax_rho.set_ylim(-0.5, 1.0)
        ax_rho.set_ylabel("ρ_t", fontsize=7, rotation=0, ha="right", va="center", labelpad=3)
        ax_rho.set_yticks([-0.2, 0, 0.5, 1.0])
        ax_rho.set_yticklabels(["-0.2", "0", "0.5", "1.0"], fontsize=6)
        ax_rho.tick_params(axis="x", labelsize=6)
        for sp in ["top", "right"]: ax_rho.spines[sp].set_visible(False)

        # Right column: PoE endpoint image
        ax_img = fig.add_subplot(inner[:2, n_cols_attn])
        c1, c2 = _REP_PAIRS[gk]
        slug   = qualitative_pair_slug(c1, c2)
        poe_path = (pilot_dir / f"seed_{seed}" / gk / slug / "poe.png") if pilot_dir else None
        if poe_path and poe_path.exists():
            ax_img.imshow(plt.imread(str(poe_path)))
        else:
            ax_img.set_facecolor("#dddddd")
            ax_img.text(0.5, 0.5, "PoE", ha="center", va="center",
                        fontsize=9, transform=ax_img.transAxes)
        ax_img.set_xticks([]); ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(3.0); sp.set_visible(True)
        ax_img.set_title("PoE\noutput", fontsize=7, pad=3, color=color)

        # Annotation: Γ^ref AUC and CLIP gap
        ann_rec = pair_annotations.get((gk, slug))
        if ann_rec:
            gamma = ann_rec.get("gamma_ref_uniform")
            sg    = ann_rec.get("semantic_gap")
            ann_txt = ""
            if gamma is not None: ann_txt += f"Γ^ref={gamma:.0f}"
            if sg    is not None: ann_txt += f"  Δsem={sg:.3f}"
            if ann_txt:
                ax_img.set_xlabel(ann_txt, fontsize=6.5, labelpad=2)

    fig.suptitle(
        "Cross-attention timelines: G1 (co-occurrence) vs G5 (entanglement) vs G6 (collision)\n"
        "Rows: token attention heatmaps across denoising + ρ_t (spatial attention correlation)\n"
        "High ρ_t = concepts compete for same spatial regions",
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
    ap.add_argument("--pilot-dir",     default=None)
    ap.add_argument("--output-dir",    required=True)
    ap.add_argument("--mode",          choices=["offline", "online"], default="offline")
    ap.add_argument("--model-id",      default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--oracle-ts",     default=None,
                    help="oracle_gap_timeseries.json (unused in rendering but reserved)")
    ap.add_argument("--pair-summary",  default=None,
                    help="reference_gap_pair_summary.json for Γ^ref / semantic gap annotations")
    ap.add_argument("--onset-json",    default=None,
                    help="temporal_gap_summary_fixed.json for onset step markers")
    ap.add_argument("--attn-res",      type=int, default=16)
    ap.add_argument("--device",        default="cuda")
    ap.add_argument("--dtype",         default="float16")
    return ap.parse_args()


def main() -> None:
    args    = parse_args()
    pilot   = Path(args.pilot_dir).expanduser().resolve() if args.pilot_dir else None
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_ann  = _load_pair_annotations(Path(args.pair_summary) if args.pair_summary else None)
    onset_map = _load_onset(Path(args.onset_json) if args.onset_json else None)

    group_attention: dict[str, Optional[ConditionAttentionData]] = {}

    for cfg in COMPARE_GROUPS:
        gk = cfg["group_key"]
        print(f"\nProcessing {gk} …")

        if args.mode == "offline" and pilot is not None:
            cdata = _load_offline_snapshots(pilot, gk, args.seed, cfg)
            if cdata:
                print(f"  Loaded {len(cdata.snapshots)} snapshots offline")
            else:
                print(f"  No offline snapshots found — group will be skipped in figure")
        elif args.mode == "online":
            print(f"  Capturing attention online (seed={args.seed}) …")
            cdata = _run_online_capture(
                cfg, args.model_id, args.seed,
                guidance_scale=7.5, height=512, width=512,
                attn_res=args.attn_res, device=args.device, dtype_str=args.dtype,
            )
            if cdata:
                print(f"  Captured {len(cdata.snapshots)} snapshots")
        else:
            cdata = None

        group_attention[gk] = cdata

    render(
        group_attention=group_attention,
        group_cfgs=COMPARE_GROUPS,
        pilot_dir=pilot,
        pair_annotations=pair_ann,
        onset_map=onset_map,
        out_path=out_dir / "plot_attention_timeline_comparative.png",
        seed=args.seed,
        attn_res=args.attn_res,
    )


if __name__ == "__main__":
    main()
