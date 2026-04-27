#!/usr/bin/env python3
"""
Two-row mechanistic summary figure.

Row 1 — Attention filmstrip: G1 (left panel) and G6 (right panel), side by side.
  Each panel has 4 sub-rows × 11 timestep columns:
    Sub-row 0: Mono P(A∧B) → concept-A tokens  (hot / yellow–red cmap)
    Sub-row 1: Mono P(A∧B) → concept-B tokens  (cool / cyan–blue cmap)
    Sub-row 2: PoE pass-A  → concept-A tokens  (hot)
    Sub-row 3: PoE pass-B  → concept-B tokens  (hot)
  Row labels = concept name ("cat", "dog", etc.)
  When --vae is given, latents are VAE-decoded and heatmaps are overlaid.

Row 2 — Two curves only: G1 (blue) and G6 (red), Γ_t^ref mean ± SEM.
  Structural commitment window (steps 8–15) shaded and labelled.

Requires pre-computed attention arrays:
  <attn_dir>/monolithic_step_{i:02d}_attn.npy   (16,16,77)
  <attn_dir>/monolithic_step_{i:02d}_latent.npy (1,4,H,W)  — or trajectory fallback
  <attn_dir>/poe_a_step_{i:02d}_attn.npy        (16,16,77)
  <attn_dir>/poe_b_step_{i:02d}_attn.npy        (16,16,77)
  <pair_dir>/grid_assets/trajectory_flat_poe.npy (T+1, C*H*W)

Pre-compute PoE attention maps first (GPU):
  python scripts/compute_poe_attention_snapshots.py \\
      --pilot-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
      --seeds 42 --groups group1_cooccurrence group6_coherent_collision

Usage (CPU — heatmaps only):
  python scripts/plot_attention_gamma_figure.py \\
      --pilot-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
      --gap-json  results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json \\
      --seed 42 --output paper/figures/main/attention_gamma_figure.pdf

Usage (GPU — overlaid on decoded images):
  python scripts/plot_attention_gamma_figure.py \\
      --pilot-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
      --gap-json  results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json \\
      --seed 42 --vae stabilityai/stable-diffusion-xl-base-1.0 \\
      --output paper/figures/main/attention_gamma_figure.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import GROUP_SPECS, qualitative_pair_slug

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_COLS       = 11
TOTAL_STEPS  = 50
ATTN_RES     = 16
ATTN_ALPHA   = 0.72    # heatmap blend weight over the final rendered image

FILMSTRIP_GROUPS = ["group1_cooccurrence", "group6_coherent_collision"]

# Structural commitment window
COMMIT_LO = 8
COMMIT_HI = 15

_GROUP_COLOR  = {s["key"]: s["color"] for s in GROUP_SPECS}
_REP_PAIRS    = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

# Override G1 representative pair — duck×pond gives a cleaner foreground/background split
_FILMSTRIP_PAIR = {
    "group1_cooccurrence":       ("a butterfly", "a flower meadow"),
    "group6_coherent_collision": ("a cat", "a dog"),
}

_GROUP_CFG: dict[str, dict] = {
    "group1_cooccurrence": {
        "concept_a": "butterfly",
        "concept_b": "flower",
        "tokens_a": ["butterfly"],
        "tokens_b": ["flower"],
        "mono_prompt": "a butterfly and a flower meadow",
        "poe_prompt_a": "a butterfly",
        "poe_prompt_b": "a flower meadow",
    },
    "group6_coherent_collision": {
        "concept_a": "cat",
        "concept_b": "dog",
        "tokens_a": ["cat"],
        "tokens_b": ["dog"],
        "mono_prompt": "a cat and a dog",
        "poe_prompt_a": "a cat",
        "poe_prompt_b": "a dog",
    },
}

_PANEL_TITLE = {
    "group1_cooccurrence":       "G1 — Co-occurrence  (butterfly × flower meadow)",
    "group6_coherent_collision": "G6 — Coherent Collision  (cat × dog)",
}

# 4 sub-rows per panel
# row 0: mono → concept A  (hot)
# row 1: mono → concept B  (hot)
# row 2: PoE-A → concept A (hot)
# row 3: PoE-B → concept B (hot)
_ROW_CMAPS   = ["hot", "hot", "hot", "hot"]
_ROW_BORDERS = ["#2a9d8f", "#2a9d8f", "#c77dff", "#7b2d8b"]  # teal|teal|light-purple|dark-purple
_ROW_LABEL_IDX = [0, 1, 2, 3]   # row → which concept label to use (0=A, 1=B, 2=A, 3=B)
_CONCEPT_IDX    = [0, 1, 0, 1]  # 0=concept_a, 1=concept_b per row
_SOURCE         = ["mono", "mono", "poe_a", "poe_b"]
_LATENT_SRC     = ["mono", "mono", "poe",   "poe"]
_ROW_PREFIX     = ["Mono\n", "Mono\n", "PoE-A\n", "PoE-B\n"]

# Gamma curves to show in row 2
GAMMA_GROUPS = ["group1_cooccurrence", "group6_coherent_collision"]
GAMMA_COLORS = {"group1_cooccurrence": "#4878CF", "group6_coherent_collision": "#D7191C"}
GAMMA_LABELS = {"group1_cooccurrence": "G1 Co-occurrence", "group6_coherent_collision": "G6 Coherent Collision"}


# ---------------------------------------------------------------------------
# Token resolution
# ---------------------------------------------------------------------------

def _resolve_token_ids(prompt: str, hints: list[str]) -> list[int]:
    """0-based indices into the 77-length CLIP sequence (0 = BOS)."""
    try:
        from transformers import CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        ids_full = tok.encode(prompt)  # list including BOS/EOS
        ids = []
        for hint in hints:
            hint_ids = tok.encode(hint, add_special_tokens=False)
            for s in range(len(ids_full) - len(hint_ids)):
                if ids_full[s:s + len(hint_ids)] == hint_ids:
                    ids.extend(range(s, s + len(hint_ids)))
        return ids if ids else [1]
    except Exception:
        words = prompt.lower().split()
        ids = []
        for hint in hints:
            hw = hint.lower().split()
            for s in range(len(words) - len(hw) + 1):
                if words[s:s + len(hw)] == hw:
                    ids.extend(range(s + 1, s + 1 + len(hw)))
        return ids if ids else [1]


# ---------------------------------------------------------------------------
# Attention + latent helpers
# ---------------------------------------------------------------------------

def _snapshot_indices() -> list[int]:
    return [int(round(i * (TOTAL_STEPS - 1) / (N_COLS - 1))) for i in range(N_COLS)]


def _attn_map(attn: np.ndarray, token_ids: list[int]) -> np.ndarray:
    """Average (16,16,77) over token_ids → (16,16), percentile-normalised."""
    valid = [i for i in token_ids if 0 <= i < attn.shape[2]]
    raw = np.stack([attn[:, :, i] for i in valid], 0).mean(0).astype(np.float32) if valid \
          else attn.mean(-1).astype(np.float32)
    lo  = np.percentile(raw, 2)
    hi  = np.percentile(raw, 98)
    if hi - lo < 1e-8:
        return np.zeros_like(raw)
    return np.clip((raw - lo) / (hi - lo), 0, 1)


def _load_latent_flat(path: Path, step_idx: int) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    traj = np.load(str(path), mmap_mode="r")

    row_idx = step_idx
    if step_idx >= traj.shape[0] and traj.shape[0] == N_COLS:
        indices = _snapshot_indices()
        row_idx = indices.index(step_idx) if step_idx in indices else int(
            np.argmin(np.abs(np.asarray(indices) - step_idx))
        )

    if row_idx >= traj.shape[0]:
        return None
    flat = traj[row_idx].astype(np.float32)
    c = 4; hw = flat.shape[0] // c; s = int(round(hw ** 0.5))
    return flat.reshape(1, c, s, s)


def _decode_latent(vae, latent_np: np.ndarray, device, dtype) -> np.ndarray:
    import torch
    with torch.no_grad():
        lat = torch.from_numpy(latent_np).to(device=device, dtype=dtype)
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        decoded = vae.decode(lat / vae.config.scaling_factor + shift).sample
    img = decoded[0].float().cpu().numpy()
    img = np.clip((img * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))


def _composite(image_rgb: np.ndarray, attn_map: np.ndarray,
                cmap_name: str = "hot", alpha: float = ATTN_ALPHA) -> np.ndarray:
    """Blend heatmap (cmap) over RGB image. Returns uint8 (H,W,3)."""
    from PIL import Image as _PIL
    H, W = image_rgb.shape[:2]
    attn_up = np.array(
        _PIL.fromarray((attn_map * 255).astype(np.uint8), "L").resize((W, H), _PIL.BILINEAR)
    ) / 255.0
    heat = (plt.get_cmap(cmap_name)(attn_up)[:, :, :3] * 255).astype(np.float32)
    out = alpha * heat + (1 - alpha) * image_rgb.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# GroupData
# ---------------------------------------------------------------------------

class GroupData:
    def __init__(self, group_key: str, seed: int, pilot_dir: Path,
                 vae=None, device="cpu", dtype=None):
        cfg      = _GROUP_CFG[group_key]
        c1, c2   = _FILMSTRIP_PAIR[group_key]
        slug     = qualitative_pair_slug(c1, c2)
        self.pair_dir  = pilot_dir / f"seed_{seed}" / group_key / slug
        self.attn_dir  = self.pair_dir / "grid_assets" / "attention"
        self.traj_mono = self.pair_dir / "grid_assets" / "trajectory_flat_monolithic.npy"
        self.traj_poe  = self.pair_dir / "grid_assets" / "trajectory_flat_poe.npy"

        self.tok = {
            "mono_a": _resolve_token_ids(cfg["mono_prompt"],  cfg["tokens_a"]),
            "mono_b": _resolve_token_ids(cfg["mono_prompt"],  cfg["tokens_b"]),
            "poe_a":  _resolve_token_ids(cfg["poe_prompt_a"], cfg["tokens_a"]),
            "poe_b":  _resolve_token_ids(cfg["poe_prompt_b"], cfg["tokens_b"]),
        }
        self.concept_a = cfg["concept_a"]
        self.concept_b = cfg["concept_b"]
        self.vae    = vae
        self.device = device
        self.dtype  = dtype
        self._img_cache: dict = {}

        # Warn early about missing files
        for name, path in [("traj_mono", self.traj_mono), ("traj_poe", self.traj_poe),
                            ("attn_dir", self.attn_dir)]:
            if not path.exists():
                print(f"  [warn] {group_key} seed={seed}: missing {name}: {path}")

    def _load_static_image(self, src: str) -> Optional[np.ndarray]:
        """Load final rendered PNG as static background (all steps share same image)."""
        fname = "monolithic.png" if src == "mono" else "poe.png"
        p = self.pair_dir / fname
        if not p.exists():
            print(f"  [warn] static fallback not found: {p}")
            return None
        img = plt.imread(str(p))  # float32 [0,1] RGBA or RGB
        if img.dtype != np.uint8:
            img = (img[:, :, :3] * 255).astype(np.uint8)
        else:
            img = img[:, :, :3]
        return img

    def _get_image(self, latent_src: str, step_idx: int) -> Optional[np.ndarray]:
        # Use the same final rendered image for ALL timesteps.
        # The reference screenshot style overlays the attention heatmap on the
        # final generated image, not the noisy latent at each step.
        # This makes early steps legible: you see which spatial region the model
        # is attending to, anchored to the final content.
        cache_key = latent_src  # shared across all step_idx
        if cache_key in self._img_cache:
            return self._img_cache[cache_key]

        img = None

        # Try final decoded latent (step 50 = clean) first
        if self.vae is not None:
            traj_path = self.traj_mono if latent_src == "mono" else self.traj_poe
            latent = _load_latent_flat(traj_path, TOTAL_STEPS - 1)  # last step = clean image
            if latent is not None:
                img = _decode_latent(self.vae, latent, self.device, self.dtype)

        # Fallback: static rendered PNG
        if img is None:
            img = self._load_static_image(latent_src)

        self._img_cache[cache_key] = img
        return img

    def get_row_cell(self, row_idx: int, step_idx: int):
        """Returns (attn_map (16,16), image_rgb or None, cmap_name)."""
        src      = _SOURCE[row_idx]      # "mono" | "poe_a" | "poe_b"
        lat_src  = _LATENT_SRC[row_idx]  # "mono" | "poe"
        cmap     = _ROW_CMAPS[row_idx]

        # Load attention
        if src == "mono":
            prefix = "monolithic"
        elif src == "poe_a":
            prefix = "poe_a"
        else:
            prefix = "poe_b"

        p = self.attn_dir / f"{prefix}_step_{step_idx:02d}_attn.npy"
        if p.exists():
            attn = np.load(str(p)).astype(np.float32)
            tok_key = "mono_a" if src == "mono" and row_idx == 0 else \
                      "mono_b" if src == "mono" and row_idx == 1 else \
                      "poe_a"  if src == "poe_a" else "poe_b"
            amap = _attn_map(attn, self.tok[tok_key])
        else:
            amap = np.zeros((ATTN_RES, ATTN_RES), dtype=np.float32)

        img = self._get_image(lat_src, step_idx)
        return amap, img, cmap


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_cell(ax, amap, img, cmap, border_color,
                 step_label=None, row_label=None, row_label_color="#555"):
    if img is not None:
        display = _composite(img, amap, cmap_name=cmap, alpha=ATTN_ALPHA)
        ax.imshow(display, aspect="equal", interpolation="bilinear")
    else:
        ax.imshow(amap, cmap=cmap, vmin=0, vmax=1,
                  aspect="equal", interpolation="bilinear")

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color); sp.set_linewidth(0.9); sp.set_visible(True)

    if step_label:
        ax.set_title(step_label, fontsize=5, pad=1.5, linespacing=1.2)
    if row_label:
        ax.set_ylabel(row_label, fontsize=6.5, rotation=90, va="center",
                      ha="right", labelpad=3, color=row_label_color,
                      fontweight="bold")


def draw_filmstrip_panel(fig, outer_cell, gdata: GroupData, title: str):
    indices = _snapshot_indices()
    n_rows  = 4
    n_cols  = len(indices)

    inner = gridspec.GridSpecFromSubplotSpec(
        n_rows, n_cols,
        subplot_spec=outer_cell,
        hspace=0.05, wspace=0.03,
    )

    # Row labels: concept name per sub-row
    row_labels = [
        gdata.concept_a,  # mono → A
        gdata.concept_b,  # mono → B
        gdata.concept_a,  # PoE-A → A
        gdata.concept_b,  # PoE-B → B
    ]
    # Divider labels (to mark mono vs PoE sections) — drawn only in col 0
    section_label = ["", "", "PoE", ""]  # small annotation above row 2

    for ci, si in enumerate(indices):
        noise_frac = 1.0 - si / max(TOTAL_STEPS - 1, 1)
        step_lbl   = f"{noise_frac:.0%}T\n(t={si})"

        for ri in range(n_rows):
            amap, img, cmap = gdata.get_row_cell(ri, si)
            ax = fig.add_subplot(inner[ri, ci])
            _render_cell(
                ax, amap, img, cmap,
                border_color    = _ROW_BORDERS[ri],
                step_label      = step_lbl if ri == 0 else None,
                row_label       = row_labels[ri] if ci == 0 else None,
                row_label_color = _ROW_BORDERS[ri],
            )

    # Section divider: thin horizontal line between rows 1 and 2
    # Draw a subtle separator as a figure-level annotation on the outer cell axes
    ax_sep = fig.add_subplot(outer_cell)
    ax_sep.set_visible(False)
    # "Mono" label top-left, "PoE" label at the 2/4 row boundary
    ax_sep.text(-0.01, 1.0, "Mono", transform=ax_sep.transAxes,
                fontsize=6.5, color="#2a9d8f", va="top", ha="right",
                fontweight="bold", rotation=90)
    ax_sep.text(-0.01, 0.48, "PoE", transform=ax_sep.transAxes,
                fontsize=6.5, color="#a050cc", va="top", ha="right",
                fontweight="bold", rotation=90)

    # Panel title
    ax_sep.text(0.5, 1.03, title, transform=ax_sep.transAxes,
                ha="center", va="bottom", fontsize=8, fontweight="bold")


# ---------------------------------------------------------------------------
# Gamma row
# ---------------------------------------------------------------------------

def draw_gamma_row(ax, gap_json_path: Path):
    gamma_data = json.loads(gap_json_path.read_text())

    ax.axvspan(COMMIT_LO, COMMIT_HI, color="#d8d8d8", alpha=0.65, zorder=0)
    ax.text(
        (COMMIT_LO + COMMIT_HI) / 2, 1.01,
        "structure\nformation",
        transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", fontsize=7, color="#555",
        linespacing=1.2,
    )

    for rec in gamma_data:
        gk = rec["taxonomy_group_key"]
        if gk not in GAMMA_GROUPS:
            continue
        curve = rec.get("gamma_t_ref_curve", [])
        steps = np.array([pt["step"] for pt in curve])
        means = np.array([pt["gamma_t_ref_mean"] for pt in curve])
        sems  = np.array([pt["gamma_t_ref_sem"]  for pt in curve])
        color = GAMMA_COLORS[gk]
        label = GAMMA_LABELS[gk]
        ax.plot(steps, means, color=color, lw=2.2, label=label, zorder=3)
        ax.fill_between(steps, means - sems, means + sems,
                        color=color, alpha=0.18, zorder=2)

    ax.set_xlim(0, TOTAL_STEPS - 1)
    ax.set_xlabel("Denoising step  (0 = pure noise → 49 = clean)", fontsize=8)
    ax.set_ylabel(r"$\Gamma_t^{\mathrm{ref}}$", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.85, edgecolor="#cccccc")
    ax.set_title(
        r"$\Gamma_t^{\mathrm{ref}}$ interaction burden — G1 vs G6",
        fontsize=8, pad=4,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_figure(pilot_dir: Path, gap_json: Path, seed: int,
                 output_path: Path, vae_model_id: Optional[str] = None):
    vae = None; device = "cpu"; dtype = None

    if vae_model_id:
        import torch
        from diffusers import AutoencoderKL
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float32
        print(f"Loading VAE from {vae_model_id} …")
        vae = AutoencoderKL.from_pretrained(
            vae_model_id, subfolder="vae", torch_dtype=dtype,
        ).to(device)
        vae.eval()

    gdatas = {
        gk: GroupData(gk, seed, pilot_dir, vae=vae, device=device, dtype=dtype)
        for gk in FILMSTRIP_GROUPS
    }

    fig = plt.figure(figsize=(15, 7.5))
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[4, 1.6], hspace=0.38)

    film_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.07)
    for pi, gk in enumerate(FILMSTRIP_GROUPS):
        draw_filmstrip_panel(fig, film_gs[pi], gdatas[gk], title=_PANEL_TITLE[gk])

    ax_g = fig.add_subplot(outer[1])
    draw_gamma_row(ax_g, gap_json)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, bbox_inches="tight")
    print(f"Saved → {output_path}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--gap-json",  required=True)
    ap.add_argument("--seed",      type=int, default=42)
    ap.add_argument("--vae",       default=None,
                    help="HuggingFace model ID for VAE decoding. "
                         "Omit for pure heatmaps (CPU-safe).")
    ap.add_argument("--output",    default="paper/figures/main/attention_gamma_figure.pdf")
    args = ap.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    gap_json  = Path(args.gap_json).expanduser().resolve()
    out_path  = Path(args.output)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent.parent / out_path

    build_figure(pilot_dir, gap_json, args.seed, out_path, args.vae)


if __name__ == "__main__":
    main()
