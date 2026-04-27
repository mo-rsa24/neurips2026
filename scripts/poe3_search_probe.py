"""poe3_search_probe.py
======================
Search for c* prompts that recover the PoE-2 interaction gap without naming
"cat" or "dog".

Runs poe3_correction_probe over 4 prompt directions (32 candidates total):

  Direction 1 — Pure spatial/compositional tokens
  Direction 2 — Photography / scene-composition captions
  Direction 3 — Negation of single-subject collapse
  Direction 4 — Abstract co-existence vocabulary

Results land in:
  <output-dir>/results.json          (ranked by gap reduction)
  <output-dir>/poe3_NN_<slug>.png    (one image per candidate)
  <output-dir>/search_ranking.pdf/png (bar chart)

Usage:
    cd /home-mscluster/mmolefe/Playground/PhD/neurips2026
    CUDA_VISIBLE_DEVICES=0 python -m scripts.poe3_search_probe \\
        --pair-dir /datasets/mmolefe/neurips2026/pilot_5seeds/seed_42/group6_coherent_collision/a_cat__x__a_dog \\
        --output-dir /datasets/mmolefe/neurips2026/poe3_correction_probe/cat_x_dog/seed_42/search \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── 4 search directions ────────────────────────────────────────────────────

DIRECTION_1_SPATIAL = [
    # Pure layout tokens — no subject identity at all
    "side by side",
    "left and right",
    "a split composition",
    "two subjects",
    "a diptych",
    "a pair",
    "both",
    "together with",
]

DIRECTION_2_PHOTOGRAPHY = [
    # Scene / camera-composition captions from image-text training data
    "a portrait of two",
    "two animals in the same frame",
    "a wide shot with two creatures",
    "full body shot of two",
    "a scene with two distinct beings",
    "two living things sharing the frame",
    "a photograph of two different animals",
    "two creatures in one image",
]

DIRECTION_3_NEGATION = [
    # Negate single-subject collapse without naming either animal
    "not alone",
    "accompanied",
    "with company",
    "a duo",
    "in pairs",
    "with a companion",
    "alongside another",
    "with something else",
]

DIRECTION_4_ABSTRACT = [
    # Abstract co-existence vocabulary
    "coexisting",
    "cohabiting",
    "companions",
    "roommates",
    "neighbors",
    "sharing space",
    "in the same place",
    "occupying the same scene",
]

ALL_SEARCH_PROMPTS: list[str] = (
    DIRECTION_1_SPATIAL
    + DIRECTION_2_PHOTOGRAPHY
    + DIRECTION_3_NEGATION
    + DIRECTION_4_ABSTRACT
)

DIRECTION_LABELS = {p: "D1-spatial"      for p in DIRECTION_1_SPATIAL}
DIRECTION_LABELS.update({p: "D2-photo"   for p in DIRECTION_2_PHOTOGRAPHY})
DIRECTION_LABELS.update({p: "D3-negation" for p in DIRECTION_3_NEGATION})
DIRECTION_LABELS.update({p: "D4-abstract" for p in DIRECTION_4_ABSTRACT})

DIRECTION_COLORS = {
    "D1-spatial":   "#2A9D8F",
    "D2-photo":     "#E9C46A",
    "D3-negation":  "#E76F51",
    "D4-abstract":  "#9B59B6",
}


# ── plotting ───────────────────────────────────────────────────────────────

def plot_ranking(results: list[dict], out_dir: Path) -> None:
    sorted_r = sorted(results, key=lambda r: r["gap_reduction_pct"], reverse=True)
    labels = [r["correction_prompt"] for r in sorted_r]
    values = np.array([r["gap_reduction_pct"] for r in sorted_r])
    dirs   = [DIRECTION_LABELS.get(r["correction_prompt"], "?") for r in sorted_r]
    colors = [DIRECTION_COLORS.get(d, "#888") for d in dirs]

    fig, ax = plt.subplots(figsize=(10, 0.35 * len(sorted_r) + 2.5))
    y = np.arange(len(sorted_r))
    ax.barh(y, values, color=colors, alpha=0.82, height=0.65)
    ax.axvline(0, color="#555", linewidth=1.0)

    for i, (v, lbl) in enumerate(zip(values, labels)):
        xoff = 1.2 if v >= 0 else -1.2
        ha   = "left" if v >= 0 else "right"
        ax.text(v + xoff, i, f"{v:+.1f}%", va="center", ha=ha, fontsize=7, color="#222")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Gap reduction  (Γ_PoE2 − Γ_PoE3) / Γ_PoE2  (%)\n"
                  "Positive = c* reduces the interaction gap", fontsize=9)
    ax.set_title(
        '"a cat" × "a dog"  —  correction-prompt search across 4 directions\n'
        "seed 42  |  no cat/dog identity tokens in any c*",
        fontsize=10, fontweight="bold",
    )

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=DIRECTION_COLORS["D1-spatial"],   alpha=0.82, label="D1 spatial/compositional"),
        Patch(facecolor=DIRECTION_COLORS["D2-photo"],     alpha=0.82, label="D2 photo/scene captions"),
        Patch(facecolor=DIRECTION_COLORS["D3-negation"],  alpha=0.82, label="D3 negation of collapse"),
        Patch(facecolor=DIRECTION_COLORS["D4-abstract"],  alpha=0.82, label="D4 abstract co-existence"),
    ], fontsize=8, loc="lower right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"search_ranking.{ext}"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        print(f"  saved → {p}")
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair-dir", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prompt-a",    default="a cat")
    p.add_argument("--prompt-b",    default="a dog")
    p.add_argument("--prompt-mono", default="a cat and a dog")
    p.add_argument("--model-id",    default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--steps",       type=int,   default=50)
    p.add_argument("--guidance",    type=float, default=7.5)
    p.add_argument("--image-size",  type=int,   default=1024)
    p.add_argument("--dtype",       default="float16")
    args = p.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[search] Output dir : {out_dir}")
    print(f"[search] Candidates : {len(ALL_SEARCH_PROMPTS)}")
    for d, prompts in [
        ("D1 spatial",   DIRECTION_1_SPATIAL),
        ("D2 photo",     DIRECTION_2_PHOTOGRAPHY),
        ("D3 negation",  DIRECTION_3_NEGATION),
        ("D4 abstract",  DIRECTION_4_ABSTRACT),
    ]:
        print(f"  {d}: {len(prompts)} prompts")

    # ── delegate to poe3_correction_probe ─────────────────────────────────
    # We call it as a subprocess so models load once per direction
    # (simpler than re-importing; probe already has all the generation logic).
    # Pass all prompts in one shot — probe handles them sequentially.

    from scripts.poe3_correction_probe import (
        load_sdxl_models, load_ddim_scheduler,
        run_monolithic, run_poe_n,
        decode_latents_to_tensor, tensor_to_pil,
        encode_prompt, _add_time_ids,
    )
    import torch
    from PIL import Image

    # device / dtype
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16,
                 "fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype.lower()]

    models    = load_sdxl_models(args.model_id, device, dtype)
    scheduler = load_ddim_scheduler(args.model_id)

    # ── init latents ──
    if args.pair_dir:
        from scripts.sdxl_sdipc_utils import load_shared_init_latents, canonicalize_grid_asset_payload
        pair_dir = Path(args.pair_dir).expanduser().resolve()
        payload  = canonicalize_grid_asset_payload(pair_dir=pair_dir, require_base_flats=True)
        sched_tmp = load_ddim_scheduler(args.model_id)
        sched_tmp.set_timesteps(args.steps)
        euler_sigma = float(sched_tmp.init_noise_sigma)
        init_latents = load_shared_init_latents(
            pair_dir=pair_dir, euler_init_noise_sigma=euler_sigma,
            device=device, dtype=dtype,
        )
        print(f"[search] Shared init latents from {pair_dir}")
    else:
        torch.manual_seed(args.seed)
        ls = args.image_size // 8
        scheduler.set_timesteps(args.steps)
        euler_sigma = float(scheduler.init_noise_sigma)
        init_latents = torch.randn(1, 4, ls, ls, device=device, dtype=dtype)
        print(f"[search] Fresh random latents (seed={args.seed})")

    scheduler.set_timesteps(args.steps)
    euler_sigma = float(scheduler.init_noise_sigma)
    H = W = args.image_size

    shared_kw = dict(
        init_latents=init_latents, models=models,
        guidance_scale=args.guidance, num_inference_steps=args.steps,
        height=H, width=W, device=device, dtype=dtype,
        euler_init_noise_sigma=euler_sigma,
    )

    # ── Row 1: Mono ──
    print(f"\n[search] Mono ({args.prompt_mono!r}) ...")
    mono_latents = run_monolithic(
        **shared_kw,
        scheduler=load_ddim_scheduler(args.model_id),
        prompt_mono=args.prompt_mono,
    )
    mono_img = tensor_to_pil(decode_latents_to_tensor(models["vae"], mono_latents))
    mono_img.save(out_dir / "mono.png")

    # ── Row 2: PoE-2 ──
    print(f"[search] PoE-2 ({args.prompt_a!r} + {args.prompt_b!r}) ...")
    poe2_latents, gap2_curve = run_poe_n(
        **shared_kw,
        scheduler=load_ddim_scheduler(args.model_id),
        prompt_a=args.prompt_a, prompt_b=args.prompt_b,
        prompt_c=None, prompt_mono=args.prompt_mono,
    )
    poe2_img = tensor_to_pil(decode_latents_to_tensor(models["vae"], poe2_latents))
    poe2_img.save(out_dir / "poe2.png")
    gap2_mean_global = float(np.mean(gap2_curve))
    print(f"[search] PoE-2 mean gap = {gap2_mean_global:.1f}")

    # ── Row 3: one run per candidate ──
    results: list[dict] = []
    n = len(ALL_SEARCH_PROMPTS)

    for idx, c_prompt in enumerate(ALL_SEARCH_PROMPTS):
        direction = DIRECTION_LABELS[c_prompt]
        print(f"\n[search] [{idx+1:02d}/{n}] {direction}  |  {c_prompt!r}")

        poe3_latents, gap3_curve = run_poe_n(
            **shared_kw,
            scheduler=load_ddim_scheduler(args.model_id),
            prompt_a=args.prompt_a, prompt_b=args.prompt_b,
            prompt_c=c_prompt, prompt_mono=args.prompt_mono,
        )
        poe3_img = tensor_to_pil(decode_latents_to_tensor(models["vae"], poe3_latents))

        slug = c_prompt.replace(" ", "_").replace("/", "-")[:50]
        poe3_img.save(out_dir / f"poe3_{idx+1:02d}_{slug}.png")

        gap3_mean = float(np.mean(gap3_curve))
        reduction = 100.0 * (gap2_mean_global - gap3_mean) / (gap2_mean_global + 1e-9)
        print(f"[search]   Γ_PoE2={gap2_mean_global:.1f}  Γ_PoE3={gap3_mean:.1f}  Δ={reduction:+.1f}%")

        results.append({
            "rank":              idx + 1,
            "direction":         direction,
            "correction_prompt": c_prompt,
            "gap2_mean":         gap2_mean_global,
            "gap3_mean":         gap3_mean,
            "gap_reduction_pct": reduction,
            "gap2_curve":        gap2_curve,
            "gap3_curve":        gap3_curve,
        })

    # ── rank and save ──
    results_sorted = sorted(results, key=lambda r: r["gap_reduction_pct"], reverse=True)
    (out_dir / "results.json").write_text(json.dumps(results_sorted, indent=2))

    print("\n[search] ── Top 10 ─────────────────────────────────────────")
    for i, r in enumerate(results_sorted[:10], 1):
        print(f"  {i:2d}. {r['gap_reduction_pct']:+6.1f}%  [{r['direction']}]  {r['correction_prompt']!r}")

    print("\n[search] Plotting ranking ...")
    plot_ranking(results_sorted, out_dir)

    print(f"\n[search] Done.  {len(results)} candidates evaluated.")
    print(f"  Results → {out_dir / 'results.json'}")
    print(f"  Images  → {out_dir}/poe3_NN_*.png")


if __name__ == "__main__":
    main()
