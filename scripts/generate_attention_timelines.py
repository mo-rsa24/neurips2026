#!/usr/bin/env python3
"""
Generate attention_timeline.png for representative pairs of each focus group.

Uses the live denoising loop from visualize_attention_maps.py to capture
proper per-step cross-attention maps (not pre-aggregated .npy files).
The generated PNG is saved to:
  <pilot-dir>/seed_{seed}/{group_key}/{pair_slug}/grid_assets/attention_timeline.png

This PNG is then loaded by plot_mechanistic_summary_pair.py Row 1 without
needing a GPU or model at plot time.

Usage
-----
python scripts/generate_attention_timelines.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --model-id   stabilityai/stable-diffusion-xl-base-1.0 \\
    --seed       42 \\
    --groups     group1_cooccurrence group6_coherent_collision
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Add the project root to path so we can import visualize_attention_maps
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from taxonomy_manifest import GROUP_SPECS, qualitative_pair_slug, PILOT_SEEDS

_REP_PAIRS = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

_GROUP_CFG = {
    "group1_cooccurrence": {
        "prompt_a": "a butterfly",
        "prompt_b": "a flower meadow",
        "tokens_a": ["butterfly"],
        "tokens_b": ["flower", "meadow"],
    },
    "group2_factorization": {
        "prompt_a": "a dog",
        "prompt_b": "watercolor style",
        "tokens_a": ["dog"],
        "tokens_b": ["watercolor"],
    },
    "group3_object_scene": {
        "prompt_a": "a snowstorm",
        "prompt_b": "a picnic table",
        "tokens_a": ["snowstorm"],
        "tokens_b": ["table"],
    },
    "group4_dual_object": {
        "prompt_a": "a typewriter",
        "prompt_b": "a cactus",
        "tokens_a": ["typewriter"],
        "tokens_b": ["cactus"],
    },
    "group5_concept_prior_entanglement": {
        "prompt_a": "fluffy",
        "prompt_b": "a stone",
        "tokens_a": ["fluffy"],
        "tokens_b": ["stone"],
    },
    "group6_coherent_collision": {
        "prompt_a": "a cat",
        "prompt_b": "a dog",
        "tokens_a": ["cat"],
        "tokens_b": ["dog"],
    },
}

NUM_STEPS = 50
ATTN_RES  = 16
HEIGHT    = 512
WIDTH     = 512


def build_timeline_steps(num_steps: int = NUM_STEPS) -> list[int]:
    """11 evenly-spaced steps, always include first and last."""
    n = 11
    return [int(round(i * (num_steps - 1) / (n - 1))) for i in range(n)]


def generate_timeline_for_group(
    group_key: str,
    seed: int,
    pilot_dir: Path,
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    overwrite: bool = False,
) -> None:
    """Generate and save attention_timeline.png for one group/seed."""
    from visualize_attention_maps import (
        run_denoising_with_attention_capture,
        plot_attention_timeline,
        build_timeline_snapshot_steps,
    )
    from attention_utils import get_token_groups

    cfg = _GROUP_CFG.get(group_key)
    if cfg is None:
        print(f"  [skip] no config for {group_key}")
        return

    c1, c2 = _REP_PAIRS[group_key]
    slug    = qualitative_pair_slug(c1, c2)
    out_dir = pilot_dir / f"seed_{seed}" / group_key / slug / "grid_assets"
    out_path = out_dir / "attention_timeline.png"

    if out_path.exists() and not overwrite:
        print(f"  [cached] {group_key} seed={seed} → {out_path}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_a    = cfg["prompt_a"]
    prompt_b    = cfg["prompt_b"]
    token_names_a = cfg["tokens_a"]
    token_names_b = cfg["tokens_b"]
    mono_prompt = f"{prompt_a} and {prompt_b}"

    print(f"  {group_key} seed={seed}: '{prompt_a}' ∧ '{prompt_b}'")

    # Load models (lazy — caller should pass already-loaded models if batching)
    from visualize_attention_maps import get_sd_models, get_latents
    from diffusers import DDIMScheduler, EulerDiscreteScheduler

    models = get_sd_models(model_id=model_id, dtype=dtype, device=device)
    tokenizer = models["tokenizer"]

    # Token groups
    token_groups_a      = get_token_groups(tokenizer, prompt_a,   token_names_a)
    token_groups_b      = get_token_groups(tokenizer, prompt_b,   token_names_b)
    token_groups_a_mono = get_token_groups(tokenizer, mono_prompt, token_names_a)
    token_groups_b_mono = get_token_groups(tokenizer, mono_prompt, token_names_b)
    print(f"    token_groups_a={token_groups_a}  token_groups_b={token_groups_b}")
    print(f"    token_groups_a_mono={token_groups_a_mono}  token_groups_b_mono={token_groups_b_mono}")

    # Scheduler + initial latent
    ddim = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    ddim.set_timesteps(NUM_STEPS)
    euler = EulerDiscreteScheduler.from_config(ddim.config)
    euler.set_timesteps(NUM_STEPS)
    euler_sigma = float(getattr(euler, "init_noise_sigma", 1.0))
    x_T_raw = get_latents(
        euler,
        z_channels=models["unet"].config.in_channels,
        device=device, dtype=dtype,
        num_inference_steps=NUM_STEPS,
        batch_size=1,
        latent_width=WIDTH // 8,
        latent_height=HEIGHT // 8,
        seed=seed,
    )
    latents_init = (x_T_raw / euler_sigma).to(dtype=dtype, device=device)

    snapshot_steps = sorted(set(build_timeline_steps(NUM_STEPS)))
    vae = models.get("vae")

    print(f"    Running denoising with {len(snapshot_steps)} snapshot steps …")
    attn_data = run_denoising_with_attention_capture(
        latents_init=latents_init,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        monolithic_prompt=mono_prompt,
        ddim=ddim,
        unet=models["unet"],
        tokenizer=tokenizer,
        tokenizer_2=models["tokenizer_2"],
        text_encoder=models["text_encoder"],
        text_encoder_2=models["text_encoder_2"],
        guidance_scale=7.5,
        num_steps=NUM_STEPS,
        snapshot_steps=snapshot_steps,
        token_indices_a=token_groups_a,
        token_indices_b=token_groups_b,
        token_indices_a_mono=token_groups_a_mono,
        token_indices_b_mono=token_groups_b_mono,
        attn_res=ATTN_RES,
        height=HEIGHT,
        width=WIDTH,
        device=device,
        dtype=dtype,
        vae=vae,
    )

    plot_attention_timeline(
        mono_data=attn_data["monolithic"],
        token_groups_a_mono=token_groups_a_mono,
        token_groups_b_mono=token_groups_b_mono,
        token_names_a=token_names_a,
        token_names_b=token_names_b,
        attn_res=ATTN_RES,
        save_path=out_path,
        vae=vae,
        device=device,
        dtype=dtype,
    )
    print(f"    Saved: {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--model-id",  default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--seed",      type=int, default=42)
    ap.add_argument("--groups",    nargs="+",
                    default=["group1_cooccurrence", "group6_coherent_collision"])
    ap.add_argument("--device",    default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> None:
    args      = parse_args()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    device    = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype     = torch.float16 if device.type == "cuda" else torch.float32

    for gk in args.groups:
        generate_timeline_for_group(
            group_key=gk,
            seed=args.seed,
            pilot_dir=pilot_dir,
            model_id=args.model_id,
            device=device,
            dtype=dtype,
            overwrite=args.overwrite,
        )

    print("Done.")


if __name__ == "__main__":
    main()
