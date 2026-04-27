#!/usr/bin/env python3
"""
Pre-compute and save monolithic P(A∧B) cross-attention snapshots for each group/pair/seed.

Saves per-step attention maps as:
  <pilot-dir>/seed_{seed}/{group_key}/{pair_slug}/grid_assets/attention/
    monolithic_step_{i:02d}_attn.npy   shape: (attn_res, attn_res, seq_len)

Once these files exist, plot_mechanistic_summary_pair.py loads them offline
(no GPU required for the figure).

Usage
-----
# All groups, representative pair per group, all pilot seeds:
python scripts/compute_attention_snapshots.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --model-id   stabilityai/stable-diffusion-xl-base-1.0 \\
    --seeds      42 1 2 3 4 \\
    --groups     group1_cooccurrence group6_coherent_collision

# Or all six groups:
python scripts/compute_attention_snapshots.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --model-id   stabilityai/stable-diffusion-xl-base-1.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import (
    GROUP_ORDER,
    GROUP_SPECS,
    qualitative_pair_slug,
    PILOT_SEEDS,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "plots"))
from attention_utils import (
    SDXLAttentionStore,
    capture_attention_at_step,
    aggregate_cross_attn,
    get_token_groups,
)

_REP_PAIRS = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

# Monolithic prompt template and token hints per group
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

N_STEPS        = 11   # evenly-spaced snapshot indices
TOTAL_STEPS    = 50
ATTN_RES       = 16
GUIDANCE_SCALE = 7.5
# 512px: UP cross-attention layers naturally produce 16x16 spatial maps (no interpolation).
# At 1024px the UP layers produce 64x64+ maps which exceed the store threshold (>32^2),
# so only mid/low-res layers are captured — those are spatially uniform.
# 512px matches the Prompt-to-Prompt / Attend-and-Excite setup exactly.
HEIGHT, WIDTH  = 512, 512
# Use only UP cross-attention layers (from_where=("up",)) — strongest spatial localization.
# Down/mid layers at res<=16 have large receptive fields; averaging over them produces
# near-flat maps. UP layers at 16x16 are where semantic spatial structure is encoded.
ATTN_FROM_WHERE = ("up",)


def _snapshot_indices() -> list[int]:
    return [int(round(i * (TOTAL_STEPS - 1) / (N_STEPS - 1))) for i in range(N_STEPS)]


def compute_snapshots_for_group(
    group_key: str,
    seed: int,
    pilot_dir: Path,
    pipe,
    device: str,
    overwrite: bool = False,
    pair_override: tuple | None = None,
    cfg_override: dict | None = None,
) -> None:
    import torch

    cfg = cfg_override or _GROUP_CFG.get(group_key)
    if cfg is None:
        print(f"  [skip] no config for {group_key}")
        return

    c1, c2  = pair_override if pair_override else _REP_PAIRS[group_key]
    slug    = qualitative_pair_slug(c1, c2)
    out_dir = pilot_dir / f"seed_{seed}" / group_key / slug / "grid_assets" / "attention"

    indices = _snapshot_indices()
    if not overwrite:
        existing = [out_dir / f"monolithic_step_{si:02d}_attn.npy" for si in indices]
        if all(f.exists() for f in existing):
            print(f"  [cached] {group_key} seed={seed}")
            return

    out_dir.mkdir(parents=True, exist_ok=True)

    mono_prompt = cfg["mono_prompt"]
    tokens_a    = cfg["tokens_a"]
    tokens_b    = cfg["tokens_b"]
    dtype       = next(pipe.unet.parameters()).dtype

    tokenizer   = pipe.tokenizer
    text_encoder  = pipe.text_encoder
    text_encoder2 = pipe.text_encoder_2
    tokenizer2    = pipe.tokenizer_2
    unet          = pipe.unet

    @torch.no_grad()
    def _encode(prompt):
        tok1 = tokenizer(
            [prompt], padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        tok2 = tokenizer2(
            [prompt], padding="max_length",
            max_length=tokenizer2.model_max_length,
            truncation=True, return_tensors="pt",
        )
        emb1     = text_encoder(tok1.input_ids.to(device))[0]
        out2     = text_encoder2(tok2.input_ids.to(device), output_hidden_states=True)
        emb2     = out2.hidden_states[-2]
        pooled   = out2[0]
        enc      = torch.cat([emb1, emb2], dim=-1)
        add_kw   = {
            "text_embeds": pooled,
            "time_ids": torch.tensor(
                [[HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH]], dtype=dtype, device=device,
            ),
        }
        return enc, add_kw

    uncond_emb, uncond_kw = _encode("")
    mono_emb, mono_kw = _encode(mono_prompt)

    pipe.scheduler.set_timesteps(TOTAL_STEPS)
    torch.manual_seed(seed)
    latents = torch.randn(
        1, unet.config.in_channels, HEIGHT // 8, WIDTH // 8,
        dtype=dtype, device=device,
    )

    snapshot_set = set(indices)
    print(f"  Capturing {group_key} seed={seed} ({len(indices)} snapshots) …")

    for i, t in enumerate(pipe.scheduler.timesteps):
        lmi = pipe.scheduler.scale_model_input(latents, t)

        # Capture attention from the conditional (monolithic) pass only
        store = capture_attention_at_step(unet, lmi, t, mono_emb, added_cond_kwargs=mono_kw)

        if i in snapshot_set:
            # Use only UP cross-attention layers for spatial specificity
            agg = aggregate_cross_attn(store, res=ATTN_RES,
                                       from_where=ATTN_FROM_WHERE).numpy()
            np.save(str(out_dir / f"monolithic_step_{i:02d}_attn.npy"), agg)
            # Save the CURRENT latent (before this step's update) as the background image
            np.save(str(out_dir / f"monolithic_step_{i:02d}_latent.npy"),
                    latents.float().cpu().numpy())  # (1, C, H/8, W/8)

        # Full CFG denoising step
        with torch.no_grad():
            n_uncond = unet(
                lmi, t, encoder_hidden_states=uncond_emb, added_cond_kwargs=uncond_kw,
            ).sample
            n_cond = unet(
                lmi, t, encoder_hidden_states=mono_emb, added_cond_kwargs=mono_kw,
            ).sample
            noise_pred = n_uncond + GUIDANCE_SCALE * (n_cond - n_uncond)
        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

    print(f"  Saved {len(indices)} files → {out_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir",  required=True,
                    help="Root of pilot_5seeds directory.")
    ap.add_argument("--model-id",   default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--seeds",      nargs="+", type=int, default=PILOT_SEEDS)
    ap.add_argument("--groups",     nargs="+", default=None,
                    help="Group keys to process. Defaults to all 6.")
    ap.add_argument("--pair",       nargs=2, metavar=("PROMPT_A", "PROMPT_B"), default=None,
                    help="Override the representative pair for all listed groups. "
                         "E.g. --pair 'a duck' 'a pond'")
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--dtype",      default="float16", choices=["float16", "float32"])
    ap.add_argument("--overwrite",  action="store_true")
    return ap.parse_args()


def main() -> None:
    args       = parse_args()
    pilot_dir  = Path(args.pilot_dir).expanduser().resolve()
    groups     = args.groups or GROUP_ORDER
    device     = args.device

    import torch
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(f"Loading SDXL model {args.model_id} …")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model_id, torch_dtype=dtype, use_safetensors=True,
    ).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    pair_override = tuple(args.pair) if args.pair else None
    # Build cfg override if --pair given: infer prompts and token hints from pair
    cfg_override = None
    if pair_override:
        pa, pb = pair_override
        cfg_override = {
            "tokens_a":   [pa.split()[-1]],
            "tokens_b":   [pb.split()[-1]],
            "mono_prompt": f"{pa} and {pb}",
        }

    for gk in groups:
        for seed in args.seeds:
            compute_snapshots_for_group(
                group_key=gk,
                seed=seed,
                pilot_dir=pilot_dir,
                pipe=pipe,
                device=device,
                overwrite=args.overwrite,
                pair_override=pair_override,
                cfg_override=cfg_override,
            )

    print("Done.")


if __name__ == "__main__":
    main()
