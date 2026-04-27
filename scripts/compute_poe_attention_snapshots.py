#!/usr/bin/env python3
"""
Pre-compute and save PoE cross-attention snapshots (A-branch and B-branch)
for each group/pair/seed.

For each snapshot step i, we:
  1. Load x_t^PoE from the stored trajectory_flat_poe.npy (row i).
  2. Run a single UNet forward pass with prompt-A embeddings → PoE-A attention.
  3. Run a single UNet forward pass with prompt-B embeddings → PoE-B attention.

The PoE trajectory is already stored — no denoising is re-run.
Both passes use the PoE latent at that step, which is the correct basis for
comparison: we want to know what each branch is attending to at the state
the PoE trajectory actually reached.

Output files (alongside existing monolithic_step_XX_attn.npy):
  <attention_dir>/poe_a_step_{i:02d}_attn.npy   (res, res, seq_len)
  <attention_dir>/poe_b_step_{i:02d}_attn.npy   (res, res, seq_len)

Resolution is fixed at 512×512 (HEIGHT=WIDTH=512) matching the existing
monolithic snapshots, using UP cross-attention layers only.

Usage
-----
CUDA_VISIBLE_DEVICES=0 python scripts/compute_poe_attention_snapshots.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --model-id   stabilityai/stable-diffusion-xl-base-1.0 \\
    --seeds      42 \\
    --groups     group1_cooccurrence group6_coherent_collision \\
    --overwrite
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import GROUP_SPECS, PILOT_SEEDS, qualitative_pair_slug

sys.path.insert(0, str(Path(__file__).resolve().parent / "plots"))
from attention_utils import (
    aggregate_cross_attn,
    capture_attention_at_step,
)

_REP_PAIRS = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}

N_STEPS       = 11
TOTAL_STEPS   = 50
ATTN_RES      = 16
HEIGHT        = 512
WIDTH         = 512
ATTN_FROM     = ("up",)


def _snapshot_indices() -> list[int]:
    return [int(round(i * (TOTAL_STEPS - 1) / (N_STEPS - 1))) for i in range(N_STEPS)]


def _load_prompts(pair_dir: Path) -> tuple[str, str]:
    """Read prompt A and B from grid_assets.json."""
    meta = json.loads((pair_dir / "grid_assets.json").read_text())
    pair = meta.get("pair", [])
    if len(pair) >= 2:
        return str(pair[0]), str(pair[1])
    pm = meta.get("prompt_key_map", {})
    return str(pm.get("A", "")), str(pm.get("B", ""))


@__import__("torch").no_grad()
def _encode_prompt(prompt: str, pipe, device, dtype):
    """Encode a single prompt with SDXL dual text encoders."""
    import torch
    tok1  = pipe.tokenizer(
        [prompt], padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    tok2  = pipe.tokenizer_2(
        [prompt], padding="max_length",
        max_length=pipe.tokenizer_2.model_max_length,
        truncation=True, return_tensors="pt",
    )
    emb1   = pipe.text_encoder(tok1.input_ids.to(device))[0]
    out2   = pipe.text_encoder_2(tok2.input_ids.to(device), output_hidden_states=True)
    emb2   = out2.hidden_states[-2]
    pooled = out2[0]
    enc    = torch.cat([emb1, emb2], dim=-1)
    add_kw = {
        "text_embeds": pooled,
        "time_ids": torch.tensor(
            [[HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH]], dtype=dtype, device=device,
        ),
    }
    return enc, add_kw


def compute_poe_snapshots_for_group(
    group_key: str,
    seed: int,
    pilot_dir: Path,
    pipe,
    device: str,
    overwrite: bool = False,
    pair_override: tuple[str, str] | None = None,
) -> None:
    import torch

    c1, c2   = pair_override if pair_override else _REP_PAIRS[group_key]
    slug     = qualitative_pair_slug(c1, c2)
    pair_dir = pilot_dir / f"seed_{seed}" / group_key / slug
    attn_dir = pair_dir / "grid_assets" / "attention"
    traj_poe = pair_dir / "grid_assets" / "trajectory_flat_poe.npy"

    if not traj_poe.exists():
        print(f"  [skip] no PoE trajectory: {traj_poe}")
        return

    indices = _snapshot_indices()
    if not overwrite:
        needed = [
            attn_dir / f"poe_a_step_{si:02d}_attn.npy"
            for si in indices
        ] + [
            attn_dir / f"poe_b_step_{si:02d}_attn.npy"
            for si in indices
        ]
        if all(f.exists() for f in needed):
            print(f"  [cached] {group_key} seed={seed}")
            return

    attn_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    prompt_a, prompt_b = _load_prompts(pair_dir)
    if not prompt_a or not prompt_b:
        print(f"  [skip] could not read prompts from grid_assets.json: {pair_dir}")
        return

    # Load full PoE trajectory: (51, 4*64*64) at 512px, or (51, 4*128*128) at 1024px
    traj = np.load(str(traj_poe)).astype(np.float32)   # (T+1, C*H*W)
    n_steps_stored, flat_dim = traj.shape
    # Infer spatial shape: C=4, H=W=sqrt(flat_dim/4)
    c_lat  = 4
    hw_lat = flat_dim // c_lat
    s_lat  = int(round(hw_lat ** 0.5))
    if s_lat * s_lat != hw_lat:
        print(f"  [skip] unexpected flat dim {flat_dim} — cannot infer latent shape")
        return

    dtype = next(pipe.unet.parameters()).dtype
    print(f"  Computing PoE attention {group_key} seed={seed} "
          f"(A='{prompt_a}', B='{prompt_b}', {len(indices)} steps) …")

    # Encode both prompts once
    emb_a, kw_a = _encode_prompt(prompt_a, pipe, device, dtype)
    emb_b, kw_b = _encode_prompt(prompt_b, pipe, device, dtype)

    pipe.scheduler.set_timesteps(TOTAL_STEPS)
    timesteps = pipe.scheduler.timesteps   # tensor of length TOTAL_STEPS

    snapshot_set = set(indices)

    for i, t in enumerate(timesteps):
        if i not in snapshot_set:
            continue
        if i >= n_steps_stored:
            print(f"    [warn] step {i} beyond stored trajectory length {n_steps_stored}")
            continue

        # Load x_t^PoE at this step
        lat_flat = traj[i]                            # (C*H*W,)
        lat_np   = lat_flat.reshape(1, c_lat, s_lat, s_lat)
        import torch
        lat_t    = torch.from_numpy(lat_np).to(device=device, dtype=dtype)

        # Scale model input (handles scheduler noise scaling)
        lmi = pipe.scheduler.scale_model_input(lat_t, t)

        # PoE-A branch: prompt A embeddings at x_t^PoE
        store_a = capture_attention_at_step(
            pipe.unet, lmi, t, emb_a, added_cond_kwargs=kw_a,
        )
        agg_a = aggregate_cross_attn(store_a, res=ATTN_RES, from_where=ATTN_FROM).numpy()
        np.save(str(attn_dir / f"poe_a_step_{i:02d}_attn.npy"), agg_a.astype(np.float16))

        # PoE-B branch: prompt B embeddings at x_t^PoE
        store_b = capture_attention_at_step(
            pipe.unet, lmi, t, emb_b, added_cond_kwargs=kw_b,
        )
        agg_b = aggregate_cross_attn(store_b, res=ATTN_RES, from_where=ATTN_FROM).numpy()
        np.save(str(attn_dir / f"poe_b_step_{i:02d}_attn.npy"), agg_b.astype(np.float16))

    print(f"  Saved PoE attention → {attn_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir",  required=True)
    ap.add_argument("--model-id",   default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--seeds",      nargs="+", type=int, default=PILOT_SEEDS)
    ap.add_argument("--groups",     nargs="+", default=["group1_cooccurrence", "group6_coherent_collision"])
    ap.add_argument("--pair",       nargs=2, metavar=("PROMPT_A", "PROMPT_B"), default=None,
                    help="Override the representative pair for all listed groups. "
                         "E.g. --pair 'a duck' 'a pond'")
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--dtype",      default="float16", choices=["float16", "float32"])
    ap.add_argument("--overwrite",  action="store_true")
    args = ap.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    device    = args.device

    import torch
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(f"Loading {args.model_id} …")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model_id, torch_dtype=dtype, use_safetensors=True,
    ).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.unet.eval()

    pair_override = tuple(args.pair) if args.pair else None
    for gk in args.groups:
        for seed in args.seeds:
            compute_poe_snapshots_for_group(
                group_key=gk, seed=seed,
                pilot_dir=pilot_dir, pipe=pipe,
                device=device, overwrite=args.overwrite,
                pair_override=pair_override,
            )

    print("Done.")


if __name__ == "__main__":
    main()
