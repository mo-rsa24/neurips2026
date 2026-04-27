#!/usr/bin/env python3
"""
Score landscape computation: 1D slice + 2D basin heatmaps.

For each of the 6 representative pairs at a fixed pre-divergence timestep
(default: step 3, timestep 921, sigma=0.06), we:

  1. Load the saved PoE and mono latent states x_t^PoE and x_t^mono at that step.

  2. Define a probe direction:
       d1 = (x_t^mono - x_t^PoE) / ||x_t^mono - x_t^PoE||   (PoE->mono axis)
       d2 = random unit vector perpendicular to d1              (orthogonal axis)

  3. Build a 1D grid of 41 points along d1:
       x*(alpha) = x_t^PoE + alpha * d1,  alpha in [-r, 2r]
     (centred on PoE; r = ||x_t^mono - x_t^PoE|| so alpha=1 lands exactly on mono)

  4. Build a 2D grid of N×N points:
       x*(alpha, beta) = x_t^PoE + alpha * d1 + beta * d2
     alpha, beta in [-r, r]

  5. At each grid point, evaluate:
       - ||eps_joint(x*)|| L2  (joint score magnitude = depth of joint basin)
       - ||eps_PoE(x*)||   L2  (PoE score magnitude = depth of PoE basin)
       - oracle residual   L2  (||eps_joint - eps_PoE|| at that point)

Output: results/sdxl_pilot_bundle/metrics/score_landscape.json
  {
    "groups": {
      "<group_key>": {
        "pair_slug": ...,
        "probe_step": 3,
        "probe_timestep": 921,
        "displacement_l2": float,   # ||x_mono - x_poe|| at probe step
        "slice_1d": {
          "alphas": [...],           # 41 values in [-r, 2r] normalised by r
          "eps_joint_l2": [...],
          "eps_poe_l2": [...],
          "oracle_residual_l2": [...]
        },
        "grid_2d": {
          "alphas": [...],           # N values
          "betas": [...],            # N values
          "eps_joint_l2": [[...]],   # N x N
          "eps_poe_l2": [[...]],
          "oracle_residual_l2": [[...]]
        }
      }
    }
  }

Usage
-----
python scripts/run_score_landscape.py \\
    --pilot-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output    results/sdxl_pilot_bundle/metrics/score_landscape.json \\
    --probe-step 3 \\
    --slice-points 41 \\
    --grid-size 20 \\
    --seed 42 \\
    --dtype float16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from prototypes.oracle_gap_sdxl.metrics import (
    _add_time_ids,
    guided_eps,
    poe_eps,
)
from prototypes.oracle_gap_sdxl.runtime import (
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
)
from taxonomy_manifest import GROUP_ORDER, GROUP_SPECS, qualitative_pair_slug

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

_REP_PAIRS = {s["key"]: s["representative_pair"] for s in GROUP_SPECS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_latent_at_step(
    pilot_dir: Path, seed: int, group_key: str, slug: str, cond: str, step: int
) -> torch.Tensor:
    """Load trajectory_flat_{cond}.npy and return the latent at `step` as (1,C,H,W)."""
    p = pilot_dir / f"seed_{seed}" / group_key / slug / "grid_assets" / f"trajectory_flat_{cond}.npy"
    traj = np.load(str(p)).astype(np.float32)   # (51, D)
    flat = traj[step]                            # (D,)
    D = flat.shape[0]
    C, H = 4, int((D // 4) ** 0.5)
    return torch.from_numpy(flat).reshape(1, C, H, H)


def _random_perp(d1: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Return a unit vector perpendicular to d1 (same shape, flat)."""
    flat = d1.reshape(-1).float().cpu().numpy()
    rand = rng.standard_normal(flat.shape).astype(np.float32)
    rand -= (rand @ flat) / (flat @ flat) * flat   # Gram-Schmidt
    rand /= np.linalg.norm(rand) + 1e-12
    return torch.from_numpy(rand).reshape(d1.shape)


@torch.no_grad()
def _eval_scores(
    latent: torch.Tensor,          # (1, C, H, W) on device
    timestep: torch.Tensor,
    scheduler,
    unet: torch.nn.Module,
    emb_4: torch.Tensor,
    cond_4: dict,
    height: int,
    width: int,
    guidance_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float, float]:
    """
    Returns (eps_joint_l2, eps_poe_l2, oracle_residual_l2) at a probe latent.
    Batches all 4 prompts (a, b, joint, uncond) in one UNet forward pass.
    """
    lat = latent.to(device=device, dtype=dtype)
    scaled = scheduler.scale_model_input(lat.repeat(4, 1, 1, 1), timestep)
    noise_pred = unet(
        scaled,
        timestep,
        encoder_hidden_states=emb_4,
        added_cond_kwargs=cond_4,
    ).sample
    eps_a_raw, eps_b_raw, eps_joint_raw, eps_uncond = noise_pred.chunk(4)
    eps_a     = guided_eps(eps_a_raw,     eps_uncond, guidance_scale)
    eps_b     = guided_eps(eps_b_raw,     eps_uncond, guidance_scale)
    eps_joint = guided_eps(eps_joint_raw, eps_uncond, guidance_scale)
    eps_poe_  = poe_eps(eps_a, eps_b, eps_uncond)
    residual  = eps_joint - eps_poe_

    def _l2(t: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(t, dim=(1, 2, 3)).item())

    return _l2(eps_joint), _l2(eps_poe_), _l2(residual)


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def compute_landscape(
    *,
    pilot_dir: Path,
    group_key: str,
    slug: str,
    prompt_a: str,
    prompt_b: str,
    prompt_joint: str,
    probe_step: int,
    probe_timestep: int,
    seed: int,
    models: dict,
    scheduler,
    slice_points: int,
    grid_size: int,
    guidance_scale: float,
    device: torch.device,
    dtype: torch.dtype,
    rng_seed: int = 0,
) -> dict:
    emb_a,     pooled_a     = encode_prompt_sdxl(prompt_a,     models=models, device=device, dtype=dtype)
    emb_b,     pooled_b     = encode_prompt_sdxl(prompt_b,     models=models, device=device, dtype=dtype)
    emb_joint, pooled_joint = encode_prompt_sdxl(prompt_joint, models=models, device=device, dtype=dtype)
    emb_uncond,pooled_uncond= encode_prompt_sdxl("",           models=models, device=device, dtype=dtype)

    height = width = 1024
    time_ids_4 = _add_time_ids(height=height, width=width, batch_size=4, device=device, dtype=dtype)
    emb_4  = torch.cat([emb_a, emb_b, emb_joint, emb_uncond], dim=0)
    cond_4 = {
        "text_embeds": torch.cat([pooled_a, pooled_b, pooled_joint, pooled_uncond], dim=0),
        "time_ids": time_ids_4,
    }

    # Load reference latents at probe step
    x_poe  = _load_latent_at_step(pilot_dir, seed, group_key, slug, "poe",        probe_step)
    x_mono = _load_latent_at_step(pilot_dir, seed, group_key, slug, "monolithic",  probe_step)

    diff    = (x_mono - x_poe).float()           # (1, C, H, W)
    r       = float(diff.norm())                  # displacement magnitude
    d1      = diff / (r + 1e-12)                  # unit direction PoE -> mono

    rng = np.random.default_rng(rng_seed)
    d2  = _random_perp(d1, rng).float()           # perpendicular unit direction

    timestep_t = torch.tensor(probe_timestep, device=device, dtype=torch.long)
    scheduler.set_timesteps(50)                   # required before scale_model_input
    unet = models["unet"]

    # ------------------------------------------------------------------
    # 1D slice along d1: alpha in [-0.5*r, 1.5*r] (normalised by r)
    # ------------------------------------------------------------------
    alpha_norm = np.linspace(-0.5, 1.5, slice_points)   # 0 = PoE, 1 = mono
    slice_joint, slice_poe, slice_res = [], [], []

    print(f"    1D slice ({slice_points} pts)...", end="", flush=True)
    for alpha in alpha_norm:
        x_probe = x_poe + alpha * r * d1
        j, p, res = _eval_scores(
            x_probe, timestep_t, scheduler, unet, emb_4, cond_4,
            height, width, guidance_scale, device, dtype,
        )
        slice_joint.append(j)
        slice_poe.append(p)
        slice_res.append(res)
    print(" done")

    # ------------------------------------------------------------------
    # 2D grid: alpha, beta each in [-r, r]
    # ------------------------------------------------------------------
    grid_vals = np.linspace(-1.0, 1.0, grid_size)   # in units of r
    grid_joint = np.zeros((grid_size, grid_size), dtype=np.float32)
    grid_poe   = np.zeros((grid_size, grid_size), dtype=np.float32)
    grid_res   = np.zeros((grid_size, grid_size), dtype=np.float32)

    n_total = grid_size * grid_size
    print(f"    2D grid ({grid_size}x{grid_size} = {n_total} pts)...", end="", flush=True)
    for i, alpha in enumerate(grid_vals):
        for j, beta in enumerate(grid_vals):
            x_probe = x_poe + alpha * r * d1 + beta * r * d2
            jl, pl, rl = _eval_scores(
                x_probe, timestep_t, scheduler, unet, emb_4, cond_4,
                height, width, guidance_scale, device, dtype,
            )
            grid_joint[i, j] = jl
            grid_poe[i, j]   = pl
            grid_res[i, j]   = rl
    print(" done")

    return {
        "pair_slug": slug,
        "prompt_a": prompt_a,
        "prompt_b": prompt_b,
        "probe_step": probe_step,
        "probe_timestep": probe_timestep,
        "displacement_l2": float(r),
        "slice_1d": {
            "alphas": alpha_norm.tolist(),
            "eps_joint_l2":          slice_joint,
            "eps_poe_l2":            slice_poe,
            "oracle_residual_l2":    slice_res,
        },
        "grid_2d": {
            "alphas": grid_vals.tolist(),
            "betas":  grid_vals.tolist(),
            "eps_joint_l2":       grid_joint.tolist(),
            "eps_poe_l2":         grid_poe.tolist(),
            "oracle_residual_l2": grid_res.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir",     required=True)
    ap.add_argument("--output",        required=True)
    ap.add_argument("--probe-step",    type=int, default=3,
                    help="Which denoising step to probe (default 3, timestep=921)")
    ap.add_argument("--slice-points",  type=int, default=41)
    ap.add_argument("--grid-size",     type=int, default=20)
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--guidance",      type=float, default=7.5)
    ap.add_argument("--device",        default=None)
    ap.add_argument("--dtype",         default="float16",
                    choices=["float16","float32","bfloat16","fp16","fp32","bf16"])
    ap.add_argument("--groups",        default=None,
                    help="Comma-separated subset of group keys to run, e.g. G1,G2,G3")
    args = ap.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_path  = Path(args.output).expanduser().resolve()

    device = infer_device(args.device)
    dtype  = infer_dtype(args.dtype, device)
    print(f"[landscape] device={device}  dtype={dtype}  probe_step={args.probe_step}")

    print("[landscape] loading SDXL models...")
    models    = load_sdxl_models(model_id=MODEL_ID, device=device, dtype=dtype)
    scheduler = load_ddim_scheduler(MODEL_ID)

    # Probe timestep corresponds to the DDIM schedule at probe_step
    scheduler.set_timesteps(50)
    probe_timestep = int(scheduler.timesteps[args.probe_step].item())
    print(f"[landscape] probe timestep = {probe_timestep}")

    groups_to_run = (
        [g.strip() for g in args.groups.split(",")]
        if args.groups else GROUP_ORDER
    )
    results = {"probe_step": args.probe_step, "probe_timestep": probe_timestep, "groups": {}}

    for group_key in groups_to_run:
        c1, c2 = _REP_PAIRS[group_key]
        slug   = qualitative_pair_slug(c1, c2)
        prompt_joint = f"{c1} and {c2}"

        # Load actual prompts from grid_assets.json
        assets_path = pilot_dir / f"seed_{args.seed}" / group_key / slug / "grid_assets.json"
        if assets_path.exists():
            assets = json.loads(assets_path.read_text())
            pair   = assets.get("pair", [c1, c2])
            c1_p, c2_p = str(pair[0]), str(pair[1])
            prompt_joint = f"{c1_p} and {c2_p}"
        else:
            c1_p, c2_p = c1, c2

        print(f"\n[landscape] {group_key}  pair={slug}")
        print(f"  prompts: '{c1_p}'  +  '{c2_p}'")

        data = compute_landscape(
            pilot_dir=pilot_dir,
            group_key=group_key,
            slug=slug,
            prompt_a=c1_p,
            prompt_b=c2_p,
            prompt_joint=prompt_joint,
            probe_step=args.probe_step,
            probe_timestep=probe_timestep,
            seed=args.seed,
            models=models,
            scheduler=scheduler,
            slice_points=args.slice_points,
            grid_size=args.grid_size,
            guidance_scale=args.guidance,
            device=device,
            dtype=dtype,
        )
        results["groups"][group_key] = data
        print(f"  displacement={data['displacement_l2']:.2f}"
              f"  oracle@PoE={data['slice_1d']['oracle_residual_l2'][len(data['slice_1d']['alphas'])//2]:.3f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[landscape] saved to {out_path}")

    # Quick summary
    print("\nOracle residual at PoE position (alpha=0) vs mono position (alpha=1):")
    for gk in groups_to_run:
        d = results["groups"].get(gk)
        if not d:
            continue
        alphas = d["slice_1d"]["alphas"]
        res    = d["slice_1d"]["oracle_residual_l2"]
        # find closest to alpha=0 and alpha=1
        a0 = min(range(len(alphas)), key=lambda i: abs(alphas[i]))
        a1 = min(range(len(alphas)), key=lambda i: abs(alphas[i] - 1.0))
        short = f"G{GROUP_ORDER.index(gk)+1}"
        print(f"  {short}  disp={d['displacement_l2']:.1f}"
              f"  res@PoE={res[a0]:.3f}  res@mono={res[a1]:.3f}")


if __name__ == "__main__":
    main()
