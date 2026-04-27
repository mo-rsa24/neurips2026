#!/usr/bin/env python3
"""
Option C: Oracle residual timeseries for all 10 pairs × 6 groups.

At each denoising step t along the PoE trajectory, we evaluate the joint
score eps_joint(x_t^PoE) and compute the oracle residual:

    r_t = eps_joint(x_t^PoE) - eps_PoE(x_t^PoE)

This is the closest computable proxy for ||g_{12,t}||: the interaction field
that PoE sets to zero.  We also record the disagreement proxy (weighted
spatial disagreement between the two concept Tweedie predictions).

Runs all 10 pairs per group, one seed (default: 42), 50 DDIM steps.
60 inference passes total (10 pairs × 6 groups).

Saves timeseries to:
  results/sdxl_pilot_bundle/metrics/oracle_gap_timeseries.json

Usage
-----
python scripts/run_oracle_gap_all_groups.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output     results/sdxl_pilot_bundle/metrics/oracle_gap_timeseries.json \\
    [--seed 42] [--steps 50] [--guidance 7.5] [--device cuda] [--dtype float16]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Add project root so we can import the oracle prototype modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from prototypes.oracle_gap_sdxl.metrics import run_oracle_gap_pair
from prototypes.oracle_gap_sdxl.runtime import (
    PairContext,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
    load_shared_latents,
)
from taxonomy_manifest import GROUP_ORDER, GROUP_SPECS, qualitative_pair_slug

# All 10 pairs per group
_GROUP_PAIRS: dict[str, list[tuple[str, str]]] = {
    spec["key"]: [tuple(pair) for pair in spec["pairs"]] for spec in GROUP_SPECS
}

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"


def _joint_prompt(a: str, b: str) -> str:
    return f"{a} and {b}"


def _load_grid_assets(pilot_dir: Path, seed: int, group_key: str, slug: str) -> dict:
    p = pilot_dir / f"seed_{seed}" / group_key / slug / "grid_assets.json"
    if not p.exists():
        raise FileNotFoundError(f"grid_assets.json not found: {p}")
    return json.loads(p.read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "float32", "bfloat16", "fp16", "fp32", "bf16"])
    args = p.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    seed = args.seed

    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype, device)
    print(f"[oracle_gap] device={device}  dtype={dtype}  seed={seed}  steps={args.steps}")

    print(f"[oracle_gap] loading SDXL models ...")
    models = load_sdxl_models(model_id=MODEL_ID, device=device, dtype=dtype)
    scheduler = load_ddim_scheduler(MODEL_ID)

    all_timeseries: list[dict] = []
    n_total = sum(len(v) for v in _GROUP_PAIRS.values())
    n_done = 0

    for group_key in GROUP_ORDER:
        pairs = _GROUP_PAIRS[group_key]
        print(f"\n[oracle_gap] === {group_key} ({len(pairs)} pairs) ===")

        for c1, c2 in pairs:
            slug = qualitative_pair_slug(c1, c2)
            n_done += 1
            print(f"  [{n_done}/{n_total}] pair={slug}")

            try:
                assets = _load_grid_assets(pilot_dir, seed, group_key, slug)
            except FileNotFoundError as e:
                print(f"    [skip] {e}")
                continue

            pair_prompts = assets.get("pair", [c1, c2])
            prompt_a = str(pair_prompts[0])
            prompt_b = str(pair_prompts[1])
            prompt_joint = _joint_prompt(prompt_a, prompt_b)

            pair_ctx = PairContext(
                pair_dir=pilot_dir / f"seed_{seed}" / group_key / slug,
                pair_slug=slug,
                prompt_a=prompt_a,
                prompt_b=prompt_b,
                prompt_joint=prompt_joint,
                seed=seed,
                model_id=MODEL_ID,
                taxonomy_group_key=group_key,
                taxonomy_group_label=assets.get("taxonomy_group_label", group_key),
                height=1024,
                width=1024,
                metadata={},
            )

            try:
                init_latents, euler_sigma = load_shared_latents(
                    pair_dir=pilot_dir / f"seed_{seed}" / group_key / slug,
                    seed=seed,
                    device=device,
                    dtype=dtype,
                    models=models,
                    height=1024,
                    width=1024,
                )
            except Exception as e:
                print(f"    [skip] could not load init latents: {e}")
                continue

            diagnostics = run_oracle_gap_pair(
                pair_ctx=pair_ctx,
                models=models,
                scheduler=scheduler,
                init_latents=init_latents,
                euler_init_noise_sigma=euler_sigma,
                guidance_scale=args.guidance,
                num_inference_steps=args.steps,
                oracle_threshold=5.0,
                device=device,
                dtype=dtype,
            )
            print(f"    → {len(diagnostics.timeseries)} steps  "
                  f"peak={diagnostics.seed_summary['oracle_peak_value']:.3f}")
            all_timeseries.extend(diagnostics.timeseries)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_timeseries, indent=2))
    print(f"\n[oracle_gap] wrote {len(all_timeseries)} timeseries records to {out_path}")

    # Quick summary
    from collections import defaultdict
    import numpy as np
    by_group: dict[str, list[float]] = defaultdict(list)
    for r in all_timeseries:
        by_group[r["taxonomy_group_key"]].append(r["oracle_residual_l2"])
    print("\nMean oracle residual L2 per group:")
    for gk in GROUP_ORDER:
        vals = by_group.get(gk, [])
        if vals:
            print(f"  {gk:<45}  mean={np.mean(vals):.4f}  max={np.max(vals):.4f}")


if __name__ == "__main__":
    main()
