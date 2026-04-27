#!/usr/bin/env python3
"""
Option B: Score-proxy directional disagreement from saved trajectory flat arrays.

For each (group, pair, seed) we have saved latent trajectories:
  trajectory_flat_poe.npy         shape (51, D)  — PoE latent states x_t
  trajectory_flat_monolithic.npy                 — mono latent states x_t

The finite-difference velocity at step t is:
  v_t = x_t - x_{t+1}   (direction of travel; unnormalized)

We measure directional disagreement as the cosine distance between unit-velocity
vectors of PoE and mono:

  cos_dist_t = 1 - (v_poe_t / ||v_poe_t||) · (v_mono_t / ||v_mono_t||)

This is normalised by construction (range [0,2]), removing the scheduler
step-size confound that inflates raw ||v_poe - v_mono|| at late steps.

We aggregate over ALL 10 pairs per group (not just the rep pair) and all 5 seeds,
giving 50 observations per step per group.

We also compute the within-PoE cross-seed cosine distance as a noise floor:
  within_poe_cosdist_t = mean_{s!=s'} cosdist(v_poe_t^s, v_poe_t^{s'})

Output: results/sdxl_pilot_bundle/metrics/score_disagreement.json
  One record per (group_key, pair_slug, seed, step):
    taxonomy_group_key, pair_slug, seed, step,
    cos_dist_poe_mono       — 1 - cosine(v_poe, v_mono)  ∈ [0, 2]
    within_poe_noise_floor  — cross-seed PoE directional variance (per step, averaged over seed pairs)

Usage
-----
python scripts/eval_score_disagreement.py \\
    --pilot-dir  /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output     results/sdxl_pilot_bundle/metrics/score_disagreement.json
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_manifest import GROUP_ORDER, GROUP_SPECS, qualitative_pair_slug

SEEDS = [1, 2, 3, 4, 42]

# All 10 pairs per group
_GROUP_PAIRS: dict[str, list[str]] = {
    spec["key"]: [qualitative_pair_slug(c1, c2) for (c1, c2) in spec["pairs"]]
    for spec in GROUP_SPECS
}


def _load_traj(pilot_dir: Path, seed: int, group_key: str, slug: str, cond: str) -> np.ndarray | None:
    """Load trajectory_flat_{cond}.npy → (n_steps, D) float32, or None if missing."""
    p = pilot_dir / f"seed_{seed}" / group_key / slug / "grid_assets" / f"trajectory_flat_{cond}.npy"
    if not p.exists():
        return None
    return np.load(str(p)).astype(np.float32)


def _unit_velocity(traj: np.ndarray) -> np.ndarray:
    """
    Compute unit-normalised finite-difference velocity.
    traj: (n_steps+1, D)  →  returns (n_steps, D), each row unit-norm.
    """
    v = (traj[:-1] - traj[1:]).astype(np.float64)  # (n_steps, D)
    norms = np.linalg.norm(v, axis=1, keepdims=True)  # (n_steps, 1)
    return v / (norms + 1e-12)


def _cosine_distance(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """1 - dot(u, v) for unit vectors, per step.  Shape (n_steps,)."""
    return 1.0 - (u * v).sum(axis=1)


def compute_group(pilot_dir: Path, group_key: str) -> list[dict]:
    """
    Compute cosine-distance records for all pairs × all seeds within a group.
    Returns list of per-(pair, seed, step) records.
    """
    all_records: list[dict] = []
    slugs = _GROUP_PAIRS[group_key]

    for slug in slugs:
        # Load all seeds' unit velocities
        poe_uv: dict[int, np.ndarray] = {}
        mono_uv: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            poe  = _load_traj(pilot_dir, seed, group_key, slug, "poe")
            mono = _load_traj(pilot_dir, seed, group_key, slug, "monolithic")
            if poe is None or mono is None:
                continue
            poe_uv[seed]  = _unit_velocity(poe)
            mono_uv[seed] = _unit_velocity(mono)

        if not poe_uv:
            continue

        seeds_available = sorted(poe_uv.keys())
        n_steps = next(iter(poe_uv.values())).shape[0]

        # Within-PoE noise floor: mean cross-seed cosine distance per step
        seed_pairs = list(combinations(seeds_available, 2))
        within_poe = np.zeros(n_steps, dtype=np.float64)
        if seed_pairs:
            for s1, s2 in seed_pairs:
                within_poe += _cosine_distance(poe_uv[s1], poe_uv[s2])
            within_poe /= len(seed_pairs)

        for seed in seeds_available:
            if seed not in mono_uv:
                continue
            cos_dist = _cosine_distance(poe_uv[seed], mono_uv[seed])  # (n_steps,)
            for t in range(n_steps):
                all_records.append({
                    "taxonomy_group_key": group_key,
                    "pair_slug": slug,
                    "seed": seed,
                    "step": t,
                    "cos_dist_poe_mono": float(cos_dist[t]),
                    "within_poe_noise_floor": float(within_poe[t]),
                })

    return all_records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    out_path  = Path(args.output).expanduser().resolve()

    all_records: list[dict] = []
    for group_key in GROUP_ORDER:
        n_pairs = len(_GROUP_PAIRS[group_key])
        print(f"[score_disagree] {group_key}  ({n_pairs} pairs)")
        recs = compute_group(pilot_dir, group_key)
        print(f"  → {len(recs)} records")
        all_records.extend(recs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_records, indent=2))
    print(f"\nWrote {len(all_records)} records to {out_path}")

    # Summary: mean cosine distance per group, and early vs late ordering
    from collections import defaultdict
    by_group: dict[str, list[float]] = defaultdict(list)
    by_group_step: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in all_records:
        gk   = r["taxonomy_group_key"]
        step = r["step"]
        val  = r["cos_dist_poe_mono"]
        by_group[gk].append(val)
        by_group_step[gk][step].append(val)

    print("\nMean cosine distance (PoE vs mono) per group [semantic regime = steps 20-40]:")
    for gk in GROUP_ORDER:
        all_v  = by_group.get(gk, [])
        sem_v  = [v for s in range(20, 41) for v in by_group_step[gk][s]]
        early_v = [v for s in range(0, 10)  for v in by_group_step[gk][s]]
        if all_v:
            print(f"  {gk:<45}  overall={np.mean(all_v):.4f}"
                  f"  early(0-9)={np.mean(early_v):.4f}"
                  f"  semantic(20-40)={np.mean(sem_v):.4f}")


if __name__ == "__main__":
    main()
