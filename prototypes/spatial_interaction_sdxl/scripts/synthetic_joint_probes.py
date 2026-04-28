"""Synthesize a placeholder ``joint_probe_scores.json`` for testing.

Produces a JSON in the same schema that ``scripts/eval_joint_probes.py``
emits, populated with **deterministic but stratified random** scores so
F3 / F5 / F6 / F7 / aggregate_results can be exercised end-to-end without
needing a working BLIP-VQA install.

The scores are not measurements. They are calibrated by group so the
expected stratification (G1 / G2 high; G6 low) is visible in the figures,
which lets you sanity-check the figure-rendering code on the synthesized
data structure rather than on real evaluator output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.runtime import discover_pilot_pair_seeds


# Per-group prior on PoE joint correctness — stratified to mirror the
# expected qualitative ordering so the figures actually show structure.
_POE_GROUP_MEAN = {
    "group1_cooccurrence": 0.85,
    "group2_factorization": 0.80,
    "group3_role_separable_object_scene": 0.65,
    "group4_dual_object_composition": 0.45,
    "group5_concept_prior_entanglement": 0.30,
    "group6_coherent_collision": 0.25,
}
_GROUP_STD = 0.10
_MONO_BUMP = 0.08  # mono should be on average a bit better than PoE


def _score_for(group: str, seed: int, *, slug: str, condition: str, rng: np.random.Generator) -> float:
    base = _POE_GROUP_MEAN.get(group, 0.5)
    if condition == "monolithic":
        base = min(0.95, base + _MONO_BUMP)
    elif condition in ("prompt_a", "prompt_b"):
        base = min(0.95, base + 0.20)  # singletons easy on themselves
    val = base + rng.normal(0.0, _GROUP_STD)
    return float(np.clip(val, 0.05, 0.98))


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic joint_probe_scores.json")
    parser.add_argument("--data-dir", required=True, help="Pilot directory whose pair-seed cells we walk.")
    parser.add_argument("--output", default=None, help="Output path (default: <data-dir>/joint_probe_scores.json)")
    parser.add_argument("--method-label", default="poe", help="condition label to populate; PoE for pilot, m2_replace etc. for method runs")
    parser.add_argument("--include-baselines", action="store_true", help="Also write monolithic and singletons (only useful for the pilot dir).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_path = Path(args.output) if args.output else (data_dir / "joint_probe_scores.json")

    cells = discover_pilot_pair_seeds(data_dir)
    if not cells:
        raise RuntimeError(f"No pilot cells discovered under {data_dir}")

    rng = np.random.default_rng(args.seed)
    image_scores: list[dict] = []
    for cell in cells:
        conditions = [args.method_label]
        if args.include_baselines:
            conditions = list(dict.fromkeys(["poe", "monolithic", "prompt_a", "prompt_b", *conditions]))
        for cond in conditions:
            score = _score_for(cell.taxonomy_group_key, cell.seed, slug=cell.pair_slug, condition=cond, rng=rng)
            image_scores.append(
                {
                    "pair": [cell.prompt_a, cell.prompt_b],
                    "c1": cell.prompt_a,
                    "c2": cell.prompt_b,
                    "pair_slug": cell.pair_slug,
                    "qualitative_pair_slug": cell.qualitative_pair_slug,
                    "taxonomy_group_key": cell.taxonomy_group_key,
                    "taxonomy_group_label": cell.taxonomy_group_label,
                    "pair_type": "general",
                    "seed": int(cell.seed),
                    "condition": cond,
                    "joint_correctness_score": round(score, 6),
                    "score": round(score, 6),
                    "cue_presence_score": round(min(1.0, score + 0.05), 6),
                    "semantic_pass": bool(score >= 0.58),
                    "high_confidence_pass": bool(score >= 0.72),
                    "low_confidence": bool(score < 0.4),
                    "n_seeds": 1,
                    "synthetic": True,
                }
            )

    out = {"records": image_scores, "image_scores": image_scores, "synthetic": True}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[synthetic_joint_probes] wrote {out_path} ({len(image_scores)} rows)")


if __name__ == "__main__":
    main()
