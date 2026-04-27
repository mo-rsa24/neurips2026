#!/usr/bin/env python3
"""Build an SDXL-native paper analysis bundle from saved pilot assets.

This script is the main-paper replacement for the older SD3.5-centred
`measure_composability_gap.py` route. It reads the saved SDXL pilot assets
directly from the canonical pilot root, computes the paper-critical latent
distance summaries, and writes a metrics bundle that the existing plotting stack
can consume with minimal changes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

try:
    from taxonomy_manifest import get_pair_taxonomy_from_slug, taxonomy_manifest_payload
except ImportError:
    from scripts.taxonomy_manifest import get_pair_taxonomy_from_slug, taxonomy_manifest_payload


DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
ANCHOR_KEY = "poe"
ANCHOR_LABEL = "PoE"
TERMINAL_CONDITION_ORDER = ["prompt_a", "prompt_b", "monolithic", "poe", "pstar_sdipc"]
TRAJECTORY_CONDITION_ORDER = list(TERMINAL_CONDITION_ORDER)
TRAJECTORY_FILE_CANDIDATES = {
    "prompt_a": ["trajectory_flat_prompt_a.npy", "grid_assets/trajectory_flat_prompt_a.npy"],
    "prompt_b": ["trajectory_flat_prompt_b.npy", "grid_assets/trajectory_flat_prompt_b.npy"],
    "monolithic": ["trajectory_flat_monolithic.npy", "grid_assets/trajectory_flat_monolithic.npy"],
    "poe": ["trajectory_flat_poe.npy", "grid_assets/trajectory_flat_poe.npy"],
    "pstar_sdipc": ["trajectory_flat_pstar_sdipc.npy", "grid_assets/trajectory_flat_pstar_sdipc.npy"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an SDXL-native pilot metrics bundle.")
    parser.add_argument(
        "--pilot-dir",
        required=True,
        help="Canonical SDXL pilot root with seed_*/group/pair directories.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Analysis bundle output directory. Metrics are written to <output-dir>/metrics.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Model identifier recorded in the bundle metadata (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--copy-probes",
        action="store_true",
        help="Aggregate BLIP-VQA and joint-probe JSONs into the output metrics bundle when present.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _pair_dirs_from_seed_root(seed_dir: Path) -> list[tuple[int, Path]]:
    try:
        seed = int(seed_dir.name.replace("seed_", ""))
    except ValueError as exc:
        raise ValueError(f"Could not parse seed from {seed_dir}") from exc

    pair_dirs: list[tuple[int, Path]] = []
    for group_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
        for pair_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
            if any((pair_dir / candidate).exists() for candidate in TRAJECTORY_FILE_CANDIDATES["poe"]):
                pair_dirs.append((seed, pair_dir))
    return pair_dirs


def discover_pair_dirs(pilot_dir: Path) -> list[tuple[int, Path]]:
    seed_roots = sorted(
        path for path in pilot_dir.iterdir() if path.is_dir() and path.name.startswith("seed_")
    )
    discovered: list[tuple[int, Path]] = []
    for seed_dir in seed_roots:
        discovered.extend(_pair_dirs_from_seed_root(seed_dir))
    if discovered:
        return discovered

    # Fallback: single-seed or already materialised pairs/* layout.
    pairs_root = pilot_dir / "pairs"
    if pairs_root.exists():
        for pair_dir in sorted(path for path in pairs_root.iterdir() if path.is_dir()):
            discovered.append((0, pair_dir))
    return discovered


def _asset_rel_path(asset: dict[str, Any], cond: str) -> str | None:
    mapping = asset.get("trajectory_flat_paths")
    if isinstance(mapping, dict):
        return mapping.get(cond)
    return None


def load_trajectory_array(pair_dir: Path, cond: str) -> np.ndarray | None:
    asset_path = pair_dir / "grid_assets.json"
    if asset_path.exists():
        asset = _load_json(asset_path)
        rel_path = _asset_rel_path(asset, cond)
        if rel_path:
            full_path = pair_dir / rel_path
            if full_path.exists():
                return np.load(full_path).astype(np.float32, copy=False)

    for rel_path in TRAJECTORY_FILE_CANDIDATES[cond]:
        full_path = pair_dir / rel_path
        if full_path.exists():
            return np.load(full_path).astype(np.float32, copy=False)
    return None


def mse(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"MSE requires equal shapes, got {a.shape} and {b.shape}")
    diff = a.astype(np.float32, copy=False) - b.astype(np.float32, copy=False)
    return float(np.mean(diff * diff))


def _row_meta(seed: int, pair_dir: Path, model_id: str) -> dict[str, Any]:
    meta = get_pair_taxonomy_from_slug(pair_dir.name)
    if meta is None:
        raise ValueError(f"Pair directory is not in the canonical taxonomy manifest: {pair_dir}")
    return {
        "pair": f"{meta['prompt_a']} + {meta['prompt_b']}",
        "c1": meta["prompt_a"],
        "c2": meta["prompt_b"],
        "seed": int(seed),
        "model_family": "sdxl",
        "model_id": model_id,
        "pair_group": meta["taxonomy_group_key"],
        "pair_slug": meta["pair_slug"],
        "qualitative_pair_slug": meta["qualitative_pair_slug"],
        "taxonomy_group_key": meta["taxonomy_group_key"],
        "taxonomy_group_label": meta["taxonomy_group_label"],
        "is_representative_pair": bool(meta["is_representative_pair"]),
        "logical_anchor": ANCHOR_KEY,
        "logical_anchor_label": ANCHOR_LABEL,
        "monolithic_baseline": "semantic_joint",
    }


def build_metrics(
    pilot_dir: Path,
    model_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    discovered = discover_pair_dirs(pilot_dir)
    if not discovered:
        raise SystemExit(f"No pair directories found under {pilot_dir}")

    per_seed_records: list[dict[str, Any]] = []
    traj_records: list[dict[str, Any]] = []
    within_records: list[dict[str, Any]] = []
    pair_seed_terminal_anchor: dict[str, list[tuple[int, dict[str, Any], np.ndarray]]] = defaultdict(list)
    missing_conditions: dict[str, set[str]] = defaultdict(set)

    for seed, pair_dir in discovered:
        arrays: dict[str, np.ndarray] = {}
        for cond in TRAJECTORY_CONDITION_ORDER:
            arr = load_trajectory_array(pair_dir, cond)
            if arr is not None:
                arrays[cond] = arr
            else:
                missing_conditions[pair_dir.name].add(cond)

        if ANCHOR_KEY not in arrays:
            raise SystemExit(f"Missing anchor trajectory for {pair_dir} ({ANCHOR_KEY})")

        anchor = arrays[ANCHOR_KEY]
        common_steps = min(arr.shape[0] for arr in arrays.values())
        arrays = {
            cond: arr[:common_steps].astype(np.float32, copy=False)
            for cond, arr in arrays.items()
        }

        base = _row_meta(seed, pair_dir, model_id)
        per_seed = dict(base)
        per_seed["d_T_poe"] = 0.0
        per_seed["d_T_mono"] = mse(arrays["monolithic"][-1], anchor[-1]) if "monolithic" in arrays else None
        per_seed["d_T_c1"] = mse(arrays["prompt_a"][-1], anchor[-1]) if "prompt_a" in arrays else None
        per_seed["d_T_c2"] = mse(arrays["prompt_b"][-1], anchor[-1]) if "prompt_b" in arrays else None
        if "monolithic" in arrays:
            per_seed["d_T_mono_to_poe"] = per_seed["d_T_mono"]
        if "pstar_sdipc" in arrays:
            per_seed["d_T_pstar_sdipc"] = mse(arrays["pstar_sdipc"][-1], anchor[-1])
            if "monolithic" in arrays:
                per_seed["d_T_pstar_sdipc_to_mono"] = mse(
                    arrays["pstar_sdipc"][-1], arrays["monolithic"][-1]
                )
        per_seed_records.append(per_seed)

        for step_idx in range(common_steps):
            row = dict(base)
            row["step"] = int(step_idx)
            row["d_t_poe"] = 0.0
            row["d_t_mono"] = mse(arrays["monolithic"][step_idx], anchor[step_idx]) if "monolithic" in arrays else None
            row["d_t_c1"] = mse(arrays["prompt_a"][step_idx], anchor[step_idx]) if "prompt_a" in arrays else None
            row["d_t_c2"] = mse(arrays["prompt_b"][step_idx], anchor[step_idx]) if "prompt_b" in arrays else None
            if "monolithic" in arrays:
                row["d_t_mono_to_poe"] = row["d_t_mono"]
            if "pstar_sdipc" in arrays:
                row["d_t_pstar_sdipc"] = mse(arrays["pstar_sdipc"][step_idx], anchor[step_idx])
                if "monolithic" in arrays:
                    row["d_t_pstar_sdipc_to_mono"] = mse(
                        arrays["pstar_sdipc"][step_idx], arrays["monolithic"][step_idx]
                    )
            traj_records.append(row)

        pair_seed_terminal_anchor[base["pair_slug"]].append((seed, base, anchor[-1].copy()))

    for pair_slug, entries in sorted(pair_seed_terminal_anchor.items()):
        if len(entries) < 2:
            continue
        for (seed_i, base_i, z_i), (seed_j, _base_j, z_j) in combinations(entries, 2):
            within_records.append(
                {
                    "pair": base_i["pair"],
                    "c1": base_i["c1"],
                    "c2": base_i["c2"],
                    "pair_slug": pair_slug,
                    "qualitative_pair_slug": base_i["qualitative_pair_slug"],
                    "seed_i": int(seed_i),
                    "seed_j": int(seed_j),
                    "model_family": "sdxl",
                    "model_id": model_id,
                    "taxonomy_group_key": base_i["taxonomy_group_key"],
                    "taxonomy_group_label": base_i["taxonomy_group_label"],
                    "is_representative_pair": bool(base_i["is_representative_pair"]),
                    "logical_anchor": ANCHOR_KEY,
                    "logical_anchor_label": ANCHOR_LABEL,
                    "d_within_and": mse(z_i, z_j),
                    "d_within_poe": mse(z_i, z_j),
                }
            )

    summary = {
        "pilot_dir": str(pilot_dir),
        "n_pair_seed_records": len(per_seed_records),
        "n_trajectory_records": len(traj_records),
        "n_within_records": len(within_records),
        "n_pairs": len({row["pair_slug"] for row in per_seed_records}),
        "n_seeds": len({row["seed"] for row in per_seed_records}),
        "logical_anchor": ANCHOR_KEY,
        "logical_anchor_label": ANCHOR_LABEL,
        "missing_conditions": {
            slug: sorted(conds) for slug, conds in sorted(missing_conditions.items()) if conds
        },
    }
    return per_seed_records, traj_records, within_records, summary


def _candidate_probe_paths(pilot_dir: Path, filename: str) -> list[Path]:
    paths = []
    root_candidate = pilot_dir / filename
    if root_candidate.exists():
        paths.append(root_candidate)
    for seed_dir in sorted(path for path in pilot_dir.iterdir() if path.is_dir() and path.name.startswith("seed_")):
        candidate = seed_dir / filename
        if candidate.exists():
            paths.append(candidate)
    return paths


def aggregate_blip_vqa(pilot_dir: Path) -> list[dict[str, Any]] | None:
    rows: list[dict[str, Any]] = []
    for path in _candidate_probe_paths(pilot_dir, "blip_vqa_scores.json"):
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            rows.extend(payload)
    return rows or None


def aggregate_joint_probes(pilot_dir: Path) -> dict[str, Any] | None:
    probe_records: list[dict[str, Any]] = []
    image_scores: list[dict[str, Any]] = []
    for path in _candidate_probe_paths(pilot_dir, "joint_probe_scores.json"):
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            probe_records.extend(payload.get("probe_records", []))
            image_scores.extend(payload.get("image_scores", []))
        elif isinstance(payload, list):
            image_scores.extend(payload)
    if not probe_records and not image_scores:
        return None
    try:
        try:
            from eval_joint_probes import summarize_pairs
        except ImportError:
            from scripts.eval_joint_probes import summarize_pairs
        pair_summaries = summarize_pairs(image_scores) if image_scores else []
    except Exception:
        pair_summaries = []
    return {
        "probe_records": probe_records,
        "image_scores": image_scores,
        "pair_summaries": pair_summaries,
    }


def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    per_seed_records, traj_records, within_records, summary = build_metrics(
        pilot_dir=pilot_dir,
        model_id=args.model_id,
    )

    (metrics_dir / "per_seed_distances.json").write_text(json.dumps(per_seed_records, indent=2))
    (metrics_dir / "trajectory_distances.json").write_text(json.dumps(traj_records, indent=2))
    (metrics_dir / "within_and_distances.json").write_text(json.dumps(within_records, indent=2))
    (metrics_dir / "taxonomy_manifest.json").write_text(
        json.dumps(
            {
                **taxonomy_manifest_payload(),
                "model_family": "sdxl",
                "model_id": args.model_id,
                "logical_anchor": ANCHOR_KEY,
                "logical_anchor_label": ANCHOR_LABEL,
                "main_paper_route": "sdxl_native_pilot_bundle",
            },
            indent=2,
        )
    )

    probe_summary: dict[str, Any] = {}
    if args.copy_probes:
        blip_rows = aggregate_blip_vqa(pilot_dir)
        if blip_rows:
            (metrics_dir / "blip_vqa_scores.json").write_text(json.dumps(blip_rows, indent=2))
            probe_summary["blip_vqa_records"] = len(blip_rows)
        joint_payload = aggregate_joint_probes(pilot_dir)
        if joint_payload:
            (metrics_dir / "joint_probe_scores.json").write_text(json.dumps(joint_payload, indent=2))
            probe_summary["joint_probe_records"] = len(joint_payload.get("probe_records", []))
            probe_summary["joint_probe_image_scores"] = len(joint_payload.get("image_scores", []))

    run_config = {
        "pilot_dir": str(pilot_dir),
        "output_dir": str(output_dir),
        "model_family": "sdxl",
        "model_id": args.model_id,
        "logical_anchor": ANCHOR_KEY,
        "logical_anchor_label": ANCHOR_LABEL,
        "bundle_summary": summary,
        "probe_summary": probe_summary,
    }
    (metrics_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print(f"SDXL-native metrics bundle written to {output_dir}")
    print(f"  metrics/per_seed_distances.json   → {metrics_dir / 'per_seed_distances.json'}")
    print(f"  metrics/trajectory_distances.json → {metrics_dir / 'trajectory_distances.json'}")
    print(f"  metrics/within_and_distances.json → {metrics_dir / 'within_and_distances.json'}")
    if args.copy_probes:
        if (metrics_dir / "joint_probe_scores.json").exists():
            print(f"  metrics/joint_probe_scores.json   → {metrics_dir / 'joint_probe_scores.json'}")
        if (metrics_dir / "blip_vqa_scores.json").exists():
            print(f"  metrics/blip_vqa_scores.json      → {metrics_dir / 'blip_vqa_scores.json'}")


if __name__ == "__main__":
    main()
