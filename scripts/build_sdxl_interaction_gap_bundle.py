#!/usr/bin/env python3
"""Build an interaction-gap metrics bundle from SDXL pilot outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from taxonomy_manifest import GROUP_LABEL_BY_KEY, GROUP_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, help="Pilot root with seed_*/group/pair directories (interaction gap data).")
    parser.add_argument("--output-dir", required=True, help="Output bundle root.")
    parser.add_argument("--probe-dir", default=None, help="Separate pilot root containing joint_probe_scores.json files. Defaults to --pilot-dir if omitted.")
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _candidate_seed_dirs(pilot_dir: Path) -> list[Path]:
    return sorted(path for path in pilot_dir.iterdir() if path.is_dir() and path.name.startswith("seed_"))


def _iter_pair_dirs(pilot_dir: Path):
    for seed_dir in _candidate_seed_dirs(pilot_dir):
        seed = int(seed_dir.name.replace("seed_", ""))
        for group_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
            for pair_dir in sorted(path for path in group_dir.iterdir() if path.is_dir()):
                yield seed, group_dir.name, pair_dir


def _interaction_dir(pair_dir: Path) -> Path:
    return pair_dir / "grid_assets" / "interaction_gap"


def _third_mean(values: list[float], which: str) -> float:
    if not values:
        return 0.0
    n = len(values)
    cut = max(1, n // 3)
    if which == "early":
        subset = values[:cut]
    elif which == "late":
        subset = values[-cut:]
    else:
        raise ValueError(which)
    return float(np.mean(subset)) if subset else 0.0


def _load_semantic_gap_rows(pilot_dir: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for seed_dir in _candidate_seed_dirs(pilot_dir):
        probe_path = seed_dir / "joint_probe_scores.json"
        if not probe_path.exists():
            continue
        payload = _load_json(probe_path)
        image_scores = payload.get("image_scores", [])
        by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in image_scores:
            by_key[(row["pair_slug"], int(row["seed"]))][row["condition"]] = row
        for (pair_slug, seed), cond_rows in by_key.items():
            mono = cond_rows.get("mono")
            poe = cond_rows.get("poe")
            if mono is None or poe is None:
                continue
            mono_score = mono.get("joint_correctness_score")
            poe_score = poe.get("joint_correctness_score")
            if mono_score is None or poe_score is None:
                continue
            group_key = mono.get("taxonomy_group_key") or poe.get("taxonomy_group_key")
            rows[(group_key, pair_slug, seed)] = {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": mono.get("taxonomy_group_label") or GROUP_LABEL_BY_KEY.get(group_key, group_key),
                "pair_slug": pair_slug,
                "seed": seed,
                "joint_correctness_mono": float(mono_score),
                "joint_correctness_poe": float(poe_score),
                "semantic_gap": float(mono_score) - float(poe_score),
                "semantic_failure": 1.0 - float(poe_score),
            }
    return rows


def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    probe_dir = Path(args.probe_dir).expanduser().resolve() if args.probe_dir else pilot_dir
    out_root = Path(args.output_dir).expanduser().resolve()
    metrics_dir = out_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    timeseries_rows: list[dict[str, Any]] = []
    pair_summary_rows: list[dict[str, Any]] = []
    representative_rows: list[dict[str, Any]] = []
    by_group_step: dict[tuple[str, int], list[float]] = defaultdict(list)

    for seed, group_key, pair_dir in _iter_pair_dirs(pilot_dir):
        idir = _interaction_dir(pair_dir)
        ts_path = idir / "reference_gap_timeseries.json"
        summary_path = idir / "reference_gap_summary.json"
        if not ts_path.exists() or not summary_path.exists():
            continue

        ts_rows = _load_json(ts_path)
        summary_payload = _load_json(summary_path)
        artifact_paths = summary_payload.get("artifact_paths", {})
        rel_pair_dir = str(pair_dir.relative_to(pilot_dir))
        is_representative = "delta_ref_peak_absmap" in artifact_paths or "representative" in pair_dir.name

        delta_ref_values = []
        for row in ts_rows:
            timeseries_rows.append(row)
            delta_ref = float(row["delta_ref_eps_l2"])
            delta_ref_values.append(delta_ref)
            by_group_step[(group_key, int(row["step"]))].append(delta_ref)

        summary = summary_payload.get("summary", {})
        pair_row = {
            "taxonomy_group_key": group_key,
            "taxonomy_group_label": summary_payload.get("taxonomy_group_label") or GROUP_LABEL_BY_KEY.get(group_key, group_key),
            "pair_slug": summary_payload["pair_slug"],
            "seed": int(summary_payload["seed"]),
            "pair_dir": rel_pair_dir,
            "gamma_ref_uniform": float(summary.get("gamma_ref_uniform", np.mean(delta_ref_values) if delta_ref_values else 0.0)),
            "gamma_poe_uniform": float(summary.get("gamma_poe_uniform", 0.0)),
            "gamma_early_ref": _third_mean(delta_ref_values, "early"),
            "gamma_late_ref": _third_mean(delta_ref_values, "late"),
            "peak_ref": float(summary.get("delta_ref_peak_value", max(delta_ref_values) if delta_ref_values else 0.0)),
            "peak_step_ref": int(summary.get("delta_ref_peak_step", int(np.argmax(delta_ref_values)) if delta_ref_values else 0)),
            "onset_step_ref": int(summary.get("delta_ref_onset_step", 0)),
            "traj_mse_terminal": float(summary.get("traj_mse_terminal", 0.0)),
            "traj_cosdist_mean": float(summary.get("traj_cosdist_mean", 0.0)),
            "interaction_gap_mode": summary_payload.get("interaction_gap_mode", "reference_and_poe"),
            "artifact_paths": artifact_paths,
        }
        pair_summary_rows.append(pair_row)
        if any(key in artifact_paths for key in ("delta_ref_peak_absmap", "delta_poe_peak_absmap")):
            representative_rows.append(pair_row)

    group_summary_rows: list[dict[str, Any]] = []
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pair_summary_rows:
        by_group[row["taxonomy_group_key"]].append(row)
    for group_key in GROUP_ORDER:
        rows = by_group.get(group_key, [])
        if not rows:
            continue
        group_curve = []
        max_step = max(step for gk, step in by_group_step if gk == group_key)
        for step in range(max_step + 1):
            vals = by_group_step.get((group_key, step), [])
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            group_curve.append(
                {
                    "step": int(step),
                    "gamma_t_ref_mean": float(arr.mean()),
                    "gamma_t_ref_sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
                    "n": int(len(arr)),
                }
            )
        gamma_vals = np.asarray([row["gamma_ref_uniform"] for row in rows], dtype=np.float64)
        peak_vals = np.asarray([row["peak_ref"] for row in rows], dtype=np.float64)
        peak_step_vals = np.asarray([row["peak_step_ref"] for row in rows], dtype=np.float64)
        group_summary_rows.append(
            {
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": GROUP_LABEL_BY_KEY.get(group_key, group_key),
                "n_pair_seed_records": int(len(rows)),
                "gamma_ref_uniform_mean": float(gamma_vals.mean()),
                "gamma_ref_uniform_sem": float(gamma_vals.std(ddof=1) / np.sqrt(len(gamma_vals))) if len(gamma_vals) > 1 else 0.0,
                "peak_ref_mean": float(peak_vals.mean()),
                "peak_ref_sem": float(peak_vals.std(ddof=1) / np.sqrt(len(peak_vals))) if len(peak_vals) > 1 else 0.0,
                "peak_step_ref_mean": float(peak_step_vals.mean()),
                "peak_step_ref_sem": float(peak_step_vals.std(ddof=1) / np.sqrt(len(peak_step_vals))) if len(peak_step_vals) > 1 else 0.0,
                "gamma_t_ref_curve": group_curve,
            }
        )

    semantic_rows = _load_semantic_gap_rows(probe_dir)
    bridge_rows: list[dict[str, Any]] = []
    for row in pair_summary_rows:
        key = (row["taxonomy_group_key"], row["pair_slug"], row["seed"])
        semantic = semantic_rows.get(key)
        if not semantic:
            continue
        bridge_rows.append({**row, **semantic})

    (metrics_dir / "reference_gap_timeseries.json").write_text(json.dumps(timeseries_rows, indent=2))
    (metrics_dir / "reference_gap_pair_summary.json").write_text(json.dumps(pair_summary_rows, indent=2))
    (metrics_dir / "reference_gap_group_summary.json").write_text(json.dumps(group_summary_rows, indent=2))
    (metrics_dir / "reference_gap_semantic_bridge.json").write_text(json.dumps(bridge_rows, indent=2))
    (metrics_dir / "reference_gap_representatives.json").write_text(json.dumps(representative_rows, indent=2))

    print(f"Wrote interaction-gap bundle to {out_root}")


if __name__ == "__main__":
    main()
