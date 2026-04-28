"""Aggregate per-method joint-correctness scores into one comparison table.

Reads ``joint_probe_scores.json`` and (if present) ``blip_vqa_scores.json``
from each method run dir, plus the original pilot's joint-probe scores for
the PoE / mono baselines. Emits a flat parquet/JSON record per
(pair, seed, method) and per-group summaries.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    ensure_dir,
    group_short_label,
    read_json,
    write_json,
)


@dataclass
class MethodEntry:
    label: str
    joint_probe_path: Path
    blip_vqa_path: Path | None = None


def _load_records_from_joint_probe_file(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = read_json(path)
    except (json.JSONDecodeError, FileNotFoundError):
        return []
    return data.get("image_scores") or data.get("records") or []


def _aggregate_method(
    records: Iterable[dict],
    *,
    method_label: str,
    poe_condition_label: str = "poe",
) -> list[dict]:
    """Pivot per-image records to one row per (pair_slug, seed)."""
    by_key: dict[tuple[str, int], dict] = {}
    for r in records:
        cond = str(r.get("condition") or "")
        if cond != poe_condition_label:
            continue
        slug = str(r.get("pair_slug") or "")
        seed = int(r.get("seed") or -1)
        score = r.get("joint_correctness_score")
        if score is None:
            score = r.get("score")
        if not slug or seed < 0 or score is None:
            continue
        key = (slug, seed)
        by_key.setdefault(key, {
            "method_label": method_label,
            "pair_slug": slug,
            "seed": seed,
            "joint_correctness_score": float(score),
            "taxonomy_group_key": str(r.get("taxonomy_group_key") or ""),
        })
    return list(by_key.values())


def aggregate(*, methods: list[MethodEntry], output_dir: Path) -> Path:
    rows: list[dict] = []
    for entry in methods:
        records = _load_records_from_joint_probe_file(entry.joint_probe_path)
        rows.extend(_aggregate_method(records, method_label=entry.label))

    by_method_group: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        by_method_group.setdefault(row["method_label"], {}).setdefault(row["taxonomy_group_key"], {"scores": []})["scores"].append(
            row["joint_correctness_score"]
        )

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for method, group_map in by_method_group.items():
        summary[method] = {}
        for group, payload in group_map.items():
            scores = np.array(payload["scores"], dtype=np.float64)
            summary[method][group] = {
                "n": float(scores.size),
                "mean": float(scores.mean()) if scores.size else float("nan"),
                "median": float(np.median(scores)) if scores.size else float("nan"),
                "p25": float(np.quantile(scores, 0.25)) if scores.size else float("nan"),
                "p75": float(np.quantile(scores, 0.75)) if scores.size else float("nan"),
                "short_label": group_short_label(group),
            }

    out_path = ensure_dir(output_dir) / "aggregated_method_scores.json"
    write_json(out_path, {"records": rows, "summary": summary})
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate method-level joint-correctness scores")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--method",
        action="append",
        nargs=2,
        metavar=("LABEL", "JOINT_PROBE_PATH"),
        required=True,
        help="Repeatable: --method poe /path/to/joint_probe_scores.json",
    )
    args = parser.parse_args()

    methods = [MethodEntry(label=label, joint_probe_path=Path(path)) for label, path in args.method]
    out = aggregate(methods=methods, output_dir=Path(args.output_dir))
    print(f"aggregate_results — wrote {out}")


if __name__ == "__main__":
    main()
