"""Common helpers for semantic-baseline qualification.

This module keeps the existing plot stack importable and provides the minimal
selection logic needed by the taxonomy/groupwise reporting path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def resolve_joint_probe_path(data_dir: Path) -> Path:
    candidate = data_dir / "metrics" / "joint_probe_scores.json"
    if candidate.exists():
        return candidate
    return data_dir / "joint_probe_scores.json"


def resolve_semantic_audit_path(data_dir: Path) -> Path:
    candidate = data_dir / "metrics" / "semantic_baseline_audit.json"
    if candidate.exists():
        return candidate
    return data_dir / "semantic_baseline_audit.json"


def _seed_summaries_from_image_scores(image_scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not image_scores:
        return []
    df = pd.DataFrame(image_scores)
    if df.empty:
        return []
    mono = df[df["condition"] == "mono"].copy()
    if mono.empty:
        return []
    rows = []
    for (_, row) in mono.groupby(["pair_slug", "seed"]).first().iterrows():
        rows.append(
            {
                "pair_slug": row["pair_slug"],
                "taxonomy_group_key": row.get("taxonomy_group_key"),
                "seed": int(row["seed"]),
                "semantic_pass": bool(row.get("semantic_pass", False)),
                "high_confidence_pass": bool(row.get("high_confidence_pass", False)),
                "joint_correctness_score": (
                    float(row["joint_correctness_score"])
                    if row.get("joint_correctness_score") is not None
                    else None
                ),
            }
        )
    return rows


def _pair_summaries_from_seed_summaries(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not seed_rows:
        return []
    df = pd.DataFrame(seed_rows)
    rows = []
    for pair_slug, sub in df.groupby("pair_slug"):
        rows.append(
            {
                "pair_slug": pair_slug,
                "taxonomy_group_key": sub["taxonomy_group_key"].iloc[0],
                "n_seeds": int(sub["seed"].nunique()),
                "semantic_pass_rate": float(sub["semantic_pass"].mean()),
                "high_confidence_pass_rate": float(sub["high_confidence_pass"].mean()),
            }
        )
    return rows


def build_audit_from_joint_probe_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        image_scores = payload.get("image_scores", [])
        pair_summaries = payload.get("pair_summaries", [])
    else:
        image_scores = payload
        pair_summaries = []

    seed_summaries = _seed_summaries_from_image_scores(image_scores)
    if not pair_summaries:
        pair_summaries = _pair_summaries_from_seed_summaries(seed_summaries)
    return {
        "source": str(path),
        "pair_summaries": pair_summaries,
        "seed_summaries": seed_summaries,
    }


def select_qualified_pair_slugs(
    audit: dict[str, Any],
    *,
    scope: str = "pair_qualified",
    mono_pass_threshold: float = 0.75,
    mono_seed_gate: str = "semantic",
) -> tuple[set[str], set[tuple[str, int]]]:
    pair_rows = audit.get("pair_summaries", [])
    seed_rows = audit.get("seed_summaries", [])

    qualified_pairs: set[str] = set()
    for row in pair_rows:
        rate = row.get("semantic_pass_rate")
        if rate is None:
            rate = row.get("high_confidence_pass_rate")
        if rate is not None and float(rate) >= mono_pass_threshold:
            qualified_pairs.add(str(row["pair_slug"]))

    qualified_seed_pairs: set[tuple[str, int]] = set()
    for row in seed_rows:
        keep = bool(row.get("semantic_pass", False))
        if mono_seed_gate == "high_confidence":
            keep = bool(row.get("high_confidence_pass", False))
        if keep:
            qualified_seed_pairs.add((str(row["pair_slug"]), int(row["seed"])))

    if scope == "full":
        all_pairs = {str(row["pair_slug"]) for row in pair_rows}
        return all_pairs, qualified_seed_pairs
    if scope == "seed_qualified":
        return qualified_pairs, qualified_seed_pairs
    return qualified_pairs, qualified_seed_pairs
