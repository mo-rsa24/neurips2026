#!/usr/bin/env python3
"""Summarize progress for the distributed interaction-gap rerun."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from taxonomy_manifest import GROUP_ORDER, GROUP_SPECS, qualitative_pair_slug


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--claim-timeout-minutes", type=int, default=720)
    parser.add_argument("--clear-stale-claims", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _expected_layout(pilot_dir: Path) -> tuple[list[int], list[tuple[str, str]]]:
    manifest = pilot_dir / "sdxl_qualitative_run_manifest.json"
    if manifest.exists():
        payload = _load_json(manifest)
        seeds = [int(x) for x in payload.get("seeds", [])]
        pairs = []
        for row in payload.get("selected_pairs", []):
            group = str(row["taxonomy_group_key"])
            pair = tuple(row["pair"])
            pairs.append((group, qualitative_pair_slug(pair[0], pair[1])))
        if seeds and pairs:
            return seeds, pairs
    pairs = []
    for spec in GROUP_SPECS:
        for c1, c2 in spec["pairs"]:
            pairs.append((spec["key"], qualitative_pair_slug(c1, c2)))
    return [42, 1, 2, 3, 4], pairs


def _required_base_outputs(pair_dir: Path) -> tuple[Path, ...]:
    return (
        pair_dir / "poe.png",
        pair_dir / "monolithic.png",
        pair_dir / "grid_assets.json",
        pair_dir / "grid_assets" / "trajectory_flat_poe.npy",
        pair_dir / "grid_assets" / "trajectory_flat_monolithic.npy",
        pair_dir / "grid_assets" / "interaction_gap" / "reference_gap_summary.json",
    )


def _is_complete(pair_dir: Path) -> bool:
    return all(path.exists() for path in _required_base_outputs(pair_dir))


def _claim_state(pair_dir: Path, timeout_minutes: int) -> tuple[str, dict[str, Any] | None]:
    claim_path = pair_dir / ".run_claim.json"
    if not claim_path.exists():
        return "none", None
    try:
        payload = _load_json(claim_path)
    except Exception:
        return "stale", None
    started = payload.get("started_at_epoch")
    if started is None:
        return "stale", payload
    try:
        age = time.time() - float(started)
    except Exception:
        return "stale", payload
    if age > timeout_minutes * 60:
        return "stale", payload
    return "active", payload


def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir).expanduser().resolve()
    seeds, pairs = _expected_layout(pilot_dir)

    complete = claimed = stale = missing = 0
    by_group = defaultdict(lambda: defaultdict(int))
    by_seed = defaultdict(lambda: defaultdict(int))
    stale_claim_paths: list[Path] = []

    for seed in seeds:
        for group_key, pair_slug in pairs:
            pair_dir = pilot_dir / f"seed_{seed}" / group_key / pair_slug
            state = "missing"
            if _is_complete(pair_dir):
                state = "complete"
                complete += 1
            else:
                claim_state, _claim = _claim_state(pair_dir, args.claim_timeout_minutes)
                if claim_state == "active":
                    state = "claimed"
                    claimed += 1
                elif claim_state == "stale":
                    state = "stale"
                    stale += 1
                    stale_claim_paths.append(pair_dir / ".run_claim.json")
                else:
                    missing += 1
            by_group[group_key][state] += 1
            by_seed[seed][state] += 1

    if args.clear_stale_claims:
        for path in stale_claim_paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    total = complete + claimed + stale + missing
    print(f"Pilot dir: {pilot_dir}")
    print(f"Total pair-seed records: {total}")
    print(f"Complete: {complete}")
    print(f"Claimed/in-progress: {claimed}")
    print(f"Stale claims: {stale}")
    print(f"Missing: {missing}")
    print()
    print("By group:")
    for group_key in GROUP_ORDER:
        stats = by_group[group_key]
        print(
            f"  {group_key:<40} complete={stats['complete']:>3} "
            f"claimed={stats['claimed']:>3} stale={stats['stale']:>3} missing={stats['missing']:>3}"
        )
    print()
    print("By seed:")
    for seed in seeds:
        stats = by_seed[seed]
        print(
            f"  seed_{seed:<3} complete={stats['complete']:>3} "
            f"claimed={stats['claimed']:>3} stale={stats['stale']:>3} missing={stats['missing']:>3}"
        )
    print()
    print("Next commands:")
    print(
        f"  Base rerun status refresh:\n"
        f"    python scripts/check_interaction_rerun_status.py --pilot-dir {pilot_dir}"
    )
    print(
        f"  SD-IPC repair after base completion:\n"
        f"    python scripts/repair_sdipc_pass.py --pilot-dir {pilot_dir} --num-workers 2 --worker-index 0\n"
        f"    python scripts/repair_sdipc_pass.py --pilot-dir {pilot_dir} --num-workers 2 --worker-index 1"
    )


if __name__ == "__main__":
    main()
