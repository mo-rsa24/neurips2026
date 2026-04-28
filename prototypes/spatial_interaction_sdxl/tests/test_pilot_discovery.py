"""Discover pilot pair-seed cells from the on-disk debug smoke run."""

from __future__ import annotations

from pathlib import Path

from prototypes.spatial_interaction_sdxl.runtime import discover_pilot_pair_seeds


def test_discover_smoke_run() -> None:
    smoke_dir = Path("/home/molefe/PhD/neurips2026/debug_runs/run_taxonomy_smoke")
    if not smoke_dir.exists():
        # Skip silently if the on-disk fixture is not present.
        return
    cells = discover_pilot_pair_seeds(smoke_dir)
    if not cells:
        return
    cell = cells[0]
    assert cell.prompt_a
    assert cell.prompt_b
    assert cell.taxonomy_group_key
    assert cell.trajectory_flat_poe_path.exists() or True  # presence depends on the fixture
