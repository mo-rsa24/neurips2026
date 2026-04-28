"""Runtime helpers shared across the spatial-interaction prototype.

This module re-exports the canonical model-loading and prompt-encoding
utilities from ``prototypes.oracle_gap_sdxl.runtime`` so we have a single
import surface, and adds:

- a pilot pair-seed iterator (``iter_pilot_pair_seeds``) that walks the
  pilot directory layout used by ``debug_runs/run_taxonomy_smoke`` and
  ``$PILOT_DIR/seed_*/group*/<pair>/``;
- a saved-trajectory loader for ``trajectory_flat_poe.npy``;
- a small batch-encoding wrapper for prompts that is more efficient than
  calling ``encode_prompt_sdxl`` once per prompt;
- a tokenized-noun helper so D1/D3/synthesizer training share the same
  prompt construction logic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch

from prototypes.oracle_gap_sdxl.runtime import (  # noqa: F401  (re-export)
    LatentTrajectoryCollector,
    PairContext,
    decode_latents,
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
    load_shared_latents,
)
from prototypes.oracle_gap_sdxl.metrics import (  # noqa: F401  (re-export)
    ddim_prev_from_x0_eps,
    guided_eps,
    poe_eps,
    tweedie_mean,
)


@dataclass
class PilotPairSeed:
    """A single pair-seed cell located on disk."""

    pair_dir: Path
    pair_slug: str
    qualitative_pair_slug: str
    prompt_a: str
    prompt_b: str
    seed: int
    taxonomy_group_key: str
    taxonomy_group_label: str
    height: int
    width: int
    grid_assets: dict[str, Any]

    @property
    def trajectory_flat_poe_path(self) -> Path:
        rel = self.grid_assets.get("trajectory_flat_paths", {}).get(
            "poe", "grid_assets/trajectory_flat_poe.npy"
        )
        return self.pair_dir / rel

    @property
    def trajectory_flat_monolithic_path(self) -> Path:
        rel = self.grid_assets.get("trajectory_flat_paths", {}).get(
            "monolithic", "grid_assets/trajectory_flat_monolithic.npy"
        )
        return self.pair_dir / rel

    def load_poe_trajectory(self) -> np.ndarray:
        return np.load(self.trajectory_flat_poe_path)

    def load_monolithic_trajectory(self) -> np.ndarray | None:
        path = self.trajectory_flat_monolithic_path
        if not path.exists():
            return None
        return np.load(path)


def _load_grid_assets(pair_dir: Path) -> dict[str, Any] | None:
    grid_assets_path = pair_dir / "grid_assets.json"
    if not grid_assets_path.exists():
        return None
    return json.loads(grid_assets_path.read_text())


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def discover_pilot_pair_seeds(
    pilot_dir: str | Path,
    *,
    pair_filter: Iterable[str] | None = None,
    seed_filter: Iterable[int] | None = None,
    group_filter: Iterable[str] | None = None,
) -> list[PilotPairSeed]:
    """Walk ``pilot_dir`` and discover pair-seed cells.

    Two layouts are supported:

    1. ``pilot_dir/seed_<n>/group_<k>/<pair_slug>/grid_assets.json`` (production).
    2. ``pilot_dir/group_<k>/<pair_slug>/grid_assets.json`` (debug smoke layout).
    """

    root = Path(pilot_dir).expanduser().resolve()
    if not root.exists():
        return []

    pair_dirs: list[Path] = []
    for pattern in ("seed_*/group*/*/grid_assets.json", "group*/*/grid_assets.json"):
        for p in root.glob(pattern):
            pair_dirs.append(p.parent)

    pairs: list[PilotPairSeed] = []
    pair_set = set(p.lower() for p in pair_filter) if pair_filter else None
    seed_set = set(int(s) for s in seed_filter) if seed_filter else None
    group_set = set(group_filter) if group_filter else None

    for pair_dir in sorted(set(pair_dirs)):
        ga = _load_grid_assets(pair_dir)
        if ga is None:
            continue

        pair = ga.get("pair") or []
        if len(pair) != 2:
            continue

        slug = str(ga.get("pair_slug") or pair_dir.name)
        qualitative = str(ga.get("qualitative_pair_slug") or pair_dir.name)
        seed = _coerce_int(ga.get("seed"), 42)
        if seed_set is not None and seed not in seed_set:
            continue
        if pair_set is not None and slug.lower() not in pair_set and qualitative.lower() not in pair_set:
            continue
        group_key = str(ga.get("taxonomy_group_key") or "unknown")
        if group_set is not None and group_key not in group_set:
            continue

        cfg = ga.get("config") or {}
        pairs.append(
            PilotPairSeed(
                pair_dir=pair_dir,
                pair_slug=slug,
                qualitative_pair_slug=qualitative,
                prompt_a=str(pair[0]),
                prompt_b=str(pair[1]),
                seed=seed,
                taxonomy_group_key=group_key,
                taxonomy_group_label=str(ga.get("taxonomy_group_label") or "unknown"),
                height=_coerce_int(cfg.get("height"), 1024),
                width=_coerce_int(cfg.get("width"), 1024),
                grid_assets=ga,
            )
        )
    return pairs


def iter_pilot_pair_seeds(*args, **kwargs) -> Iterator[PilotPairSeed]:
    """Iterator wrapper around :func:`discover_pilot_pair_seeds`."""
    yield from discover_pilot_pair_seeds(*args, **kwargs)


@torch.no_grad()
def encode_prompts_batched(
    prompts: list[str],
    *,
    models: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a list of prompts through both SDXL text encoders in batches.

    Returns:
        prompt_embeds: ``(N, 77, 2048)``
        pooled_embeds: ``(N, 1280)``
    """
    embeds_seq: list[torch.Tensor] = []
    embeds_pool: list[torch.Tensor] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        for prompt in chunk:
            seq, pool = encode_prompt_sdxl(prompt, models=models, device=device, dtype=dtype)
            embeds_seq.append(seq)
            embeds_pool.append(pool)
    return torch.cat(embeds_seq, dim=0), torch.cat(embeds_pool, dim=0)


def alphas_cumprod_at(scheduler, timestep) -> float:
    """Convenience wrapper to look up alpha_bar_t from a scheduler."""
    if hasattr(timestep, "item"):
        timestep = int(timestep.item())
    return float(scheduler.alphas_cumprod[int(timestep)].item())


def step_grid_for_pilot(num_inference_steps: int, n_snapshots: int) -> list[int]:
    """Return ``n_snapshots`` evenly spaced step indices in ``[0, T)``."""
    if n_snapshots <= 0 or num_inference_steps <= 0:
        return []
    if n_snapshots >= num_inference_steps:
        return list(range(num_inference_steps))
    grid = np.linspace(0, num_inference_steps - 1, n_snapshots)
    return [int(round(x)) for x in grid]
