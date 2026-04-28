"""Shared utilities for D1-D4 diagnostics.

These helpers are intentionally light; heavy lifting belongs in the
individual diagnostic scripts. Keep this module dependency-light so smoke
tests can exercise it without loading SDXL.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def ensure_dir(path: Path | str) -> Path:
    """Create the directory ``path`` (and parents) if missing."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path | str, data: Any) -> Path:
    """Pretty-print ``data`` as JSON, creating parents."""
    p = Path(path)
    ensure_dir(p.parent)

    def _convert(obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            return _convert(asdict(obj))
        if isinstance(obj, dict):
            return {str(k): _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        if isinstance(obj, Path):
            return str(obj)
        return obj

    p.write_text(json.dumps(_convert(data), indent=2, sort_keys=False))
    return p


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


@dataclass
class TimestepSnapshot:
    """A single timestep snapshot extracted from a saved PoE trajectory."""

    step_index: int
    timestep_int: int
    latent: torch.Tensor


def load_trajectory_snapshots(
    trajectory_npy_path: Path | str,
    *,
    step_indices: Iterable[int],
    scheduler,
    device: torch.device,
    dtype: torch.dtype,
) -> list[TimestepSnapshot]:
    """Load specific step indices from a saved trajectory_flat_*.npy.

    The saved trajectory is either ``(num_steps[+1], C, H, W)`` or the flattened
    ``(num_steps[+1], C*H*W)`` produced by ``write_pair_grid_assets`` — both are
    accepted here. The scheduler's timestep schedule must match what was used at
    sampling time.
    """
    arr = np.load(str(trajectory_npy_path))
    snapshots: list[TimestepSnapshot] = []
    timesteps = scheduler.timesteps
    for step_index in step_indices:
        if step_index < 0 or step_index >= len(timesteps):
            continue
        if step_index >= arr.shape[0]:
            continue
        latent = torch.from_numpy(arr[step_index]).to(device=device, dtype=dtype)
        if latent.ndim == 1:
            # Flat row: reshape back to (4, side, side) assuming SDXL square latent.
            numel = latent.numel()
            side_sq = numel // 4
            side = int(round(side_sq ** 0.5))
            if 4 * side * side != numel:
                raise ValueError(
                    f"Cannot reshape flat latent of size {numel} into (4, side, side); "
                    f"trajectory file {trajectory_npy_path} is not a square 4-channel SDXL latent."
                )
            latent = latent.reshape(4, side, side)
        if latent.ndim == 3:
            latent = latent.unsqueeze(0)
        ts = timesteps[step_index]
        ts_int = int(ts.item()) if hasattr(ts, "item") else int(ts)
        snapshots.append(TimestepSnapshot(step_index=int(step_index), timestep_int=ts_int, latent=latent))
    return snapshots


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return float((a @ b) / (a.norm() * b.norm() + eps))


def variance_explained(target: torch.Tensor, predicted: torch.Tensor) -> float:
    """Return ``1 - ‖target - predicted‖^2 / ‖target‖^2``."""
    t = target.float().flatten()
    p = predicted.float().flatten()
    denom = t.pow(2).sum().clamp_min(1e-12)
    return float(1.0 - (t - p).pow(2).sum() / denom)


def projection_fraction(
    direction: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Fraction of ``target``'s squared norm aligned with ``direction``.

    Computes ``(<target, direction>^2) / (‖target‖^2 ‖direction‖^2)``. This is
    the cosine-squared, equivalent to "variance of target along direction".
    """
    d = direction.float().flatten()
    t = target.float().flatten()
    num = (d @ t) ** 2
    denom = (d.pow(2).sum() * t.pow(2).sum()).clamp_min(eps)
    return float(num / denom)


def group_short_label(taxonomy_group_key: str) -> str:
    """Map a long taxonomy key to ``G1``…``G6`` style short labels."""
    mapping = {
        "group1_cooccurrence": "G1",
        "group2_factorization": "G2",
        "group3_role_separable_object_scene": "G3",
        "group4_dual_object_composition": "G4",
        "group5_concept_prior_entanglement": "G5",
        "group6_coherent_collision": "G6",
    }
    return mapping.get(taxonomy_group_key, taxonomy_group_key[:6])
