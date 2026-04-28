"""D3 — Attention overlap predicts PoE failure.

Tests **H3**: branch-wise cross-attention overlap on subject tokens
correlates with PoE joint-correctness failure on G4/G6, weakly on G5.

For each pair-seed in the pilot, at a small set of timesteps drawn from the
saved PoE trajectory, run two UNet forwards (branch A with prompt_a, branch
B with prompt_b) under attention-capture hooks. Aggregate cross-attention
maps for the subject tokens of each branch at ``res=16`` (with ``res=32`` as
optional ablation). Compute three overlap variants (IoU-soft, JS, mass) and
correlate with ``joint_correctness_score`` from the existing joint-probe
output.

Outputs:

- ``metrics/d3_overlap.json`` — per-pair-seed-step overlap values.
- ``metrics/d3_regression.json`` — per-group Spearman correlations between
  overlap and failure (1 - joint_correctness).

Cost: ~4 hours on a single GPU for the full pilot (300 cells × ~3 timesteps).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from attention_utils import capture_attention_at_step
from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    aggregate_branch_attention,
    overlap_scalar,
    select_subject_token_groups,
)
from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    ensure_dir,
    group_short_label,
    load_trajectory_snapshots,
    write_json,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    discover_pilot_pair_seeds,
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
    step_grid_for_pilot,
)


@dataclass
class OverlapRecord:
    pair_slug: str
    pair: tuple[str, str]
    taxonomy_group_key: str
    seed: int
    step_index: int
    timestep: int
    res: int
    iou_soft: float
    js: float
    mass: float


def _add_time_ids(*, height: int, width: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def _capture_branch_attention(
    *,
    unet,
    latents: torch.Tensor,
    timestep: int,
    seq_emb: torch.Tensor,
    pool_emb: torch.Tensor,
    height: int,
    width: int,
    scheduler,
):
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    latent_input = scheduler.scale_model_input(latents, timestep_tensor)
    time_ids = _add_time_ids(height=height, width=width, batch_size=latents.shape[0], device=latents.device, dtype=latents.dtype)
    added_cond = {"text_embeds": pool_emb, "time_ids": time_ids}
    return capture_attention_at_step(
        unet,
        latent_input,
        timestep_tensor,
        encoder_hidden_states=seq_emb,
        added_cond_kwargs=added_cond,
    )


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or y.size < 3 or x.size != y.size:
        return float("nan")
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1e-12:
        return float("nan")
    return float((rx @ ry) / denom)


def _read_joint_correctness(pilot_dir: Path) -> dict[tuple[str, int, str], float]:
    """Build a (pair_slug, seed, condition) -> joint_correctness lookup."""
    candidates = list(pilot_dir.rglob("joint_probe_scores.json"))
    if not candidates:
        return {}
    out: dict[tuple[str, int, str], float] = {}
    for path in candidates:
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        records = data.get("image_scores") or data.get("records") or []
        for r in records:
            slug = str(r.get("pair_slug") or "")
            seed = int(r.get("seed") or -1)
            cond = str(r.get("condition") or "")
            score = r.get("joint_correctness_score")
            if score is None:
                score = r.get("score")
            if slug and seed >= 0 and cond and score is not None:
                out[(slug, seed, cond)] = float(score)
    return out


def run_d3(
    *,
    output_run_dir: Path,
    pilot_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
    num_inference_steps: int,
    height: int,
    width: int,
    n_snapshots: int,
    resolutions: Iterable[int],
    pair_filter: list[str] | None,
    seed_filter: list[int] | None,
    group_filter: list[str] | None,
    snapshot_window_around_onset: int,
) -> Path:
    pilot = discover_pilot_pair_seeds(
        pilot_dir,
        pair_filter=pair_filter,
        seed_filter=seed_filter,
        group_filter=group_filter,
    )
    if not pilot:
        raise RuntimeError(f"No pilot pair-seed cells found at {pilot_dir}")

    models = load_sdxl_models(model_id=model_id, device=device, dtype=dtype)
    scheduler = load_ddim_scheduler(model_id)
    scheduler.set_timesteps(num_inference_steps)

    unet = models["unet"]
    tokenizer = models["tokenizer"]

    records: list[OverlapRecord] = []
    grid = step_grid_for_pilot(num_inference_steps, n_snapshots)

    for cell in pilot:
        seq_a, pool_a = encode_prompt_sdxl(cell.prompt_a, models=models, device=device, dtype=dtype)
        seq_b, pool_b = encode_prompt_sdxl(cell.prompt_b, models=models, device=device, dtype=dtype)
        groups_a = select_subject_token_groups(tokenizer, cell.prompt_a)
        groups_b = select_subject_token_groups(tokenizer, cell.prompt_b)

        snapshots = load_trajectory_snapshots(
            cell.trajectory_flat_poe_path,
            step_indices=grid,
            scheduler=scheduler,
            device=device,
            dtype=dtype,
        )
        for snap in snapshots:
            for res in resolutions:
                store_a = _capture_branch_attention(
                    unet=unet,
                    latents=snap.latent,
                    timestep=snap.timestep_int,
                    seq_emb=seq_a,
                    pool_emb=pool_a,
                    height=cell.height,
                    width=cell.width,
                    scheduler=scheduler,
                )
                store_b = _capture_branch_attention(
                    unet=unet,
                    latents=snap.latent,
                    timestep=snap.timestep_int,
                    seq_emb=seq_b,
                    pool_emb=pool_b,
                    height=cell.height,
                    width=cell.width,
                    scheduler=scheduler,
                )
                map_a = aggregate_branch_attention(store_a, token_groups=groups_a, res=res)
                map_b = aggregate_branch_attention(store_b, token_groups=groups_b, res=res)
                records.append(
                    OverlapRecord(
                        pair_slug=cell.pair_slug,
                        pair=(cell.prompt_a, cell.prompt_b),
                        taxonomy_group_key=cell.taxonomy_group_key,
                        seed=cell.seed,
                        step_index=snap.step_index,
                        timestep=snap.timestep_int,
                        res=int(res),
                        iou_soft=overlap_scalar(map_a, map_b, kind="iou_soft"),
                        js=overlap_scalar(map_a, map_b, kind="js"),
                        mass=overlap_scalar(map_a, map_b, kind="mass"),
                    )
                )

    metrics_dir = ensure_dir(output_run_dir / "metrics")
    overlap_path = metrics_dir / "d3_overlap.json"
    regression_path = metrics_dir / "d3_regression.json"
    write_json(
        overlap_path,
        {
            "n_snapshots": n_snapshots,
            "resolutions": list(resolutions),
            "records": [r.__dict__ for r in records],
        },
    )

    correctness = _read_joint_correctness(pilot_dir)
    by_group_metric: dict[str, dict[str, dict[str, float]]] = {}
    for res in resolutions:
        for metric in ("iou_soft", "js", "mass"):
            for group_key in sorted({r.taxonomy_group_key for r in records}):
                rows = [
                    r
                    for r in records
                    if r.res == int(res) and r.taxonomy_group_key == group_key
                ]
                xs = []
                ys = []
                for r in rows:
                    score = correctness.get((r.pair_slug, r.seed, "poe"))
                    if score is None:
                        continue
                    xs.append(getattr(r, metric))
                    ys.append(1.0 - float(score))
                if len(xs) < 3:
                    continue
                rho = _spearman(np.array(xs), np.array(ys))
                by_group_metric.setdefault(f"res_{res}", {}).setdefault(metric, {})[group_key] = rho
    write_json(
        regression_path,
        {
            "spearman_overlap_vs_failure": by_group_metric,
            "groups": [group_short_label(k) for k in sorted({r.taxonomy_group_key for r in records})],
        },
    )
    return overlap_path


def main() -> None:
    parser = argparse.ArgumentParser(description="D3 — Attention overlap predicts PoE failure")
    parser.add_argument("--output-run-name", default="d3")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--n-snapshots", type=int, default=None)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[16])
    parser.add_argument("--pair-filter", nargs="*", default=None)
    parser.add_argument("--seed-filter", nargs="*", type=int, default=None)
    parser.add_argument("--group-filter", nargs="*", default=None)
    args = parser.parse_args()

    cfg = RunConfig()
    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype or cfg.dtype, device)
    model_id = args.model_id or cfg.model_id
    pilot_dir = Path(args.pilot_dir or cfg.paths.pilot_dir)
    output_run_dir = cfg.paths.output_root / args.output_run_name

    out = run_d3(
        output_run_dir=output_run_dir,
        pilot_dir=pilot_dir,
        device=device,
        dtype=dtype,
        model_id=model_id,
        num_inference_steps=args.num_inference_steps or cfg.num_inference_steps,
        height=args.height or cfg.height,
        width=args.width or cfg.width,
        n_snapshots=args.n_snapshots or cfg.diag.n_t_snapshots,
        resolutions=args.resolutions,
        pair_filter=args.pair_filter,
        seed_filter=args.seed_filter,
        group_filter=args.group_filter,
        snapshot_window_around_onset=cfg.diag.snapshot_window_around_onset,
    )
    print(f"D3 — wrote {out}")


if __name__ == "__main__":
    main()
