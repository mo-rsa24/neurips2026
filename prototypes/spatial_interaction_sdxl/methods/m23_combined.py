"""M2+M3 combined inference runner.

At active timesteps:
1. Use ê_J = f(e_A, e_B, e_empty) as the joint conditioning (M2-replace).
2. Apply AD-PoE inner loop on x_t against branch-wise attention overlap (M3).
3. Take the standard joint denoise step from the optimized x_t under ê_J.

Outside the active window the sampler falls back to vanilla PoE composition.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.attention.adpoe_sampler import (
    run_adpoe_sampling,
)
from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.diagnostics.shared import ensure_dir, write_json
from prototypes.spatial_interaction_sdxl.embeddings.infer import load_synthesizer, synthesize_joint
from prototypes.spatial_interaction_sdxl.methods._sampling import (
    initial_latents_for_pair,
    write_decoded_image,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    decode_latents,
    discover_pilot_pair_seeds,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
)


@dataclass
class M23RunRecord:
    pair_slug: str
    seed: int
    taxonomy_group_key: str
    image_path: str
    elapsed_s: float
    mean_overlap_before: float
    mean_overlap_after: float


def run_m23(
    *,
    output_run_dir: Path,
    pilot_dir: Path,
    synthesizer_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
    num_inference_steps: int,
    guidance_scale: float,
    inner_steps: int,
    inner_lr: float,
    overlap_loss: str,
    coverage_weight: float,
    anchor_weight: float,
    skip_threshold: float,
    active_t_lo_frac: float,
    active_t_hi_frac: float,
    attn_resolution: int,
    layers: list[str],
    pair_filter: list[str] | None,
    seed_filter: list[int] | None,
    group_filter: list[str] | None,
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
    synth = load_synthesizer(synthesizer_path, device=device, dtype=torch.float32)

    pairs_root = ensure_dir(output_run_dir / "pairs")
    records: list[M23RunRecord] = []

    for cell in pilot:
        cell_dir = ensure_dir(pairs_root / cell.pair_slug / f"seed_{cell.seed}")
        init_latents, euler_sigma = initial_latents_for_pair(cell=cell, models=models, device=device, dtype=dtype)

        synth_out = synthesize_joint(synth, prompt_a=cell.prompt_a, prompt_b=cell.prompt_b, models=models, device=device, dtype=dtype)
        seq_j_hat = synth_out.seq.to(device=device, dtype=dtype)
        pool_j_hat = synth_out.pooled.to(device=device, dtype=dtype)

        t0 = time.time()
        latents, tracker, step_records = run_adpoe_sampling(
            init_latents=init_latents,
            models=models,
            scheduler=scheduler,
            prompt_a=cell.prompt_a,
            prompt_b=cell.prompt_b,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            inner_steps=inner_steps,
            inner_lr=inner_lr,
            overlap_loss=overlap_loss,
            coverage_weight=coverage_weight,
            anchor_weight=anchor_weight,
            skip_threshold=skip_threshold,
            active_t_lo_frac=active_t_lo_frac,
            active_t_hi_frac=active_t_hi_frac,
            attn_resolution=attn_resolution,
            layers=tuple(layers),
            height=cell.height,
            width=cell.width,
            euler_init_noise_sigma=euler_sigma,
            device=device,
            dtype=dtype,
            m2_seed=(seq_j_hat, pool_j_hat),
        )
        elapsed = time.time() - t0

        image = decode_latents(models, latents).cpu()
        image_path = cell_dir / "m23.png"
        write_decoded_image(image, image_path)
        np.save(cell_dir / "trajectory_flat_m23.npy", tracker.trajectories[:, 0].numpy().astype(np.float32))

        active_records = [r for r in step_records if not (r.skipped and r.inner_iters == 0)]
        if active_records:
            mean_before = float(np.nanmean([r.overlap_before for r in active_records]))
            mean_after = float(np.nanmean([r.overlap_after for r in active_records]))
        else:
            mean_before = float("nan")
            mean_after = float("nan")
        records.append(
            M23RunRecord(
                pair_slug=cell.pair_slug,
                seed=cell.seed,
                taxonomy_group_key=cell.taxonomy_group_key,
                image_path=str(image_path),
                elapsed_s=elapsed,
                mean_overlap_before=mean_before,
                mean_overlap_after=mean_after,
            )
        )
        write_json(
            cell_dir / "summary_m23.json",
            {
                **asdict(records[-1]),
                "step_records": [asdict(s) for s in step_records],
                "synthesizer_path": str(synthesizer_path),
                "config": {
                    "inner_steps": inner_steps,
                    "inner_lr": inner_lr,
                    "overlap_loss": overlap_loss,
                    "active_t_lo_frac": active_t_lo_frac,
                    "active_t_hi_frac": active_t_hi_frac,
                    "attn_resolution": attn_resolution,
                    "layers": layers,
                },
                "pair": [cell.prompt_a, cell.prompt_b],
            },
        )
        print(
            f"[M23] {cell.pair_slug} seed={cell.seed} elapsed={elapsed:.1f}s "
            f"overlap before/after = {mean_before:.4f} / {mean_after:.4f}"
        )

    write_json(output_run_dir / "run_manifest.json", {"records": [r.__dict__ for r in records]})
    return output_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="M2+M3 combined runner")
    parser.add_argument("--output-run-name", default="m23")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--synthesizer-path", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--inner-steps", type=int, default=None)
    parser.add_argument("--inner-lr", type=float, default=None)
    parser.add_argument("--overlap-loss", default=None)
    parser.add_argument("--coverage-weight", type=float, default=None)
    parser.add_argument("--anchor-weight", type=float, default=None)
    parser.add_argument("--skip-threshold", type=float, default=None)
    parser.add_argument("--active-lo", type=float, default=None)
    parser.add_argument("--active-hi", type=float, default=None)
    parser.add_argument("--attn-res", type=int, default=None)
    parser.add_argument("--layers", nargs="*", default=None)
    parser.add_argument("--pair-filter", nargs="*", default=None)
    parser.add_argument("--seed-filter", nargs="*", type=int, default=None)
    parser.add_argument("--group-filter", nargs="*", default=None)
    args = parser.parse_args()

    cfg = RunConfig()
    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype or cfg.dtype, device)
    model_id = args.model_id or cfg.model_id
    pilot_dir = Path(args.pilot_dir or cfg.paths.pilot_dir)
    synthesizer_path = Path(args.synthesizer_path or cfg.paths.synthesizer_checkpoint)
    output_run_dir = cfg.paths.output_root / args.output_run_name

    run_m23(
        output_run_dir=output_run_dir,
        pilot_dir=pilot_dir,
        synthesizer_path=synthesizer_path,
        device=device,
        dtype=dtype,
        model_id=model_id,
        num_inference_steps=args.num_inference_steps or cfg.num_inference_steps,
        guidance_scale=args.guidance or cfg.guidance,
        inner_steps=args.inner_steps if args.inner_steps is not None else cfg.adpoe.inner_steps,
        inner_lr=args.inner_lr if args.inner_lr is not None else cfg.adpoe.inner_lr,
        overlap_loss=args.overlap_loss or cfg.adpoe.overlap_loss,
        coverage_weight=args.coverage_weight if args.coverage_weight is not None else cfg.adpoe.coverage_weight,
        anchor_weight=args.anchor_weight if args.anchor_weight is not None else cfg.adpoe.anchor_weight,
        skip_threshold=args.skip_threshold if args.skip_threshold is not None else cfg.adpoe.skip_threshold,
        active_t_lo_frac=args.active_lo if args.active_lo is not None else cfg.adpoe.active_t_lo_frac,
        active_t_hi_frac=args.active_hi if args.active_hi is not None else cfg.adpoe.active_t_hi_frac,
        attn_resolution=args.attn_res or cfg.adpoe.attn_resolution,
        layers=list(args.layers) if args.layers else list(cfg.adpoe.layers),
        pair_filter=args.pair_filter,
        seed_filter=args.seed_filter,
        group_filter=args.group_filter,
    )
    print(f"M23 — wrote {output_run_dir}")


if __name__ == "__main__":
    main()
