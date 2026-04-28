"""M2 — Embedding-Space Repair (inference runner).

Two deployment modes:

- ``replace`` (default): condition on ê_J in a single guided UNet branch.
  The PoE addition is replaced entirely by the synthesized joint embedding.
- ``correction``: at every step compute the standard ε_PoE and add
  ``(eps_synth - eps_PoE)`` as an additive correction term (with a tunable
  ``--correction-strength`` ∈ [0, 1]).

Outputs follow the per-pair-seed convention:
``$RUN_DIR/pairs/<pair_slug>/seed_<n>/m2_{mode}.png`` plus a per-cell
``summary.json`` and a master ``run_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.diagnostics.shared import ensure_dir, write_json
from prototypes.spatial_interaction_sdxl.embeddings.infer import load_synthesizer, synthesize_joint
from prototypes.spatial_interaction_sdxl.methods._sampling import (
    initial_latents_for_pair,
    run_m2_correction,
    run_m2_replace,
    write_decoded_image,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    discover_pilot_pair_seeds,
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
)


@dataclass
class M2RunRecord:
    pair_slug: str
    seed: int
    taxonomy_group_key: str
    mode: str
    image_path: str
    elapsed_s: float


def run_m2(
    *,
    output_run_dir: Path,
    pilot_dir: Path,
    synthesizer_path: Path,
    mode: str,
    correction_strength: float,
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
    num_inference_steps: int,
    guidance_scale: float,
    pair_filter: list[str] | None,
    seed_filter: list[int] | None,
    group_filter: list[str] | None,
    joint_template: str,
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
    records: list[M2RunRecord] = []

    import time

    for cell in pilot:
        cell_dir = ensure_dir(pairs_root / cell.pair_slug / f"seed_{cell.seed}")
        init_latents, euler_sigma = initial_latents_for_pair(cell=cell, models=models, device=device, dtype=dtype)

        seq_e, pool_e = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)
        seq_a, pool_a = encode_prompt_sdxl(cell.prompt_a, models=models, device=device, dtype=dtype)
        seq_b, pool_b = encode_prompt_sdxl(cell.prompt_b, models=models, device=device, dtype=dtype)

        synth_out = synthesize_joint(
            synth,
            prompt_a=cell.prompt_a,
            prompt_b=cell.prompt_b,
            models=models,
            device=device,
            dtype=dtype,
        )
        seq_j_hat = synth_out.seq.to(device=device, dtype=dtype)
        pool_j_hat = synth_out.pooled.to(device=device, dtype=dtype)

        t0 = time.time()
        if mode == "replace":
            sampler_out = run_m2_replace(
                init_latents=init_latents,
                models=models,
                scheduler=scheduler,
                seq_j=seq_j_hat,
                pool_j=pool_j_hat,
                seq_e=seq_e,
                pool_e=pool_e,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                height=cell.height,
                width=cell.width,
                euler_init_noise_sigma=euler_sigma,
                device=device,
                dtype=dtype,
            )
        elif mode == "correction":
            sampler_out = run_m2_correction(
                init_latents=init_latents,
                models=models,
                scheduler=scheduler,
                seq_a=seq_a,
                pool_a=pool_a,
                seq_b=seq_b,
                pool_b=pool_b,
                seq_e=seq_e,
                pool_e=pool_e,
                seq_j=seq_j_hat,
                pool_j=pool_j_hat,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                height=cell.height,
                width=cell.width,
                euler_init_noise_sigma=euler_sigma,
                device=device,
                dtype=dtype,
                correction_strength=correction_strength,
            )
        else:
            raise ValueError(f"Unknown M2 mode: {mode}")
        elapsed = time.time() - t0

        image_path = cell_dir / f"m2_{mode}.png"
        write_decoded_image(sampler_out.image, image_path)

        np.save(cell_dir / f"trajectory_flat_m2_{mode}.npy", sampler_out.tracker.trajectories[:, 0].numpy().astype(np.float32))

        record = M2RunRecord(
            pair_slug=cell.pair_slug,
            seed=cell.seed,
            taxonomy_group_key=cell.taxonomy_group_key,
            mode=mode,
            image_path=str(image_path),
            elapsed_s=elapsed,
        )
        records.append(record)
        write_json(
            cell_dir / f"summary_m2_{mode}.json",
            {
                **asdict(record),
                "synthesizer_path": str(synthesizer_path),
                "joint_template": joint_template,
                "guidance_scale": guidance_scale,
                "num_inference_steps": num_inference_steps,
                "pair": [cell.prompt_a, cell.prompt_b],
            },
        )
        print(f"[M2/{mode}] {cell.pair_slug} seed={cell.seed} -> {image_path.name} ({elapsed:.1f}s)")

    write_json(output_run_dir / "run_manifest.json", {"mode": mode, "records": [r.__dict__ for r in records]})
    return output_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 — Embedding-space repair inference runner")
    parser.add_argument("--mode", choices=["replace", "correction"], default="replace")
    parser.add_argument("--output-run-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--synthesizer-path", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--correction-strength", type=float, default=1.0)
    parser.add_argument("--joint-template", default=None)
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
    output_run_dir = cfg.paths.output_root / (args.output_run_name or f"m2_{args.mode}")

    run_m2(
        output_run_dir=output_run_dir,
        pilot_dir=pilot_dir,
        synthesizer_path=synthesizer_path,
        mode=args.mode,
        correction_strength=args.correction_strength,
        device=device,
        dtype=dtype,
        model_id=model_id,
        num_inference_steps=args.num_inference_steps or cfg.num_inference_steps,
        guidance_scale=args.guidance or cfg.guidance,
        pair_filter=args.pair_filter,
        seed_filter=args.seed_filter,
        group_filter=args.group_filter,
        joint_template=args.joint_template or cfg.synth.joint_template,
    )
    print(f"M2/{args.mode} — wrote {output_run_dir}")


if __name__ == "__main__":
    main()
