"""D2 — Score recovery from the embedding synthesizer.

Tests **H2**: a learned ``f`` recovers a measurable fraction of
``g_{12,t}(x_t)`` when fed back through the UNet.

For each pair-seed cell in the pilot, at a small set of timesteps drawn from
the saved PoE trajectory:

1. Compute ``eps_A``, ``eps_B``, ``eps_uncond``, and ``eps_J``
   (the canonical oracle quantities) on the same x_t.
2. Compute ``eps_synth = eps_theta(x_t, e_hat_J)`` with the synthesizer
   producing both the sequence and pooled inputs.
3. Define:
   - ``r_oracle = eps_J - eps_PoE``
   - ``r_synth = eps_synth - eps_PoE``
4. Report:
   - ``recovery_t = 1 - ||r_oracle - r_synth||^2 / ||r_oracle||^2``
   - ``cos(r_oracle, r_synth)``
   - ``proj_fraction(r_synth -> r_oracle)``

Capacity sweep: optionally evaluate multiple synthesizer checkpoints
(linear, MLP, transformer) and report a per-group recovery curve.

Outputs:
- ``metrics/d2_recovery_per_step.json``
- ``metrics/d2_recovery_summary.json``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    cosine,
    ensure_dir,
    group_short_label,
    load_trajectory_snapshots,
    projection_fraction,
    variance_explained,
    write_json,
)
from prototypes.spatial_interaction_sdxl.embeddings.infer import (
    load_synthesizer,
    synthesize_joint,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    discover_pilot_pair_seeds,
    encode_prompt_sdxl,
    guided_eps,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
    poe_eps,
    step_grid_for_pilot,
)


@dataclass
class RecoveryRecord:
    pair_slug: str
    pair: tuple[str, str]
    taxonomy_group_key: str
    seed: int
    arch: str
    step_index: int
    timestep: int
    recovery: float
    cos_synth_oracle: float
    proj_fraction: float
    norm_r_oracle: float
    norm_r_synth: float


def _add_time_ids(*, height: int, width: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def _eps_at(
    *,
    unet,
    latents: torch.Tensor,
    timestep: int,
    seq_emb: torch.Tensor,
    pool_emb: torch.Tensor,
    height: int,
    width: int,
    scheduler,
) -> torch.Tensor:
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    latent_input = scheduler.scale_model_input(latents, timestep_tensor)
    time_ids = _add_time_ids(
        height=height, width=width, batch_size=latents.shape[0], device=latents.device, dtype=latents.dtype
    )
    cond = {"text_embeds": pool_emb, "time_ids": time_ids}
    return unet(
        latent_input,
        timestep_tensor,
        encoder_hidden_states=seq_emb,
        added_cond_kwargs=cond,
        timestep_cond=None,
    ).sample


def run_d2(
    *,
    output_run_dir: Path,
    pilot_dir: Path,
    synthesizers: Sequence[tuple[str, Path]],
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
    num_inference_steps: int,
    n_snapshots: int,
    guidance_scale: float,
    joint_template: str,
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
    scheduler.set_timesteps(num_inference_steps)
    unet = models["unet"]

    # Load all synthesizers up-front.
    synth_modules: list[tuple[str, torch.nn.Module]] = []
    for arch_label, ckpt_path in synthesizers:
        if ckpt_path is None or not Path(ckpt_path).exists():
            print(f"[D2] missing checkpoint for arch={arch_label}: {ckpt_path} -- skipping")
            continue
        synth = load_synthesizer(ckpt_path, device=device, dtype=torch.float32)
        synth_modules.append((arch_label, synth))
    if not synth_modules:
        raise RuntimeError("No synthesizer checkpoints could be loaded for D2.")

    grid = step_grid_for_pilot(num_inference_steps, n_snapshots)
    records: list[RecoveryRecord] = []

    for cell in pilot:
        seq_a, pool_a = encode_prompt_sdxl(cell.prompt_a, models=models, device=device, dtype=dtype)
        seq_b, pool_b = encode_prompt_sdxl(cell.prompt_b, models=models, device=device, dtype=dtype)
        seq_e, pool_e = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)
        seq_j, pool_j = encode_prompt_sdxl(
            joint_prompt(cell.prompt_a, cell.prompt_b, joint_template),
            models=models,
            device=device,
            dtype=dtype,
        )

        snapshots = load_trajectory_snapshots(
            cell.trajectory_flat_poe_path,
            step_indices=grid,
            scheduler=scheduler,
            device=device,
            dtype=dtype,
        )

        for snap in snapshots:
            eps_a_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_a, pool_emb=pool_a, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_b_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_b, pool_emb=pool_b, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_uncond = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_e, pool_emb=pool_e, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_j_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_j, pool_emb=pool_j, height=cell.height, width=cell.width, scheduler=scheduler)

            eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
            eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
            eps_j = guided_eps(eps_j_raw, eps_uncond, guidance_scale)
            eps_p = poe_eps(eps_a, eps_b, eps_uncond)
            r_oracle = eps_j - eps_p

            for arch_label, synth in synth_modules:
                synth_out = synthesize_joint(
                    synth,
                    prompt_a=cell.prompt_a,
                    prompt_b=cell.prompt_b,
                    models=models,
                    device=device,
                    dtype=dtype,
                )
                eps_synth_raw = _eps_at(
                    unet=unet,
                    latents=snap.latent,
                    timestep=snap.timestep_int,
                    seq_emb=synth_out.seq.to(device=device, dtype=dtype),
                    pool_emb=synth_out.pooled.to(device=device, dtype=dtype),
                    height=cell.height,
                    width=cell.width,
                    scheduler=scheduler,
                )
                eps_synth = guided_eps(eps_synth_raw, eps_uncond, guidance_scale)
                r_synth = eps_synth - eps_p

                rec = RecoveryRecord(
                    pair_slug=cell.pair_slug,
                    pair=(cell.prompt_a, cell.prompt_b),
                    taxonomy_group_key=cell.taxonomy_group_key,
                    seed=cell.seed,
                    arch=arch_label,
                    step_index=snap.step_index,
                    timestep=snap.timestep_int,
                    recovery=variance_explained(r_oracle, r_synth),
                    cos_synth_oracle=cosine(r_oracle, r_synth),
                    proj_fraction=projection_fraction(r_synth, r_oracle),
                    norm_r_oracle=float(r_oracle.float().norm().item()),
                    norm_r_synth=float(r_synth.float().norm().item()),
                )
                records.append(rec)

    metrics_dir = ensure_dir(output_run_dir / "metrics")
    per_step_path = metrics_dir / "d2_recovery_per_step.json"
    summary_path = metrics_dir / "d2_recovery_summary.json"
    write_json(per_step_path, {"records": [r.__dict__ for r in records]})

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arch_label in {r.arch for r in records}:
        per_group: dict[str, dict[str, float]] = {}
        for group_key in sorted({r.taxonomy_group_key for r in records}):
            rows = [r for r in records if r.arch == arch_label and r.taxonomy_group_key == group_key]
            if not rows:
                continue
            per_group[group_key] = {
                "n": float(len(rows)),
                "recovery_median": float(np.median([r.recovery for r in rows])),
                "recovery_mean": float(np.mean([r.recovery for r in rows])),
                "cos_median": float(np.median([r.cos_synth_oracle for r in rows])),
                "proj_median": float(np.median([r.proj_fraction for r in rows])),
                "short_label": group_short_label(group_key),
            }
        summary[arch_label] = per_group
    write_json(summary_path, summary)
    return per_step_path


def main() -> None:
    parser = argparse.ArgumentParser(description="D2 — Score recovery via embedding synthesizer")
    parser.add_argument("--output-run-name", default="d2")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--n-snapshots", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--joint-template", default=None)
    parser.add_argument(
        "--synthesizer",
        nargs="+",
        default=None,
        help="Pairs of arch:checkpoint, e.g. residual_mlp:/path/to/best.pt linear:/path/to/lin.pt",
    )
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

    if args.synthesizer:
        synthesizers = []
        for spec in args.synthesizer:
            label, _, path = spec.partition(":")
            synthesizers.append((label or "residual_mlp", Path(path)))
    else:
        synthesizers = [("residual_mlp", cfg.paths.synthesizer_checkpoint)]

    out = run_d2(
        output_run_dir=output_run_dir,
        pilot_dir=pilot_dir,
        synthesizers=synthesizers,
        device=device,
        dtype=dtype,
        model_id=model_id,
        num_inference_steps=args.num_inference_steps or cfg.num_inference_steps,
        n_snapshots=args.n_snapshots or cfg.diag.n_t_snapshots,
        guidance_scale=args.guidance or cfg.guidance,
        joint_template=args.joint_template or cfg.synth.joint_template,
        pair_filter=args.pair_filter,
        seed_filter=args.seed_filter,
        group_filter=args.group_filter,
    )
    print(f"D2 — wrote {out}")


if __name__ == "__main__":
    main()
