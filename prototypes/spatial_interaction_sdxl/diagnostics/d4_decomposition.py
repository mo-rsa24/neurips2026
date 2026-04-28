"""D4 — Operational decomposition of g_{12,t} into M2 + spatial + residual.

Tests **H0**: a non-trivial fraction of g_{12,t}(x_t) on G4/G6 lies in
the spatial-allocation subspace, and the orthogonal complement is the
principled M1+residual that no marginal-only method can fix.

For each pair-seed, at the chosen timestep snapshots, compute:

- ``g_total = eps_J - eps_PoE`` (the oracle interaction direction).
- ``g_M2 = eps_synth - eps_PoE`` (M2-explainable component).
- ``alpha_M2 = (cos(g_M2, g_total))^2`` — fraction of variance along M2.
- ``alpha_spatial = (cos(grad L_att, g_residual))^2`` where
  ``g_residual = g_total - g_M2`` and ``grad L_att`` is the autograd gradient
  of the branch-wise attention overlap loss with respect to x_t.
- ``alpha_orthogonal = 1 - alpha_M2 - alpha_spatial`` (clamped to [0,1]).

This produces F4 (stacked-bar decomposition by group) and the alpha values
needed for the Phase-3.5 decision gate.

Outputs:
- ``metrics/d4_split.json`` — per pair-seed-step decomposition.
- ``metrics/d4_split_summary.json`` — group-wise mean alpha_M2,
  alpha_spatial, alpha_orthogonal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.attention.gradient_attention import (
    GradientAttentionContext,
)
from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    AttentionOverlapLoss,
    aggregate_branch_attention,
    select_subject_token_groups,
)
from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    cosine,
    ensure_dir,
    group_short_label,
    load_trajectory_snapshots,
    projection_fraction,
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
class DecompositionRecord:
    pair_slug: str
    pair: tuple[str, str]
    taxonomy_group_key: str
    seed: int
    step_index: int
    timestep: int
    norm_g_total: float
    norm_g_m2: float
    norm_g_residual: float
    alpha_m2: float
    alpha_spatial: float
    alpha_orthogonal: float
    cos_g_m2_g_total: float


def _add_time_ids(*, height, width, batch_size, device, dtype):
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def _eps_at(*, unet, latents, timestep, seq_emb, pool_emb, height, width, scheduler):
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    latent_input = scheduler.scale_model_input(latents, timestep_tensor)
    time_ids = _add_time_ids(height=height, width=width, batch_size=latents.shape[0], device=latents.device, dtype=latents.dtype)
    cond = {"text_embeds": pool_emb, "time_ids": time_ids}
    return unet(latent_input, timestep_tensor, encoder_hidden_states=seq_emb, added_cond_kwargs=cond, timestep_cond=None).sample


def _grad_overlap_direction(
    *,
    unet,
    scheduler,
    latents: torch.Tensor,
    timestep: int,
    seq_a: torch.Tensor,
    pool_a: torch.Tensor,
    seq_b: torch.Tensor,
    pool_b: torch.Tensor,
    groups_a: list[int],
    groups_b: list[int],
    height: int,
    width: int,
    overlap_kind: str = "iou_soft",
    res: int = 16,
) -> torch.Tensor:
    """Return ∇_{x_t} L_overlap(x_t) as a tensor matching ``latents``."""
    latents = latents.detach().clone().requires_grad_(True)
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    time_ids = _add_time_ids(height=height, width=width, batch_size=1, device=latents.device, dtype=latents.dtype)
    loss_fn = AttentionOverlapLoss(overlap=overlap_kind, coverage_weight=0.0, anchor_weight=0.0)

    with GradientAttentionContext(unet, layers=("down", "mid", "up")) as ctx:
        latent_input_a = scheduler.scale_model_input(latents, timestep_tensor)
        unet(
            latent_input_a,
            timestep_tensor,
            encoder_hidden_states=seq_a,
            added_cond_kwargs={"text_embeds": pool_a, "time_ids": time_ids},
            timestep_cond=None,
        ).sample
        store_a = ctx.collect_attention()
        ctx.clear_step_store()
        latent_input_b = scheduler.scale_model_input(latents, timestep_tensor)
        unet(
            latent_input_b,
            timestep_tensor,
            encoder_hidden_states=seq_b,
            added_cond_kwargs={"text_embeds": pool_b, "time_ids": time_ids},
            timestep_cond=None,
        ).sample
        store_b = ctx.collect_attention()

    map_a = aggregate_branch_attention(store_a, token_groups=groups_a, res=res)
    map_b = aggregate_branch_attention(store_b, token_groups=groups_b, res=res)
    loss = loss_fn(map_a, map_b)
    grad = torch.autograd.grad(loss, latents, retain_graph=False, create_graph=False)[0]
    return grad.detach()


def run_d4(
    *,
    output_run_dir: Path,
    pilot_dir: Path,
    synthesizer_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
    num_inference_steps: int,
    n_snapshots: int,
    guidance_scale: float,
    joint_template: str,
    overlap_kind: str,
    attn_res: int,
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
    tokenizer = models["tokenizer"]

    synth = load_synthesizer(synthesizer_path, device=device, dtype=torch.float32)

    grid = step_grid_for_pilot(num_inference_steps, n_snapshots)
    records: list[DecompositionRecord] = []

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
            eps_a_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_a, pool_emb=pool_a, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_b_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_b, pool_emb=pool_b, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_uncond = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_e, pool_emb=pool_e, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_j_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_j, pool_emb=pool_j, height=cell.height, width=cell.width, scheduler=scheduler)
            eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
            eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
            eps_j = guided_eps(eps_j_raw, eps_uncond, guidance_scale)
            eps_p = poe_eps(eps_a, eps_b, eps_uncond)

            synth_out = synthesize_joint(synth, prompt_a=cell.prompt_a, prompt_b=cell.prompt_b, models=models, device=device, dtype=dtype)
            eps_synth_raw = _eps_at(unet=unet, latents=snap.latent, timestep=snap.timestep_int, seq_emb=synth_out.seq.to(device=device, dtype=dtype), pool_emb=synth_out.pooled.to(device=device, dtype=dtype), height=cell.height, width=cell.width, scheduler=scheduler)
            eps_synth = guided_eps(eps_synth_raw, eps_uncond, guidance_scale)

            g_total = (eps_j - eps_p).detach()
            g_m2 = (eps_synth - eps_p).detach()
            g_residual = g_total - g_m2

            grad_overlap = _grad_overlap_direction(
                unet=unet,
                scheduler=scheduler,
                latents=snap.latent,
                timestep=snap.timestep_int,
                seq_a=seq_a,
                pool_a=pool_a,
                seq_b=seq_b,
                pool_b=pool_b,
                groups_a=groups_a,
                groups_b=groups_b,
                height=cell.height,
                width=cell.width,
                overlap_kind=overlap_kind,
                res=attn_res,
            )

            alpha_m2 = projection_fraction(g_m2, g_total)
            alpha_spatial = projection_fraction(grad_overlap, g_residual) * (
                float(g_residual.float().norm().pow(2).item())
                / max(float(g_total.float().norm().pow(2).item()), 1e-12)
            )
            alpha_spatial = float(min(max(alpha_spatial, 0.0), 1.0 - alpha_m2))
            alpha_orth = float(max(0.0, 1.0 - alpha_m2 - alpha_spatial))

            records.append(
                DecompositionRecord(
                    pair_slug=cell.pair_slug,
                    pair=(cell.prompt_a, cell.prompt_b),
                    taxonomy_group_key=cell.taxonomy_group_key,
                    seed=cell.seed,
                    step_index=snap.step_index,
                    timestep=snap.timestep_int,
                    norm_g_total=float(g_total.float().norm().item()),
                    norm_g_m2=float(g_m2.float().norm().item()),
                    norm_g_residual=float(g_residual.float().norm().item()),
                    alpha_m2=alpha_m2,
                    alpha_spatial=alpha_spatial,
                    alpha_orthogonal=alpha_orth,
                    cos_g_m2_g_total=cosine(g_m2, g_total),
                )
            )

    metrics_dir = ensure_dir(output_run_dir / "metrics")
    per_step_path = metrics_dir / "d4_split.json"
    summary_path = metrics_dir / "d4_split_summary.json"
    write_json(per_step_path, {"records": [r.__dict__ for r in records]})

    summary: dict[str, dict[str, float]] = {}
    for group_key in sorted({r.taxonomy_group_key for r in records}):
        rows = [r for r in records if r.taxonomy_group_key == group_key]
        if not rows:
            continue
        summary[group_key] = {
            "n": float(len(rows)),
            "alpha_m2_mean": float(np.mean([r.alpha_m2 for r in rows])),
            "alpha_spatial_mean": float(np.mean([r.alpha_spatial for r in rows])),
            "alpha_orthogonal_mean": float(np.mean([r.alpha_orthogonal for r in rows])),
            "alpha_m2_median": float(np.median([r.alpha_m2 for r in rows])),
            "alpha_spatial_median": float(np.median([r.alpha_spatial for r in rows])),
            "short_label": group_short_label(group_key),
        }
    write_json(summary_path, summary)
    return per_step_path


def main() -> None:
    parser = argparse.ArgumentParser(description="D4 — Operational g_{12,t} decomposition")
    parser.add_argument("--output-run-name", default="d4")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--synthesizer-path", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--n-snapshots", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--joint-template", default=None)
    parser.add_argument("--overlap", default="iou_soft")
    parser.add_argument("--attn-res", type=int, default=16)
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

    out = run_d4(
        output_run_dir=output_run_dir,
        pilot_dir=pilot_dir,
        synthesizer_path=synthesizer_path,
        device=device,
        dtype=dtype,
        model_id=model_id,
        num_inference_steps=args.num_inference_steps or cfg.num_inference_steps,
        n_snapshots=args.n_snapshots or cfg.diag.n_t_snapshots,
        guidance_scale=args.guidance or cfg.guidance,
        joint_template=args.joint_template or cfg.synth.joint_template,
        overlap_kind=args.overlap,
        attn_res=args.attn_res,
        pair_filter=args.pair_filter,
        seed_filter=args.seed_filter,
        group_filter=args.group_filter,
    )
    print(f"D4 — wrote {out}")


if __name__ == "__main__":
    main()
