"""AD-PoE sampler.

Mirrors :mod:`prototypes.tweedie_disagreement_sdxl.sampler` but replaces
the disagreement-energy gradient with a branch-wise cross-attention
overlap-loss gradient. Each *active* timestep performs a small inner loop
of x_t updates against the overlap loss, then takes a normal PoE
denoising step from the updated x_t.

A second-mode (``m2_seed``) injects a synthesized joint embedding ê_J at
the active steps to support M2+M3 combined runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import torch

from attention_utils import aggregate_cross_attn

from prototypes.spatial_interaction_sdxl.attention.gradient_attention import (
    GradientAttentionContext,
)
from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    AttentionOverlapLoss,
    aggregate_branch_attention,
    overlap_scalar,
    select_subject_token_groups,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    LatentTrajectoryCollector,
    ddim_prev_from_x0_eps,
    encode_prompt_sdxl,
    guided_eps,
    poe_eps,
    tweedie_mean,
)


def _add_time_ids(*, height, width, batch_size, device, dtype):
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@dataclass
class ADPoEStepRecord:
    step_index: int
    timestep: int
    overlap_before: float
    overlap_after: float
    inner_iters: int
    skipped: bool


def _branch_attention_grad_step(
    *,
    unet,
    scheduler,
    timestep: int,
    latents: torch.Tensor,
    latents_orig: torch.Tensor,
    seq_a: torch.Tensor,
    pool_a: torch.Tensor,
    seq_b: torch.Tensor,
    pool_b: torch.Tensor,
    groups_a: list[int],
    groups_b: list[int],
    height: int,
    width: int,
    loss_fn: AttentionOverlapLoss,
    sigma_t: float,
    res: int,
    layers: Iterable[str],
    inner_lr: float,
) -> tuple[torch.Tensor, float]:
    """Run ONE inner-loop update on x_t. Returns (new_latents, post_loss)."""
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    time_ids = _add_time_ids(height=height, width=width, batch_size=1, device=latents.device, dtype=latents.dtype)
    latents = latents.clone().requires_grad_(True)
    with GradientAttentionContext(unet, layers=layers) as ctx:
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
    loss = loss_fn(map_a, map_b, latents=latents, latents_orig=latents_orig, sigma_t=sigma_t)
    grad = torch.autograd.grad(loss, latents)[0]
    grad_norm = grad.flatten().norm().clamp_min(1e-8)
    new_latents = (latents - inner_lr * grad / grad_norm).detach()
    # Report the raw overlap as ``post_loss`` so it is comparable to the
    # ``overlap_before`` gate value. The composite (with coverage/anchor) is
    # only used for the gradient direction.
    from prototypes.spatial_interaction_sdxl.attention.overlap_loss import OVERLAP_FNS as _OVERLAP_FNS
    overlap_kind = loss_fn.overlap if hasattr(loss_fn, "overlap") else "iou_soft"
    post_overlap = float(_OVERLAP_FNS[overlap_kind](map_a.detach(), map_b.detach()).item())
    return new_latents, post_overlap


def run_adpoe_sampling(
    *,
    init_latents: torch.Tensor,
    models: dict,
    scheduler,
    prompt_a: str,
    prompt_b: str,
    guidance_scale: float,
    num_inference_steps: int,
    inner_steps: int,
    inner_lr: float,
    overlap_loss: str,
    coverage_weight: float,
    anchor_weight: float,
    skip_threshold: float,
    active_t_lo_frac: float,
    active_t_hi_frac: float,
    attn_resolution: int,
    layers: Iterable[str],
    height: int,
    width: int,
    euler_init_noise_sigma: float,
    device: torch.device,
    dtype: torch.dtype,
    m2_seed: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, LatentTrajectoryCollector, list[ADPoEStepRecord]]:
    """AD-PoE sampler.

    ``m2_seed`` is an optional ``(seq, pool)`` pair to inject as the
    *condition* at active steps in place of branch-A and branch-B singletons.
    Used by M2+M3 combined.
    """
    seq_a, pool_a = encode_prompt_sdxl(prompt_a, models=models, device=device, dtype=dtype)
    seq_b, pool_b = encode_prompt_sdxl(prompt_b, models=models, device=device, dtype=dtype)
    seq_e, pool_e = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)

    tokenizer = models["tokenizer"]
    groups_a = select_subject_token_groups(tokenizer, prompt_a)
    groups_b = select_subject_token_groups(tokenizer, prompt_b)

    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    tracker = LatentTrajectoryCollector(num_inference_steps, 1, latents.shape[1], latents.shape[2], latents.shape[3])

    pe_in = torch.cat([seq_a, seq_b, seq_e], dim=0)
    pool_in = torch.cat([pool_a, pool_b, pool_e], dim=0)
    time_ids = _add_time_ids(height=height, width=width, batch_size=3, device=device, dtype=dtype)
    cond3 = {"text_embeds": pool_in, "time_ids": time_ids}
    unet = models["unet"]

    loss_fn = AttentionOverlapLoss(
        overlap=overlap_loss,
        coverage_weight=coverage_weight,
        anchor_weight=anchor_weight,
        anchor_schedule="sigma_t",
    )

    step_records: list[ADPoEStepRecord] = []
    lo_step = max(0, int(round(active_t_lo_frac * num_inference_steps)))
    hi_step = min(num_inference_steps, int(round(active_t_hi_frac * num_inference_steps)))

    for step_index, timestep in enumerate(scheduler.timesteps):
        is_active_window = lo_step <= step_index < hi_step
        timestep_int = int(timestep.item())
        sigma_step = float(step_index) / float(num_inference_steps)
        latents_orig = latents.detach().clone()

        # Optional inner-loop attention disjointness optimization.
        post_loss = float("nan")
        skipped = True
        n_inner = 0
        if is_active_window and inner_steps > 0:
            with torch.no_grad():
                # Compute initial overlap to gate
                latent_input_a = scheduler.scale_model_input(latents, timestep)
                from prototypes.spatial_interaction_sdxl.attention.gradient_attention import (
                    GradientAttentionContext as _Ctx,
                )
                with _Ctx(unet, layers=layers) as gauge_ctx:
                    unet(
                        latent_input_a,
                        timestep,
                        encoder_hidden_states=seq_a,
                        added_cond_kwargs={
                            "text_embeds": pool_a,
                            "time_ids": _add_time_ids(height=height, width=width, batch_size=1, device=device, dtype=dtype),
                        },
                        timestep_cond=None,
                    ).sample
                    store_a = gauge_ctx.collect_attention()
                    gauge_ctx.clear_step_store()
                    unet(
                        latent_input_a,
                        timestep,
                        encoder_hidden_states=seq_b,
                        added_cond_kwargs={
                            "text_embeds": pool_b,
                            "time_ids": _add_time_ids(height=height, width=width, batch_size=1, device=device, dtype=dtype),
                        },
                        timestep_cond=None,
                    ).sample
                    store_b = gauge_ctx.collect_attention()
                map_a = aggregate_branch_attention(store_a, token_groups=groups_a, res=attn_resolution)
                map_b = aggregate_branch_attention(store_b, token_groups=groups_b, res=attn_resolution)
                # Gate on RAW overlap (no coverage / anchor terms), so the
                # ``skip_threshold`` is interpretable as "skip when concepts
                # already attend to disjoint regions". The composite loss
                # used for the gradient step still includes coverage / anchor.
                from prototypes.spatial_interaction_sdxl.attention.overlap_loss import OVERLAP_FNS as _OVERLAP_FNS
                pre_overlap_raw = float(_OVERLAP_FNS[overlap_loss](map_a, map_b).item())
                pre_loss = pre_overlap_raw

            if pre_overlap_raw > skip_threshold:
                skipped = False
                cur = latents.detach()
                for _ in range(inner_steps):
                    cur, post_loss = _branch_attention_grad_step(
                        unet=unet,
                        scheduler=scheduler,
                        timestep=timestep_int,
                        latents=cur,
                        latents_orig=latents_orig,
                        seq_a=seq_a,
                        pool_a=pool_a,
                        seq_b=seq_b,
                        pool_b=pool_b,
                        groups_a=groups_a,
                        groups_b=groups_b,
                        height=height,
                        width=width,
                        loss_fn=loss_fn,
                        sigma_t=sigma_step,
                        res=attn_resolution,
                        layers=layers,
                        inner_lr=inner_lr,
                    )
                    n_inner += 1
                latents = cur
            step_records.append(
                ADPoEStepRecord(
                    step_index=int(step_index),
                    timestep=int(timestep_int),
                    overlap_before=pre_loss,
                    overlap_after=post_loss if not math.isnan(post_loss) else pre_loss,
                    inner_iters=n_inner,
                    skipped=skipped,
                )
            )
        else:
            step_records.append(
                ADPoEStepRecord(
                    step_index=int(step_index),
                    timestep=int(timestep_int),
                    overlap_before=float("nan"),
                    overlap_after=float("nan"),
                    inner_iters=0,
                    skipped=True,
                )
            )

        # Standard PoE step from the (possibly optimized) latents.
        with torch.no_grad():
            if m2_seed is not None and is_active_window:
                # M2+M3 mode: replace conditional branches with synthesized joint conditioning.
                seq_j, pool_j = m2_seed
                latent_input = scheduler.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
                cond2 = {
                    "text_embeds": torch.cat([pool_j, pool_e], dim=0),
                    "time_ids": _add_time_ids(height=height, width=width, batch_size=2, device=device, dtype=dtype),
                }
                noise_pred = unet(
                    latent_input,
                    timestep,
                    encoder_hidden_states=torch.cat([seq_j, seq_e], dim=0),
                    added_cond_kwargs=cond2,
                    timestep_cond=None,
                ).sample
                eps_j_raw, eps_uncond = noise_pred.chunk(2)
                eps_j = guided_eps(eps_j_raw, eps_uncond, guidance_scale)
                alpha_bar_t = scheduler.alphas_cumprod[timestep_int].to(device=device, dtype=dtype)
                x0_corr = tweedie_mean(latents, alpha_bar_t, eps_j)
                velocity = eps_j
            else:
                latent_input = scheduler.scale_model_input(latents.repeat(3, 1, 1, 1), timestep)
                noise_pred = unet(
                    latent_input,
                    timestep,
                    encoder_hidden_states=pe_in,
                    added_cond_kwargs=cond3,
                    timestep_cond=None,
                ).sample
                eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
                eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
                eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
                eps_p = poe_eps(eps_a, eps_b, eps_uncond)
                alpha_bar_t = scheduler.alphas_cumprod[timestep_int].to(device=device, dtype=dtype)
                mu_a = tweedie_mean(latents, alpha_bar_t, eps_a)
                mu_b = tweedie_mean(latents, alpha_bar_t, eps_b)
                mu_uncond = tweedie_mean(latents, alpha_bar_t, eps_uncond)
                x0_corr = mu_a + mu_b - mu_uncond
                velocity = eps_p

        tracker.store_step(step_index, latents.detach(), velocity, sigma_step, timestep_int)
        latents = ddim_prev_from_x0_eps(
            scheduler=scheduler,
            timestep=timestep,
            step_index=step_index,
            x0=x0_corr,
            eps=eps_uncond,
        )

    tracker.store_final(latents.detach(), sigma=0.0)
    return latents.detach(), tracker, step_records
