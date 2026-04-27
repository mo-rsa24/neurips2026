from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .runtime import LatentTrajectoryCollector, PairContext, decode_latents, encode_prompt_sdxl


@dataclass
class PairDiagnostics:
    timeseries: list[dict[str, Any]]
    seed_summary: dict[str, Any]
    pair_artifacts: dict[str, Any]


def _add_time_ids(*, height: int, width: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


def guided_eps(eps_cond: torch.Tensor, eps_uncond: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


def poe_eps(eps_a: torch.Tensor, eps_b: torch.Tensor, eps_uncond: torch.Tensor) -> torch.Tensor:
    return eps_a + eps_b - eps_uncond


def tweedie_mean(latents: torch.Tensor, alpha_bar_t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    sqrt_alpha = torch.sqrt(alpha_bar_t)
    sqrt_one_minus = torch.sqrt(1.0 - alpha_bar_t)
    while sqrt_alpha.ndim < latents.ndim:
        sqrt_alpha = sqrt_alpha.unsqueeze(-1)
        sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
    return (latents - sqrt_one_minus * eps) / sqrt_alpha


def disagreement_proxy(mu_a: torch.Tensor, mu_b: torch.Tensor, mu_uncond: torch.Tensor) -> torch.Tensor:
    act_a = torch.linalg.vector_norm(mu_a - mu_uncond, dim=1)
    act_b = torch.linalg.vector_norm(mu_b - mu_uncond, dim=1)
    act_a_norm = act_a / (torch.amax(act_a, dim=(1, 2), keepdim=True) + 1e-8)
    act_b_norm = act_b / (torch.amax(act_b, dim=(1, 2), keepdim=True) + 1e-8)
    weight = torch.relu(act_a_norm - 0.5) * torch.relu(act_b_norm - 0.5)
    diff_sq = (mu_a - mu_b).pow(2).sum(dim=1)
    return (weight * diff_sq).mean(dim=(1, 2))


def ddim_prev_from_x0_eps(*, scheduler, timestep, step_index: int, x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    timestep_int = int(timestep.item()) if hasattr(timestep, "item") else int(timestep)
    if step_index + 1 < len(scheduler.timesteps):
        prev_timestep = int(scheduler.timesteps[step_index + 1].item())
        alpha_prod_prev = scheduler.alphas_cumprod[prev_timestep].to(device=x0.device, dtype=x0.dtype)
    else:
        alpha_prod_prev = torch.as_tensor(scheduler.final_alpha_cumprod, device=x0.device, dtype=x0.dtype)
    beta_prod_prev = 1.0 - alpha_prod_prev
    while alpha_prod_prev.ndim < x0.ndim:
        alpha_prod_prev = alpha_prod_prev.unsqueeze(-1)
        beta_prod_prev = beta_prod_prev.unsqueeze(-1)
    return torch.sqrt(alpha_prod_prev) * x0 + torch.sqrt(beta_prod_prev) * eps


def run_oracle_gap_pair(
    *,
    pair_ctx: PairContext,
    models: dict[str, Any],
    scheduler,
    init_latents: torch.Tensor,
    euler_init_noise_sigma: float,
    guidance_scale: float,
    num_inference_steps: int,
    oracle_threshold: float,
    device: torch.device,
    dtype: torch.dtype,
) -> PairDiagnostics:
    emb_a, pooled_a = encode_prompt_sdxl(pair_ctx.prompt_a, models=models, device=device, dtype=dtype)
    emb_b, pooled_b = encode_prompt_sdxl(pair_ctx.prompt_b, models=models, device=device, dtype=dtype)
    emb_joint, pooled_joint = encode_prompt_sdxl(pair_ctx.prompt_joint, models=models, device=device, dtype=dtype)
    emb_uncond, pooled_uncond = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)

    scheduler.set_timesteps(num_inference_steps)
    latents_poe = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    latents_joint = latents_poe.clone()

    tracker_poe = LatentTrajectoryCollector(num_inference_steps, 1, latents_poe.shape[1], latents_poe.shape[2], latents_poe.shape[3])
    tracker_joint = LatentTrajectoryCollector(num_inference_steps, 1, latents_joint.shape[1], latents_joint.shape[2], latents_joint.shape[3])

    time_ids_4 = _add_time_ids(height=pair_ctx.height, width=pair_ctx.width, batch_size=4, device=device, dtype=dtype)
    cond_4 = {"text_embeds": torch.cat([pooled_a, pooled_b, pooled_joint, pooled_uncond], dim=0), "time_ids": time_ids_4}
    emb_4 = torch.cat([emb_a, emb_b, emb_joint, emb_uncond], dim=0)

    time_ids_2 = _add_time_ids(height=pair_ctx.height, width=pair_ctx.width, batch_size=2, device=device, dtype=dtype)
    cond_2 = {"text_embeds": torch.cat([pooled_joint, pooled_uncond], dim=0), "time_ids": time_ids_2}
    emb_2 = torch.cat([emb_joint, emb_uncond], dim=0)

    timeseries: list[dict[str, Any]] = []
    peak_value = -1.0
    peak_step = 0
    peak_spatial: np.ndarray | None = None
    onset_step: int | None = None

    unet = models["unet"]
    for step_index, timestep in enumerate(scheduler.timesteps):
        sigma = float(step_index) / float(num_inference_steps)

        with torch.no_grad():
            latent_input_4 = scheduler.scale_model_input(latents_poe.repeat(4, 1, 1, 1), timestep)
            noise_pred_4 = unet(
                latent_input_4,
                timestep,
                encoder_hidden_states=emb_4,
                added_cond_kwargs=cond_4,
                timestep_cond=None,
            ).sample
            eps_a_raw, eps_b_raw, eps_joint_on_poe_raw, eps_uncond = noise_pred_4.chunk(4)
            eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
            eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
            eps_joint_on_poe = guided_eps(eps_joint_on_poe_raw, eps_uncond, guidance_scale)
            eps_poe = poe_eps(eps_a, eps_b, eps_uncond)
            alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
            mu_a = tweedie_mean(latents_poe, alpha_bar_t, eps_a)
            mu_b = tweedie_mean(latents_poe, alpha_bar_t, eps_b)
            mu_uncond = tweedie_mean(latents_poe, alpha_bar_t, eps_uncond)
            x0_poe = mu_a + mu_b - mu_uncond

            oracle_residual = eps_joint_on_poe - eps_poe
            oracle_residual_l2 = float(torch.linalg.vector_norm(oracle_residual, dim=(1, 2, 3)).mean().item())
            oracle_residual_mean_abs = float(oracle_residual.abs().mean().item())
            oracle_spatial = oracle_residual.abs().mean(dim=1)[0].detach().cpu().numpy()
            proxy_value = float(disagreement_proxy(mu_a, mu_b, mu_uncond)[0].item())

            if oracle_residual_l2 > peak_value:
                peak_value = oracle_residual_l2
                peak_step = step_index
                peak_spatial = oracle_spatial
            if onset_step is None and oracle_residual_l2 >= oracle_threshold:
                onset_step = step_index

            tracker_poe.store_step(step_index, latents_poe, eps_poe, sigma, int(timestep.item()))

            latent_input_2 = scheduler.scale_model_input(latents_joint.repeat(2, 1, 1, 1), timestep)
            noise_pred_2 = unet(
                latent_input_2,
                timestep,
                encoder_hidden_states=emb_2,
                added_cond_kwargs=cond_2,
                timestep_cond=None,
            ).sample
            eps_joint_raw, eps_joint_uncond = noise_pred_2.chunk(2)
            eps_joint = guided_eps(eps_joint_raw, eps_joint_uncond, guidance_scale)
            mu_joint_uncond = tweedie_mean(latents_joint, alpha_bar_t, eps_joint_uncond)
            mu_joint_cond = tweedie_mean(latents_joint, alpha_bar_t, eps_joint)
            del mu_joint_uncond  # not used directly but left as a placeholder for symmetry/debugging
            x0_joint = mu_joint_cond
            tracker_joint.store_step(step_index, latents_joint, eps_joint, sigma, int(timestep.item()))

            latents_poe = ddim_prev_from_x0_eps(
                scheduler=scheduler,
                timestep=timestep,
                step_index=step_index,
                x0=x0_poe,
                eps=eps_uncond,
            )
            latents_joint = ddim_prev_from_x0_eps(
                scheduler=scheduler,
                timestep=timestep,
                step_index=step_index,
                x0=x0_joint,
                eps=eps_joint_uncond,
            )

        timeseries.append(
            {
                "pair_slug": pair_ctx.pair_slug,
                "pair": [pair_ctx.prompt_a, pair_ctx.prompt_b],
                "taxonomy_group_key": pair_ctx.taxonomy_group_key,
                "taxonomy_group_label": pair_ctx.taxonomy_group_label,
                "seed": pair_ctx.seed,
                "step": int(step_index),
                "timestep": int(timestep.item()),
                "sigma": sigma,
                "oracle_residual_l2": oracle_residual_l2,
                "oracle_residual_mean_abs": oracle_residual_mean_abs,
                "disagreement_proxy_t": proxy_value,
            }
        )

    tracker_poe.store_final(latents_poe)
    tracker_joint.store_final(latents_joint)
    poe_img = decode_latents(models, latents_poe).cpu()
    joint_img = decode_latents(models, latents_joint).cpu()

    proxy_series = np.array([row["disagreement_proxy_t"] for row in timeseries], dtype=np.float64)
    residual_series = np.array([row["oracle_residual_l2"] for row in timeseries], dtype=np.float64)
    corr = 0.0
    if len(proxy_series) > 1 and float(proxy_series.std()) > 1e-12 and float(residual_series.std()) > 1e-12:
        corr = float(np.corrcoef(proxy_series, residual_series)[0, 1])

    seed_summary = {
        "pair_slug": pair_ctx.pair_slug,
        "pair": [pair_ctx.prompt_a, pair_ctx.prompt_b],
        "taxonomy_group_key": pair_ctx.taxonomy_group_key,
        "taxonomy_group_label": pair_ctx.taxonomy_group_label,
        "seed": pair_ctx.seed,
        "oracle_peak_value": float(peak_value),
        "oracle_peak_step": int(peak_step),
        "oracle_onset_step": int(onset_step if onset_step is not None else num_inference_steps - 1),
        "proxy_peak_value": float(proxy_series.max()) if len(proxy_series) else 0.0,
        "proxy_peak_step": int(proxy_series.argmax()) if len(proxy_series) else 0,
        "corr_proxy_oracle_within_seed": corr,
    }

    pair_artifacts = {
        "poe_image_tensor": poe_img,
        "joint_image_tensor": joint_img,
        "peak_heatmap": peak_spatial if peak_spatial is not None else np.zeros((latents_poe.shape[-2], latents_poe.shape[-1]), dtype=np.float32),
        "peak_step": int(peak_step),
        "oracle_threshold": float(oracle_threshold),
        "poe_trajectory": tracker_poe.trajectories[:, 0].numpy().astype(np.float32),
        "joint_trajectory": tracker_joint.trajectories[:, 0].numpy().astype(np.float32),
    }
    return PairDiagnostics(timeseries=timeseries, seed_summary=seed_summary, pair_artifacts=pair_artifacts)
