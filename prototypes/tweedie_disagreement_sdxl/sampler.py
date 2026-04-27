from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .runtime import LatentTrajectoryCollector


def _add_time_ids(*, height: int, width: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def encode_prompt_sdxl(
    prompt: str,
    *,
    models: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer = models["tokenizer"]
    tokenizer_2 = models["tokenizer_2"]
    text_encoder = models["text_encoder"]
    text_encoder_2 = models["text_encoder_2"]

    text_input = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_input_2 = tokenizer_2(
        [prompt],
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    enc_1 = text_encoder(text_input.input_ids.to(device), output_hidden_states=True)
    enc_2 = text_encoder_2(text_input_2.input_ids.to(device), output_hidden_states=True)
    prompt_embeds = torch.cat([enc_1.hidden_states[-2], enc_2.hidden_states[-2]], dim=-1).to(device=device, dtype=dtype)
    pooled = enc_2[0]
    if pooled.ndim != 2:
        pooled = enc_2.text_embeds
    return prompt_embeds, pooled.to(device=device, dtype=dtype)


def tweedie_mean(latents: torch.Tensor, alpha_bar_t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    sqrt_alpha = torch.sqrt(alpha_bar_t)
    sqrt_one_minus = torch.sqrt(1.0 - alpha_bar_t)
    while sqrt_alpha.ndim < latents.ndim:
        sqrt_alpha = sqrt_alpha.unsqueeze(-1)
        sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
    return (latents - sqrt_one_minus * eps) / sqrt_alpha


def guided_eps(eps_cond: torch.Tensor, eps_uncond: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


def poe_eps(eps_a: torch.Tensor, eps_b: torch.Tensor, eps_uncond: torch.Tensor) -> torch.Tensor:
    return eps_a + eps_b - eps_uncond


def disagreement_energy(mu_a: torch.Tensor, mu_b: torch.Tensor, mu_uncond: torch.Tensor, gamma: float) -> torch.Tensor:
    act_a = torch.linalg.vector_norm(mu_a - mu_uncond, dim=1)
    act_b = torch.linalg.vector_norm(mu_b - mu_uncond, dim=1)
    
    # Normalize spatially to [0, 1] to find the true "subject" peaks for this specific timestep
    act_a_norm = act_a / (torch.amax(act_a, dim=(1, 2), keepdim=True) + 1e-8)
    act_b_norm = act_b / (torch.amax(act_b, dim=(1, 2), keepdim=True) + 1e-8)
    
    # Hard threshold gate: Only penalize if BOTH concepts are in their top 50% of activation in the same spatial location
    weight = torch.relu(act_a_norm - 0.5) * torch.relu(act_b_norm - 0.5)
    
    diff_sq = (mu_a - mu_b).pow(2)
    return (weight.unsqueeze(1) * diff_sq).sum(dim=(1, 2, 3)).mean()


def build_two_region_masks(
    *,
    like: torch.Tensor,
    axis: str,
    softness: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, h, w = like.shape
    softness = max(float(softness), 1e-3)

    if axis == "y":
        coords = torch.linspace(-1.0, 1.0, steps=h, device=like.device, dtype=like.dtype).view(1, 1, h, 1)
    else:
        coords = torch.linspace(-1.0, 1.0, steps=w, device=like.device, dtype=like.dtype).view(1, 1, 1, w)

    mask_a = torch.sigmoid(-coords / softness)
    mask_b = 1.0 - mask_a
    return mask_a, mask_b


def build_proto_masks(
    *,
    mu_a: torch.Tensor,
    mu_b: torch.Tensor,
    mu_uncond: torch.Tensor,
    ema_a: torch.Tensor | None,
    ema_b: torch.Tensor | None,
    ema_decay: float,
    blur_kernel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sal_a = torch.linalg.vector_norm(mu_a - mu_uncond, dim=1, keepdim=True)
    sal_b = torch.linalg.vector_norm(mu_b - mu_uncond, dim=1, keepdim=True)

    sal_a = sal_a / (torch.amax(sal_a, dim=(2, 3), keepdim=True) + 1e-8)
    sal_b = sal_b / (torch.amax(sal_b, dim=(2, 3), keepdim=True) + 1e-8)

    raw_a = sal_a * (1.0 - sal_b)
    raw_b = sal_b * (1.0 - sal_a)

    if blur_kernel > 1:
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        pad = blur_kernel // 2
        raw_a = F.avg_pool2d(raw_a, kernel_size=blur_kernel, stride=1, padding=pad)
        raw_b = F.avg_pool2d(raw_b, kernel_size=blur_kernel, stride=1, padding=pad)

    if ema_a is None:
        ema_a = raw_a
        ema_b = raw_b
    else:
        ema_a = ema_decay * ema_a + (1.0 - ema_decay) * raw_a
        ema_b = ema_decay * ema_b + (1.0 - ema_decay) * raw_b

    mask_a = ema_a.clamp_min(0.0)
    mask_b = ema_b.clamp_min(0.0)
    bg = (1.0 - mask_a - mask_b).clamp_min(0.0)
    denom = mask_a + mask_b + bg + 1e-8
    mask_a = mask_a / denom
    mask_b = mask_b / denom
    return mask_a, mask_b


def ddim_prev_from_x0_eps(
    *,
    scheduler,
    timestep,
    step_index: int,
    x0: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    timestep_int = int(timestep.item()) if hasattr(timestep, "item") else int(timestep)
    alpha_prod_t = scheduler.alphas_cumprod[timestep_int].to(device=x0.device, dtype=x0.dtype)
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


def run_tweedie_disagreement_sampling(
    *,
    init_latents: torch.Tensor,
    models: dict[str, Any],
    scheduler,
    prompt_a: str,
    prompt_b: str,
    guidance_scale: float,
    num_inference_steps: int,
    td_lambda: float,
    td_gamma: float,
    td_active_frac: float,
    method: str,
    co3_beta: float,
    co3_anchor_weight: float,
    co3_mix: float,
    two_region_axis: str,
    two_region_softness: float,
    two_region_mix: float,
    proto_mask_ema: float,
    proto_mask_blur: int,
    proto_mask_mix: float,
    proto_mask_refine_mix: float,
    device: torch.device,
    dtype: torch.dtype,
    euler_init_noise_sigma: float,
    height: int,
    width: int,
) -> tuple[torch.Tensor, LatentTrajectoryCollector]:
    prompt_a_embeds, prompt_a_pooled = encode_prompt_sdxl(prompt_a, models=models, device=device, dtype=dtype)
    prompt_b_embeds, prompt_b_pooled = encode_prompt_sdxl(prompt_b, models=models, device=device, dtype=dtype)
    uncond_embeds, uncond_pooled = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)

    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    tracker = LatentTrajectoryCollector(num_inference_steps, 1, latents.shape[1], latents.shape[2], latents.shape[3])
    active_steps = max(0, min(num_inference_steps, math.ceil(num_inference_steps * td_active_frac)))

    pe_in = torch.cat([prompt_a_embeds, prompt_b_embeds, uncond_embeds], dim=0)
    pool_in = torch.cat([prompt_a_pooled, prompt_b_pooled, uncond_pooled], dim=0)
    time_ids = _add_time_ids(height=height, width=width, batch_size=3, device=device, dtype=dtype)
    added_cond_kwargs = {"text_embeds": pool_in, "time_ids": time_ids}
    unet = models["unet"]
    proto_mask_a: torch.Tensor | None = None
    proto_mask_b: torch.Tensor | None = None

    for step_index, timestep in enumerate(scheduler.timesteps):
        latents_step = latents.detach()
        sigma = float(step_index) / float(num_inference_steps)
        is_active = td_lambda > 0.0 and step_index < active_steps

        if is_active and method == "co3_balance":
            with torch.no_grad():
                latent_model_input = scheduler.scale_model_input(latents_step.repeat(3, 1, 1, 1), timestep)
                noise_pred = unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=pe_in,
                    added_cond_kwargs=added_cond_kwargs,
                    timestep_cond=None,
                ).sample
                eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
                eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
                eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
                alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
                mu_a = tweedie_mean(latents_step, alpha_bar_t, eps_a)
                mu_b = tweedie_mean(latents_step, alpha_bar_t, eps_b)
                mu_uncond = tweedie_mean(latents_step, alpha_bar_t, eps_uncond)
                mu_poe = mu_a + mu_b - mu_uncond
                eps_joint = poe_eps(eps_a, eps_b, eps_uncond)

                d_a = torch.linalg.vector_norm(eps_joint - eps_a, dim=(1, 2, 3))
                d_b = torch.linalg.vector_norm(eps_joint - eps_b, dim=(1, 2, 3))
                a_a = torch.exp(-co3_beta * d_a)
                a_b = torch.exp(-co3_beta * d_b)
                sum_a = a_a + a_b + 1e-8
                w_a = -(a_a / sum_a).view(-1, 1, 1, 1)
                w_b = -(a_b / sum_a).view(-1, 1, 1, 1)
                x0_balance = co3_anchor_weight * mu_poe + w_a * mu_a + w_b * mu_b
                imbalance = (torch.abs(d_a - d_b) / (d_a + d_b + 1e-8)).view(-1, 1, 1, 1)
                mix = torch.clamp(co3_mix * imbalance, 0.0, 1.0)
                x0_corr = (1.0 - mix) * mu_poe + mix * x0_balance
                velocity = eps_joint
        elif is_active and method == "two_region_split":
            with torch.no_grad():
                latent_model_input = scheduler.scale_model_input(latents_step.repeat(3, 1, 1, 1), timestep)
                noise_pred = unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=pe_in,
                    added_cond_kwargs=added_cond_kwargs,
                    timestep_cond=None,
                ).sample
                eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
                eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
                eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
                alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
                mu_a = tweedie_mean(latents_step, alpha_bar_t, eps_a)
                mu_b = tweedie_mean(latents_step, alpha_bar_t, eps_b)
                mu_uncond = tweedie_mean(latents_step, alpha_bar_t, eps_uncond)
                mu_poe = mu_a + mu_b - mu_uncond
                mask_a, mask_b = build_two_region_masks(
                    like=mu_a,
                    axis=two_region_axis,
                    softness=two_region_softness,
                )
                x0_layout = mask_a * mu_a + mask_b * mu_b
                x0_corr = (1.0 - two_region_mix) * mu_poe + two_region_mix * x0_layout
                velocity = poe_eps(eps_a, eps_b, eps_uncond)
        elif is_active and method == "proto_mask_layout":
            with torch.no_grad():
                latent_model_input = scheduler.scale_model_input(latents_step.repeat(3, 1, 1, 1), timestep)
                noise_pred = unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=pe_in,
                    added_cond_kwargs=added_cond_kwargs,
                    timestep_cond=None,
                ).sample
                eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
                eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
                eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
                alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
                mu_a = tweedie_mean(latents_step, alpha_bar_t, eps_a)
                mu_b = tweedie_mean(latents_step, alpha_bar_t, eps_b)
                mu_uncond = tweedie_mean(latents_step, alpha_bar_t, eps_uncond)
                mu_poe = mu_a + mu_b - mu_uncond
                proto_mask_a, proto_mask_b = build_proto_masks(
                    mu_a=mu_a,
                    mu_b=mu_b,
                    mu_uncond=mu_uncond,
                    ema_a=proto_mask_a,
                    ema_b=proto_mask_b,
                    ema_decay=proto_mask_ema,
                    blur_kernel=proto_mask_blur,
                )
                proto_bg = (1.0 - proto_mask_a - proto_mask_b).clamp_min(0.0)
                proto_denom = proto_mask_a + proto_mask_b + proto_bg + 1e-8
                proto_bg = proto_bg / proto_denom
                x0_layout = proto_mask_a * mu_a + proto_mask_b * mu_b + proto_bg * mu_uncond
                x0_corr = (1.0 - proto_mask_mix) * mu_poe + proto_mask_mix * x0_layout
                velocity = poe_eps(eps_a, eps_b, eps_uncond)
        elif is_active:
            latents_step = latents_step.clone().requires_grad_(True)
            latent_model_input = scheduler.scale_model_input(latents_step.repeat(3, 1, 1, 1), timestep)
            noise_pred = unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=pe_in,
                added_cond_kwargs=added_cond_kwargs,
                timestep_cond=None,
            ).sample
            eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
            eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
            eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
            alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
            mu_a = tweedie_mean(latents_step, alpha_bar_t, eps_a)
            mu_b = tweedie_mean(latents_step, alpha_bar_t, eps_b)
            mu_uncond = tweedie_mean(latents_step, alpha_bar_t, eps_uncond)
            mu_poe = mu_a + mu_b - mu_uncond
            eps_joint = poe_eps(eps_a, eps_b, eps_uncond)
            energy = disagreement_energy(mu_a, mu_b, mu_uncond, td_gamma)
            grad = torch.autograd.grad(energy, latents_step)[0]
            grad_norm = torch.linalg.vector_norm(grad, dim=(1, 2, 3), keepdim=True)
            grad_normalized = grad / (grad_norm + 1e-8)
            correction = -td_lambda * grad_normalized
            x0_corr = (mu_poe + correction).detach()
            velocity = eps_joint.detach()
            eps_uncond = eps_uncond.detach()
        else:
            with torch.no_grad():
                latent_model_input = scheduler.scale_model_input(latents_step.repeat(3, 1, 1, 1), timestep)
                noise_pred = unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=pe_in,
                    added_cond_kwargs=added_cond_kwargs,
                    timestep_cond=None,
                ).sample
                eps_a_raw, eps_b_raw, eps_uncond = noise_pred.chunk(3)
                eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
                eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
                alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
                mu_a = tweedie_mean(latents_step, alpha_bar_t, eps_a)
                mu_b = tweedie_mean(latents_step, alpha_bar_t, eps_b)
                mu_uncond = tweedie_mean(latents_step, alpha_bar_t, eps_uncond)
                mu_poe = mu_a + mu_b - mu_uncond
                if method == "proto_mask_layout" and proto_mask_a is not None and proto_mask_b is not None:
                    proto_bg = (1.0 - proto_mask_a - proto_mask_b).clamp_min(0.0)
                    proto_denom = proto_mask_a + proto_mask_b + proto_bg + 1e-8
                    proto_bg = proto_bg / proto_denom
                    x0_layout = proto_mask_a * mu_a + proto_mask_b * mu_b + proto_bg * mu_uncond
                    x0_corr = (1.0 - proto_mask_refine_mix) * mu_poe + proto_mask_refine_mix * x0_layout
                else:
                    x0_corr = mu_poe
                velocity = poe_eps(eps_a, eps_b, eps_uncond)

        tracker.store_step(step_index, latents.detach(), velocity, sigma, int(timestep.item()))
        latents = ddim_prev_from_x0_eps(
            scheduler=scheduler,
            timestep=timestep,
            step_index=step_index,
            x0=x0_corr,
            eps=eps_uncond,
        )

    tracker.store_final(latents.detach(), sigma=0.0)
    return latents.detach(), tracker
