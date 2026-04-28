"""Shared sampling primitives for the M2 / M3 / M2+M3 method runners."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image

from prototypes.spatial_interaction_sdxl.runtime import (
    LatentTrajectoryCollector,
    PilotPairSeed,
    decode_latents,
    ddim_prev_from_x0_eps,
    encode_prompt_sdxl,
    guided_eps,
    load_shared_latents,
    poe_eps,
    tweedie_mean,
)


def add_time_ids(*, height, width, batch_size, device, dtype):
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@dataclass
class SamplerOutputs:
    latents: torch.Tensor
    image: torch.Tensor
    tracker: LatentTrajectoryCollector
    extras: dict


def write_decoded_image(image_tensor: torch.Tensor, path: Path) -> Path:
    """Convert a decoded VAE-output tensor in [-1, 1] to a PNG."""
    arr = image_tensor.detach().float().clamp(-1.0, 1.0)
    arr = (arr + 1.0) * 0.5
    arr = (arr.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[0] == 3:
        arr = arr.permute(1, 2, 0)
    Image.fromarray(arr.cpu().numpy()).save(str(path))
    return path


def initial_latents_for_pair(
    *,
    cell: PilotPairSeed,
    models: dict,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, float]:
    """Recover the same x_T used in the pilot for a fair comparison."""
    return load_shared_latents(
        pair_dir=cell.pair_dir,
        seed=cell.seed,
        device=device,
        dtype=dtype,
        models=models,
        height=cell.height,
        width=cell.width,
    )


@torch.no_grad()
def run_m2_replace(
    *,
    init_latents: torch.Tensor,
    models: dict,
    scheduler,
    seq_j: torch.Tensor,
    pool_j: torch.Tensor,
    seq_e: torch.Tensor,
    pool_e: torch.Tensor,
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    euler_init_noise_sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> SamplerOutputs:
    """Single guided UNet branch using the synthesized joint embedding ê_J."""
    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    tracker = LatentTrajectoryCollector(num_inference_steps, 1, latents.shape[1], latents.shape[2], latents.shape[3])
    pe_in = torch.cat([seq_j, seq_e], dim=0)
    pool_in = torch.cat([pool_j, pool_e], dim=0)
    cond = {"text_embeds": pool_in, "time_ids": add_time_ids(height=height, width=width, batch_size=2, device=device, dtype=dtype)}
    unet = models["unet"]

    for step_index, timestep in enumerate(scheduler.timesteps):
        latent_input = scheduler.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
        noise = unet(latent_input, timestep, encoder_hidden_states=pe_in, added_cond_kwargs=cond, timestep_cond=None).sample
        eps_j_raw, eps_uncond = noise.chunk(2)
        eps_j = guided_eps(eps_j_raw, eps_uncond, guidance_scale)
        alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
        x0 = tweedie_mean(latents, alpha_bar_t, eps_j)
        tracker.store_step(step_index, latents, eps_j, float(step_index) / float(num_inference_steps), int(timestep.item()))
        latents = ddim_prev_from_x0_eps(scheduler=scheduler, timestep=timestep, step_index=step_index, x0=x0, eps=eps_uncond)
    tracker.store_final(latents)
    image = decode_latents(models, latents).cpu()
    return SamplerOutputs(latents=latents, image=image, tracker=tracker, extras={})


@torch.no_grad()
def run_m2_correction(
    *,
    init_latents: torch.Tensor,
    models: dict,
    scheduler,
    seq_a: torch.Tensor,
    pool_a: torch.Tensor,
    seq_b: torch.Tensor,
    pool_b: torch.Tensor,
    seq_e: torch.Tensor,
    pool_e: torch.Tensor,
    seq_j: torch.Tensor,
    pool_j: torch.Tensor,
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    euler_init_noise_sigma: float,
    device: torch.device,
    dtype: torch.dtype,
    correction_strength: float = 1.0,
) -> SamplerOutputs:
    """Add (eps_synth - eps_PoE) as a correction to the PoE step."""
    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    tracker = LatentTrajectoryCollector(num_inference_steps, 1, latents.shape[1], latents.shape[2], latents.shape[3])

    pe = torch.cat([seq_a, seq_b, seq_j, seq_e], dim=0)
    pool = torch.cat([pool_a, pool_b, pool_j, pool_e], dim=0)
    cond = {"text_embeds": pool, "time_ids": add_time_ids(height=height, width=width, batch_size=4, device=device, dtype=dtype)}
    unet = models["unet"]

    for step_index, timestep in enumerate(scheduler.timesteps):
        latent_input = scheduler.scale_model_input(latents.repeat(4, 1, 1, 1), timestep)
        noise = unet(latent_input, timestep, encoder_hidden_states=pe, added_cond_kwargs=cond, timestep_cond=None).sample
        eps_a_raw, eps_b_raw, eps_synth_raw, eps_uncond = noise.chunk(4)
        eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
        eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
        eps_synth = guided_eps(eps_synth_raw, eps_uncond, guidance_scale)
        eps_p = poe_eps(eps_a, eps_b, eps_uncond)
        eps_corrected = eps_p + correction_strength * (eps_synth - eps_p)
        alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
        x0 = tweedie_mean(latents, alpha_bar_t, eps_corrected)
        tracker.store_step(step_index, latents, eps_corrected, float(step_index) / float(num_inference_steps), int(timestep.item()))
        latents = ddim_prev_from_x0_eps(scheduler=scheduler, timestep=timestep, step_index=step_index, x0=x0, eps=eps_uncond)
    tracker.store_final(latents)
    image = decode_latents(models, latents).cpu()
    return SamplerOutputs(latents=latents, image=image, tracker=tracker, extras={})


@torch.no_grad()
def run_vanilla_poe(
    *,
    init_latents: torch.Tensor,
    models: dict,
    scheduler,
    seq_a: torch.Tensor,
    pool_a: torch.Tensor,
    seq_b: torch.Tensor,
    pool_b: torch.Tensor,
    seq_e: torch.Tensor,
    pool_e: torch.Tensor,
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    euler_init_noise_sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> SamplerOutputs:
    """Reference vanilla PoE sampler — used as a sanity baseline if needed."""
    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    tracker = LatentTrajectoryCollector(num_inference_steps, 1, latents.shape[1], latents.shape[2], latents.shape[3])
    pe = torch.cat([seq_a, seq_b, seq_e], dim=0)
    pool = torch.cat([pool_a, pool_b, pool_e], dim=0)
    cond = {"text_embeds": pool, "time_ids": add_time_ids(height=height, width=width, batch_size=3, device=device, dtype=dtype)}
    unet = models["unet"]
    for step_index, timestep in enumerate(scheduler.timesteps):
        latent_input = scheduler.scale_model_input(latents.repeat(3, 1, 1, 1), timestep)
        noise = unet(latent_input, timestep, encoder_hidden_states=pe, added_cond_kwargs=cond, timestep_cond=None).sample
        eps_a_raw, eps_b_raw, eps_uncond = noise.chunk(3)
        eps_a = guided_eps(eps_a_raw, eps_uncond, guidance_scale)
        eps_b = guided_eps(eps_b_raw, eps_uncond, guidance_scale)
        eps_p = poe_eps(eps_a, eps_b, eps_uncond)
        alpha_bar_t = scheduler.alphas_cumprod[int(timestep.item())].to(device=device, dtype=dtype)
        x0 = tweedie_mean(latents, alpha_bar_t, eps_p)
        tracker.store_step(step_index, latents, eps_p, float(step_index) / float(num_inference_steps), int(timestep.item()))
        latents = ddim_prev_from_x0_eps(scheduler=scheduler, timestep=timestep, step_index=step_index, x0=x0, eps=eps_uncond)
    tracker.store_final(latents)
    image = decode_latents(models, latents).cpu()
    return SamplerOutputs(latents=latents, image=image, tracker=tracker, extras={})
