from __future__ import annotations

import json
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from scripts.sdxl_sdipc_utils import decode_latents_to_tensor, load_shared_init_latents


@dataclass
class PairContext:
    pair_dir: Path
    pair_slug: str
    prompt_a: str
    prompt_b: str
    seed: int
    metadata: dict[str, Any]


class LatentTrajectoryCollector:
    """Minimal local tracker with the same shape contract used elsewhere in the repo."""

    def __init__(self, num_steps: int, batch_size: int, z_channels: int, latent_height: int, latent_width: int):
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.shape = (z_channels, latent_height, latent_width)
        self.trajectories = torch.zeros((num_steps + 1, batch_size, z_channels, latent_height, latent_width))
        self.velocities = torch.zeros((num_steps, batch_size, z_channels, latent_height, latent_width))
        self.sigmas = torch.zeros(num_steps + 1)
        self.timesteps = torch.zeros(num_steps)

    def store_step(
        self,
        step: int,
        latents: torch.Tensor,
        velocity: torch.Tensor | None,
        sigma: float,
        timestep: float | int | None,
    ) -> None:
        self.trajectories[step] = latents.detach().cpu()
        if velocity is not None:
            self.velocities[step] = velocity.detach().cpu()
        self.sigmas[step] = float(sigma)
        if timestep is not None:
            self.timesteps[step] = float(timestep)

    def store_final(self, latents: torch.Tensor, sigma: float = 0.0) -> None:
        self.trajectories[-1] = latents.detach().cpu()
        self.sigmas[-1] = float(sigma)


def infer_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping[dtype_arg.lower()]
    if device.type == "cpu" and dtype != torch.float32:
        return torch.float32
    return dtype


def load_pair_context(pair_dir: str | Path, seed: int | None = None) -> PairContext:
    pair_dir = Path(pair_dir).expanduser().resolve()
    asset_path = pair_dir / "grid_assets.json"
    if not asset_path.exists():
        raise FileNotFoundError(f"Missing pair asset file: {asset_path}")

    payload = json.loads(asset_path.read_text())
    pair = payload.get("pair") or []
    if len(pair) != 2:
        raise ValueError(f"Expected two prompts in {asset_path}, got: {pair!r}")

    resolved_seed = int(seed if seed is not None else payload.get("seed", 42))
    return PairContext(
        pair_dir=pair_dir,
        pair_slug=str(payload.get("pair_slug") or pair_dir.name),
        prompt_a=str(pair[0]),
        prompt_b=str(pair[1]),
        seed=resolved_seed,
        metadata=payload,
    )


def load_sdxl_models(*, model_id: str, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    try:
        from transformers import CLIPTextModelWithProjection
    except ImportError as exc:  # pragma: no cover - environment-specific import guard
        raise ImportError("CLIPTextModelWithProjection is required for SDXL.") from exc

    transformers_safetensors = "use_safetensors" in inspect.signature(CLIPTextModel.from_pretrained).parameters
    st_kwargs = {"use_safetensors": True} if transformers_safetensors else {}
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype, use_safetensors=True).to(device)
    if getattr(vae.config, "force_upcast", False) and vae.dtype != torch.float32:
        vae = vae.to(dtype=torch.float32)

    models: dict[str, Any] = {
        "vae": vae,
        "tokenizer": CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer"),
        "text_encoder": CLIPTextModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=dtype, **st_kwargs
        ).to(device),
        "tokenizer_2": CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2"),
        "text_encoder_2": CLIPTextModelWithProjection.from_pretrained(
            model_id, subfolder="text_encoder_2", torch_dtype=dtype, **st_kwargs
        ).to(device),
        "unet": UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", torch_dtype=dtype, use_safetensors=True
        ).to(device),
    }
    return models


def load_ddim_scheduler(model_id: str):
    from diffusers import DDIMScheduler

    return DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")


def load_shared_latents(
    *,
    pair_dir: Path,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    models: dict[str, Any] | None = None,
    height: int | None = None,
    width: int | None = None,
) -> tuple[torch.Tensor, float]:
    euler_sigma = 1.0
    try:
        latents = load_shared_init_latents(
            pair_dir=pair_dir,
            euler_init_noise_sigma=euler_sigma,
            device=device,
            dtype=dtype,
            reference_condition="poe",
        )
        return latents, euler_sigma
    except FileNotFoundError:
        if models is None:
            raise

        unet = models["unet"]
        in_channels = int(getattr(unet.config, "in_channels", 4))
        latent_h = int(height // 8) if height is not None else None
        latent_w = int(width // 8) if width is not None else None

        if latent_h is None or latent_w is None:
            sample_size = getattr(unet.config, "sample_size", None)
            if isinstance(sample_size, (list, tuple)):
                latent_h = int(sample_size[0])
                latent_w = int(sample_size[-1])
            elif sample_size is not None:
                latent_h = int(sample_size)
                latent_w = int(sample_size)
            else:
                raise

        # Seed on CPU so fallback noise is stable across CPU/GPU hosts.
        cpu_dtype = dtype if dtype != torch.bfloat16 else torch.float32
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latents = torch.randn(
            1,
            in_channels,
            latent_h,
            latent_w,
            device="cpu",
            dtype=cpu_dtype,
            generator=generator,
        ).to(device=device, dtype=dtype)
    return latents, euler_sigma


def decode_latents(models: dict[str, Any], latents: torch.Tensor) -> torch.Tensor:
    vae = models["vae"]
    with torch.no_grad():
        return decode_latents_to_tensor(vae, latents.to(vae.dtype))
