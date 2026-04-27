"""poe3_correction_probe.py
=========================
Probe whether a 3rd "correction prompt" can reduce the PoE interaction gap
for a given concept pair (default: "a cat" × "a dog").

For each candidate correction prompt c*, generates three rows of images
side-by-side:
  Row 1  –  Monolithic  ("a cat and a dog")
  Row 2  –  PoE-2       (cat + dog, no correction)
  Row 3  –  PoE-3       (cat + dog + c*, 3-concept PoE)

Saves one PNG panel per correction prompt plus a summary grid.

Usage
-----
    python -m scripts.poe3_correction_probe \
        --pair-dir  /path/to/pair/seed_42/group6_collision/a_cat__x__a_dog \
        --output-dir /path/to/output/poe3_probe \
        --seed 42

All other flags have sensible defaults.  Run with --help for full list.

Theory note
-----------
Standard PoE-2 score:
    ε_PoE2 = ε_uncond + g*(ε_a - ε_uncond) + g*(ε_b - ε_uncond)

3-concept PoE adds a third guided term:
    ε_PoE3 = ε_uncond + g*(ε_a - ε_uncond)
                       + g*(ε_b - ε_uncond)
                       + g*(ε_c - ε_uncond)

If c* captures the interaction term R_t(x_t), then ε_PoE3 should be
closer to ε_mono at every step.  We measure this via the residual gap:
    Γ_t^{2} = ||ε_mono - ε_PoE2||²
    Γ_t^{3} = ||ε_mono - ε_PoE3||²

A reduction Γ_t^3 < Γ_t^2 is evidence that the correction prompt is
absorbing part of the interaction term.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Make sure the repo root is on sys.path so we can import shared utilities
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.sdxl_sdipc_utils import decode_latents_to_tensor  # noqa: E402

# ---------------------------------------------------------------------------
# 10 candidate correction prompts for "a cat" × "a dog"
# Ordered from semantic (relationship) → spatial → prior → abstract
# ---------------------------------------------------------------------------
DEFAULT_CORRECTION_PROMPTS: list[str] = [
    # 1. Direct co-occurrence
    "together",
    # 2. Spatial relationship — side-by-side, identity-agnostic
    "one next to the other",
    # 3. Agnostic left/right spatial layout
    "an object on the left and an object on the right",
    # 4. Shared activity — joint purpose
    "animals playing",
    # 5. Scene anchor — context where both plausibly exist
    "a living room with animals",
    # 6. Interaction verb — what they are doing together
    "sitting together",
    # 7. Agnostic side-by-side layout
    "two of them side by side",
    # 8. Abstract composition — purely relational
    "two different animals",
    # 9. Minimalist anchor — shared category
    "animals",
    # 10. Negation of collision — addresses the adversarial prior
    "that are not fighting",
]


# ---------------------------------------------------------------------------
# SDXL helpers
# ---------------------------------------------------------------------------

def _add_time_ids(
    height: int, width: int, batch_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def encode_prompt(
    prompt: str,
    *,
    tokenizer,
    tokenizer_2,
    text_encoder,
    text_encoder_2,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a single prompt through both SDXL text encoders."""
    inp1 = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    inp2 = tokenizer_2(
        [prompt],
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    enc1 = text_encoder(inp1.input_ids.to(device), output_hidden_states=True)
    enc2 = text_encoder_2(inp2.input_ids.to(device), output_hidden_states=True)
    embeds = torch.cat([enc1.hidden_states[-2], enc2.hidden_states[-2]], dim=-1).to(dtype=dtype)
    pooled = enc2[0] if enc2[0].ndim == 2 else enc2.text_embeds
    return embeds, pooled.to(dtype=dtype)


def load_sdxl_models(model_id: str, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Load all SDXL sub-models."""
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from diffusers import AutoencoderKL, UNet2DConditionModel

    print(f"[poe3] Loading SDXL from {model_id} ...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device=device, dtype=dtype)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2").to(device=device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device=device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device=device, dtype=torch.float32)
    text_encoder.eval()
    text_encoder_2.eval()
    unet.eval()
    vae.eval()
    print("[poe3] Models loaded.")
    return dict(
        tokenizer=tokenizer,
        tokenizer_2=tokenizer_2,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        unet=unet,
        vae=vae,
    )


def load_ddim_scheduler(model_id: str):
    from diffusers import DDIMScheduler
    return DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")


# ---------------------------------------------------------------------------
# Core sampling: returns (final_latents, gap_curve)
# gap_curve[t] = ||ε_mono - ε_poe||² at step t  (scalar per step)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_poe_n(
    *,
    init_latents: torch.Tensor,
    models: dict[str, Any],
    scheduler,
    prompt_a: str,
    prompt_b: str,
    prompt_c: str | None,          # None → PoE-2, str → PoE-3
    prompt_mono: str,              # monolithic reference
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    euler_init_noise_sigma: float,
) -> tuple[torch.Tensor, list[float]]:
    """
    Run DDIM denoising under PoE-2 or PoE-3 conditioning.

    Also evaluates ε_mono at every step on the *same* latent state
    (reference gap measurement — same design as Γ_t^ref in the paper).

    Returns
    -------
    latents   : final denoised latent (before VAE decode)
    gap_curve : list of float, one scalar per denoising step
    """
    enc = lambda p: encode_prompt(
        p,
        tokenizer=models["tokenizer"],
        tokenizer_2=models["tokenizer_2"],
        text_encoder=models["text_encoder"],
        text_encoder_2=models["text_encoder_2"],
        device=device,
        dtype=dtype,
    )

    emb_uncond, pool_uncond = enc("")
    emb_a,      pool_a      = enc(prompt_a)
    emb_b,      pool_b      = enc(prompt_b)
    emb_mono,   pool_mono   = enc(prompt_mono)

    use_poe3 = prompt_c is not None
    if use_poe3:
        emb_c, pool_c = enc(prompt_c)

    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    unet = models["unet"]

    gap_curve: list[float] = []

    for step_index, timestep in enumerate(scheduler.timesteps):
        x = latents.detach()
        t = timestep

        # ---- build batched UNet input ----
        # We always run: uncond, a, b, mono
        # For PoE-3 we additionally run: c
        # Batch layout (PoE-2): [uncond, a, b, mono]           → 4 elements
        # Batch layout (PoE-3): [uncond, a, b, c, mono]        → 5 elements

        if use_poe3:
            pe_in   = torch.cat([emb_uncond, emb_a, emb_b, emb_c,   emb_mono], dim=0)
            pool_in = torch.cat([pool_uncond, pool_a, pool_b, pool_c, pool_mono], dim=0)
            n_batch = 5
        else:
            pe_in   = torch.cat([emb_uncond, emb_a, emb_b, emb_mono], dim=0)
            pool_in = torch.cat([pool_uncond, pool_a, pool_b, pool_mono], dim=0)
            n_batch = 4

        time_ids = _add_time_ids(height, width, n_batch, device, dtype)
        lmi = scheduler.scale_model_input(x.repeat(n_batch, 1, 1, 1), t)

        noise_pred = unet(
            lmi,
            t,
            encoder_hidden_states=pe_in,
            added_cond_kwargs={"text_embeds": pool_in, "time_ids": time_ids},
        ).sample

        # ---- unpack ----
        if use_poe3:
            eps_uncond, eps_a_raw, eps_b_raw, eps_c_raw, eps_mono_raw = noise_pred.chunk(5)
        else:
            eps_uncond, eps_a_raw, eps_b_raw, eps_mono_raw = noise_pred.chunk(4)

        # ---- guided individual scores ----
        g = guidance_scale
        eps_a    = eps_uncond + g * (eps_a_raw - eps_uncond)
        eps_b    = eps_uncond + g * (eps_b_raw - eps_uncond)
        eps_mono = eps_uncond + g * (eps_mono_raw - eps_uncond)

        # ---- PoE score ----
        if use_poe3:
            eps_c   = eps_uncond + g * (eps_c_raw - eps_uncond)
            eps_poe = eps_a + eps_b + eps_c - 2.0 * eps_uncond
        else:
            eps_poe = eps_a + eps_b - eps_uncond

        # ---- reference gap ||ε_mono - ε_PoE||² ----
        diff = eps_mono - eps_poe
        gap = float(torch.linalg.vector_norm(diff, dim=(1, 2, 3)).pow(2).mean().item())
        gap_curve.append(gap)

        # ---- DDIM step using PoE score as velocity ----
        timestep_int = int(t.item()) if hasattr(t, "item") else int(t)
        alpha_prod_t = scheduler.alphas_cumprod[timestep_int].to(device=device, dtype=dtype)
        if step_index + 1 < len(scheduler.timesteps):
            prev_ts = int(scheduler.timesteps[step_index + 1].item())
            alpha_prod_prev = scheduler.alphas_cumprod[prev_ts].to(device=device, dtype=dtype)
        else:
            alpha_prod_prev = torch.as_tensor(scheduler.final_alpha_cumprod, device=device, dtype=dtype)

        sqrt_ap = alpha_prod_t.sqrt()
        sqrt_omap = (1.0 - alpha_prod_t).sqrt()
        while sqrt_ap.ndim < x.ndim:
            sqrt_ap = sqrt_ap.unsqueeze(-1)
            sqrt_omap = sqrt_omap.unsqueeze(-1)
            alpha_prod_prev = alpha_prod_prev.unsqueeze(-1)
        # Tweedie mean: x0 = (x - sqrt(1-αbar)*ε) / sqrt(αbar)
        x0 = (x - sqrt_omap * eps_poe) / sqrt_ap
        sqrt_app = alpha_prod_prev.sqrt()
        sqrt_omapp = (1.0 - alpha_prod_prev).sqrt()
        latents = sqrt_app * x0 + sqrt_omapp * eps_poe

    return latents.detach(), gap_curve


@torch.no_grad()
def run_monolithic(
    *,
    init_latents: torch.Tensor,
    models: dict[str, Any],
    scheduler,
    prompt_mono: str,
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    euler_init_noise_sigma: float,
) -> torch.Tensor:
    """Standard CFG run for the monolithic prompt."""
    enc = lambda p: encode_prompt(
        p,
        tokenizer=models["tokenizer"],
        tokenizer_2=models["tokenizer_2"],
        text_encoder=models["text_encoder"],
        text_encoder_2=models["text_encoder_2"],
        device=device,
        dtype=dtype,
    )

    emb_uncond, pool_uncond = enc("")
    emb_mono,   pool_mono   = enc(prompt_mono)

    scheduler.set_timesteps(num_inference_steps)
    latents = (init_latents / euler_init_noise_sigma).to(device=device, dtype=dtype)
    unet = models["unet"]

    for step_index, timestep in enumerate(scheduler.timesteps):
        x = latents.detach()
        t = timestep

        pe_in   = torch.cat([emb_uncond, emb_mono], dim=0)
        pool_in = torch.cat([pool_uncond, pool_mono], dim=0)
        time_ids = _add_time_ids(height, width, 2, device, dtype)
        lmi = scheduler.scale_model_input(x.repeat(2, 1, 1, 1), t)

        noise_pred = unet(
            lmi, t,
            encoder_hidden_states=pe_in,
            added_cond_kwargs={"text_embeds": pool_in, "time_ids": time_ids},
        ).sample

        eps_uncond_raw, eps_mono_raw = noise_pred.chunk(2)
        eps = eps_uncond_raw + guidance_scale * (eps_mono_raw - eps_uncond_raw)

        timestep_int = int(t.item()) if hasattr(t, "item") else int(t)
        alpha_prod_t = scheduler.alphas_cumprod[timestep_int].to(device=device, dtype=dtype)
        if step_index + 1 < len(scheduler.timesteps):
            prev_ts = int(scheduler.timesteps[step_index + 1].item())
            alpha_prod_prev = scheduler.alphas_cumprod[prev_ts].to(device=device, dtype=dtype)
        else:
            alpha_prod_prev = torch.as_tensor(scheduler.final_alpha_cumprod, device=device, dtype=dtype)

        sqrt_ap = alpha_prod_t.sqrt()
        sqrt_omap = (1.0 - alpha_prod_t).sqrt()
        while sqrt_ap.ndim < x.ndim:
            sqrt_ap = sqrt_ap.unsqueeze(-1)
            sqrt_omap = sqrt_omap.unsqueeze(-1)
            alpha_prod_prev = alpha_prod_prev.unsqueeze(-1)
        x0 = (x - sqrt_omap * eps) / sqrt_ap
        latents = alpha_prod_prev.sqrt() * x0 + (1.0 - alpha_prod_prev).sqrt() * eps

    return latents.detach()


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    if t.ndim == 4:
        t = t[0]
    arr = t.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def labeled_image(img: Image.Image, label: str, font_size: int = 20) -> Image.Image:
    header_h = font_size + 8
    canvas = Image.new("RGB", (img.width, img.height + header_h), color=(240, 240, 240))
    canvas.paste(img, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((6, 4), label, fill=(30, 30, 30), font=font)
    return canvas


def build_3row_panel(
    mono_img: Image.Image,
    poe2_img: Image.Image,
    poe3_img: Image.Image,
    correction_label: str,
    gap2: list[float],
    gap3: list[float],
) -> Image.Image:
    """3-row horizontal panel: Mono | PoE-2 | PoE-3(c*)."""
    gap2_mean = float(np.mean(gap2))
    gap3_mean = float(np.mean(gap3))
    reduction_pct = 100.0 * (gap2_mean - gap3_mean) / (gap2_mean + 1e-9)

    row1 = labeled_image(mono_img,  "Row 1: Monolithic")
    row2 = labeled_image(poe2_img,  "Row 2: PoE-2 (a cat + a dog)")
    row3 = labeled_image(poe3_img,
        f'Row 3: PoE-3 + "{correction_label}"  '
        f"[Γ2={gap2_mean:.0f}  Γ3={gap3_mean:.0f}  Δ={reduction_pct:+.1f}%]"
    )

    w = row1.width + row2.width + row3.width
    h = max(row1.height, row2.height, row3.height)
    panel = Image.new("RGB", (w, h), color=(255, 255, 255))
    panel.paste(row1, (0, 0))
    panel.paste(row2, (row1.width, 0))
    panel.paste(row3, (row1.width + row2.width, 0))
    return panel


def build_summary_grid(panels: list[tuple[str, Image.Image]]) -> Image.Image:
    """Stack all per-correction panels vertically into one summary image."""
    if not panels:
        return Image.new("RGB", (100, 100))
    total_h = sum(p.height for _, p in panels)
    max_w = max(p.width for _, p in panels)
    grid = Image.new("RGB", (max_w, total_h), color=(200, 200, 200))
    y = 0
    for _, panel in panels:
        grid.paste(panel, (0, y))
        y += panel.height
    return grid


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair-dir", default=None,
                   help="Existing pair directory with grid_assets.json (for shared init latents). "
                        "If omitted, fresh random noise is used.")
    p.add_argument("--output-dir", required=True, help="Directory to write results.")
    p.add_argument("--prompt-a", default="a cat", help="First concept prompt.")
    p.add_argument("--prompt-b", default="a dog", help="Second concept prompt.")
    p.add_argument("--prompt-mono", default="a cat and a dog",
                   help="Monolithic reference prompt (used for Row 1 and gap measurement).")
    p.add_argument("--correction-prompts", nargs="*", default=None,
                   help="Correction prompts to test. Defaults to the built-in list of 10.")
    p.add_argument("--model-id", default="stabilityai/stable-diffusion-xl-base-1.0",
                   help="HuggingFace SDXL model id.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float16",
                   choices=["float16", "float32", "bfloat16", "fp16", "fp32", "bf16"])
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    # ---- device / dtype ----
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dtype_map = {
        "float16": torch.float16, "fp16": torch.float16,
        "float32": torch.float32, "fp32": torch.float32,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype.lower()]
    if device.type == "cpu":
        dtype = torch.float32

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    correction_prompts = args.correction_prompts or DEFAULT_CORRECTION_PROMPTS
    H = W = args.image_size

    # ---- models ----
    models = load_sdxl_models(args.model_id, device, dtype)
    scheduler = load_ddim_scheduler(args.model_id)

    # ---- init latents ----
    if args.pair_dir:
        # reuse exact shared x_T from existing run so results are comparable
        from scripts.sdxl_sdipc_utils import load_shared_init_latents, canonicalize_grid_asset_payload
        pair_dir = Path(args.pair_dir).expanduser().resolve()
        payload = canonicalize_grid_asset_payload(pair_dir=pair_dir, require_base_flats=True)
        scheduler_tmp = load_ddim_scheduler(args.model_id)
        scheduler_tmp.set_timesteps(args.steps)
        euler_sigma = float(scheduler_tmp.init_noise_sigma)
        init_latents = load_shared_init_latents(
            pair_dir=pair_dir,
            euler_init_noise_sigma=euler_sigma,
            device=device,
            dtype=dtype,
        )
        print(f"[poe3] Loaded shared init latents from {pair_dir}")
    else:
        torch.manual_seed(args.seed)
        latent_side = H // 8
        init_latents = torch.randn(1, 4, latent_side, latent_side, device=device, dtype=dtype)
        scheduler.set_timesteps(args.steps)
        euler_sigma = float(scheduler.init_noise_sigma)
        print(f"[poe3] Using fresh random init latents (seed={args.seed})")

    scheduler.set_timesteps(args.steps)
    euler_sigma = float(scheduler.init_noise_sigma)

    # ================================================================
    # Row 1: Monolithic (run once, shared across all correction probes)
    # ================================================================
    print(f"\n[poe3] Generating Row 1: Monolithic  ({args.prompt_mono!r})")
    mono_latents = run_monolithic(
        init_latents=init_latents,
        models=models,
        scheduler=load_ddim_scheduler(args.model_id),
        prompt_mono=args.prompt_mono,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        height=H, width=W,
        device=device, dtype=dtype,
        euler_init_noise_sigma=euler_sigma,
    )
    mono_pixels = decode_latents_to_tensor(models["vae"], mono_latents)
    mono_img = tensor_to_pil(mono_pixels)
    mono_img.save(out_dir / "mono.png")
    print("[poe3] Row 1 saved.")

    # ================================================================
    # Row 2: PoE-2 (run once, shared across all correction probes)
    # ================================================================
    print(f"\n[poe3] Generating Row 2: PoE-2  ({args.prompt_a!r} + {args.prompt_b!r})")
    poe2_latents, gap2_curve = run_poe_n(
        init_latents=init_latents,
        models=models,
        scheduler=load_ddim_scheduler(args.model_id),
        prompt_a=args.prompt_a,
        prompt_b=args.prompt_b,
        prompt_c=None,
        prompt_mono=args.prompt_mono,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        height=H, width=W,
        device=device, dtype=dtype,
        euler_init_noise_sigma=euler_sigma,
    )
    poe2_pixels = decode_latents_to_tensor(models["vae"], poe2_latents)
    poe2_img = tensor_to_pil(poe2_pixels)
    poe2_img.save(out_dir / "poe2.png")
    print(f"[poe3] Row 2 saved.  Mean gap Γ_t = {float(np.mean(gap2_curve)):.1f}")

    # ================================================================
    # Row 3: PoE-3 — one run per correction prompt
    # ================================================================
    all_panels: list[tuple[str, Image.Image]] = []
    results: list[dict] = []

    for idx, c_prompt in enumerate(correction_prompts):
        print(f"\n[poe3] [{idx+1}/{len(correction_prompts)}] Correction prompt: {c_prompt!r}")

        poe3_latents, gap3_curve = run_poe_n(
            init_latents=init_latents,
            models=models,
            scheduler=load_ddim_scheduler(args.model_id),
            prompt_a=args.prompt_a,
            prompt_b=args.prompt_b,
            prompt_c=c_prompt,
            prompt_mono=args.prompt_mono,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            height=H, width=W,
            device=device, dtype=dtype,
            euler_init_noise_sigma=euler_sigma,
        )

        poe3_pixels = decode_latents_to_tensor(models["vae"], poe3_latents)
        poe3_img = tensor_to_pil(poe3_pixels)

        # save individual image
        slug = c_prompt.replace(" ", "_").replace("/", "-")[:60]
        poe3_img.save(out_dir / f"poe3_{idx+1:02d}_{slug}.png")

        # build 3-row panel
        panel = build_3row_panel(mono_img, poe2_img, poe3_img, c_prompt, gap2_curve, gap3_curve)
        panel_path = out_dir / f"panel_{idx+1:02d}_{slug}.png"
        panel.save(panel_path)
        all_panels.append((c_prompt, panel))

        gap2_mean = float(np.mean(gap2_curve))
        gap3_mean = float(np.mean(gap3_curve))
        reduction = 100.0 * (gap2_mean - gap3_mean) / (gap2_mean + 1e-9)
        print(f"[poe3]   Γ_PoE2={gap2_mean:.1f}  Γ_PoE3={gap3_mean:.1f}  reduction={reduction:+.1f}%")

        results.append({
            "rank": idx + 1,
            "correction_prompt": c_prompt,
            "gap2_mean": gap2_mean,
            "gap3_mean": gap3_mean,
            "gap_reduction_pct": reduction,
            "gap2_curve": gap2_curve,
            "gap3_curve": gap3_curve,
            "panel_path": str(panel_path),
        })

    # ================================================================
    # Summary grid and JSON
    # ================================================================
    summary_grid = build_summary_grid(all_panels)
    summary_grid.save(out_dir / "summary_grid.png")
    print(f"\n[poe3] Summary grid saved to {out_dir / 'summary_grid.png'}")

    # Sort by gap reduction (best first)
    results_sorted = sorted(results, key=lambda r: r["gap_reduction_pct"], reverse=True)
    (out_dir / "results.json").write_text(json.dumps(results_sorted, indent=2))

    print("\n[poe3] === Results ranked by gap reduction ===")
    print(f"{'Rank':<5} {'Reduction':>10}   Correction prompt")
    print("-" * 70)
    for r in results_sorted:
        print(f"{r['rank']:<5} {r['gap_reduction_pct']:>+9.1f}%   {r['correction_prompt']}")

    print(f"\n[poe3] All outputs written to {out_dir}")


if __name__ == "__main__":
    main()
