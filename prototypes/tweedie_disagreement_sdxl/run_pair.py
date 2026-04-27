from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import DEFAULT_OUTPUT_ROOT, METHOD_NAME, PrototypeConfig
from .export import compute_image_metrics, load_existing_image, save_prototype_bundle
from .runtime import (
    decode_latents,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_pair_context,
    load_sdxl_models,
    load_shared_latents,
)
from .sampler import run_tweedie_disagreement_sampling


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = PrototypeConfig()
    parser = argparse.ArgumentParser(description="Run the isolated SDXL Tweedie-disagreement prototype on one pair.")
    parser.add_argument("--pair-dir", required=True, help="Existing SDXL pair directory containing grid_assets.json.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT), help="Prototype output root.")
    parser.add_argument(
        "--method",
        default=cfg.method,
        choices=["gradient_penalty", "co3_balance", "two_region_split", "proto_mask_layout"],
        help="Prototype correction method.",
    )
    parser.add_argument("--model-id", default=cfg.model_id, help="SDXL model id.")
    parser.add_argument("--seed", type=int, default=None, help="Optional override for the source grid seed.")
    parser.add_argument("--steps", type=int, default=cfg.steps)
    parser.add_argument("--guidance", type=float, default=cfg.guidance)
    parser.add_argument("--td-lambda", type=float, default=cfg.td_lambda, dest="td_lambda")
    parser.add_argument("--td-gamma", type=float, default=cfg.td_gamma, dest="td_gamma")
    parser.add_argument("--td-active-frac", type=float, default=cfg.td_active_frac, dest="td_active_frac")
    parser.add_argument("--co3-beta", type=float, default=cfg.co3_beta, dest="co3_beta")
    parser.add_argument("--co3-anchor-weight", type=float, default=cfg.co3_anchor_weight, dest="co3_anchor_weight")
    parser.add_argument("--co3-mix", type=float, default=cfg.co3_mix, dest="co3_mix")
    parser.add_argument("--two-region-axis", choices=["x", "y"], default=cfg.two_region_axis, dest="two_region_axis")
    parser.add_argument("--two-region-softness", type=float, default=cfg.two_region_softness, dest="two_region_softness")
    parser.add_argument("--two-region-mix", type=float, default=cfg.two_region_mix, dest="two_region_mix")
    parser.add_argument("--proto-mask-ema", type=float, default=cfg.proto_mask_ema, dest="proto_mask_ema")
    parser.add_argument("--proto-mask-blur", type=int, default=cfg.proto_mask_blur, dest="proto_mask_blur")
    parser.add_argument("--proto-mask-mix", type=float, default=cfg.proto_mask_mix, dest="proto_mask_mix")
    parser.add_argument(
        "--proto-mask-refine-mix",
        type=float,
        default=cfg.proto_mask_refine_mix,
        dest="proto_mask_refine_mix",
    )
    parser.add_argument("--image-size", type=int, default=cfg.image_size)
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda or cpu.")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16", "fp16", "fp32", "bf16"])
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype, device)
    pair_ctx = load_pair_context(args.pair_dir, seed=args.seed)

    output_root = Path(args.output_dir).expanduser().resolve()
    output_dir = output_root / "pairs" / pair_ctx.pair_slug / f"seed_{pair_ctx.seed}"

    print(f"[{METHOD_NAME}] source pair: {pair_ctx.pair_dir}")
    print(f"[{METHOD_NAME}] output dir : {output_dir}")
    print(f"[{METHOD_NAME}] prompts    : {pair_ctx.prompt_a!r} x {pair_ctx.prompt_b!r}")
    print(f"[{METHOD_NAME}] seed       : {pair_ctx.seed}")
    print(f"[{METHOD_NAME}] device     : {device} / {dtype}")
    print(f"[{METHOD_NAME}] method     : {args.method}")

    models = load_sdxl_models(model_id=args.model_id, device=device, dtype=dtype)
    scheduler = load_ddim_scheduler(args.model_id)
    init_latents, euler_sigma = load_shared_latents(
        pair_dir=pair_ctx.pair_dir,
        seed=pair_ctx.seed,
        device=device,
        dtype=dtype,
        models=models,
        height=args.image_size,
        width=args.image_size,
    )

    latents, tracker = run_tweedie_disagreement_sampling(
        init_latents=init_latents,
        models=models,
        scheduler=scheduler,
        prompt_a=pair_ctx.prompt_a,
        prompt_b=pair_ctx.prompt_b,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        td_lambda=args.td_lambda,
        td_gamma=args.td_gamma,
        td_active_frac=args.td_active_frac,
        method=args.method,
        co3_beta=args.co3_beta,
        co3_anchor_weight=args.co3_anchor_weight,
        co3_mix=args.co3_mix,
        two_region_axis=args.two_region_axis,
        two_region_softness=args.two_region_softness,
        two_region_mix=args.two_region_mix,
        proto_mask_ema=args.proto_mask_ema,
        proto_mask_blur=args.proto_mask_blur,
        proto_mask_mix=args.proto_mask_mix,
        proto_mask_refine_mix=args.proto_mask_refine_mix,
        device=device,
        dtype=dtype,
        euler_init_noise_sigma=euler_sigma,
        height=args.image_size,
        width=args.image_size,
    )

    image_tensor = decode_latents(models, latents).cpu()
    source_images = {
        "prompt_a": load_existing_image(pair_ctx.pair_dir, pair_ctx.metadata, "prompt_a"),
        "prompt_b": load_existing_image(pair_ctx.pair_dir, pair_ctx.metadata, "prompt_b"),
        "monolithic": load_existing_image(pair_ctx.pair_dir, pair_ctx.metadata, "monolithic"),
        "poe": load_existing_image(pair_ctx.pair_dir, pair_ctx.metadata, "poe"),
    }
    comparisons: dict[str, dict[str, float]] = {}
    for label, source in source_images.items():
        if source is None:
            continue
        comparisons[label] = compute_image_metrics(source, image_tensor)

    run_config = {
        "method": args.method,
        "guidance": args.guidance,
        "steps": args.steps,
        "td_lambda": args.td_lambda,
        "td_gamma": args.td_gamma,
        "td_active_frac": args.td_active_frac,
        "co3_beta": args.co3_beta,
        "co3_anchor_weight": args.co3_anchor_weight,
        "co3_mix": args.co3_mix,
        "two_region_axis": args.two_region_axis,
        "two_region_softness": args.two_region_softness,
        "two_region_mix": args.two_region_mix,
        "proto_mask_ema": args.proto_mask_ema,
        "proto_mask_blur": args.proto_mask_blur,
        "proto_mask_mix": args.proto_mask_mix,
        "proto_mask_refine_mix": args.proto_mask_refine_mix,
    }

    save_prototype_bundle(
        output_dir=output_dir,
        pair_slug=pair_ctx.pair_slug,
        source_pair_dir=pair_ctx.pair_dir,
        prompt_a=pair_ctx.prompt_a,
        prompt_b=pair_ctx.prompt_b,
        seed=pair_ctx.seed,
        guidance=args.guidance,
        steps=args.steps,
        td_lambda=args.td_lambda,
        td_gamma=args.td_gamma,
        td_active_frac=args.td_active_frac,
        image_tensor=image_tensor,
        tracker=tracker,
        source_metadata=pair_ctx.metadata,
        comparisons=comparisons,
        source_images=source_images,
    )
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print(f"[{METHOD_NAME}] wrote prototype bundle to {output_dir}")
    if comparisons:
        for label, metrics in comparisons.items():
            print(
                f"[{METHOD_NAME}] {label:>11s} -> mse={metrics['mse']:.6f} "
                f"l1={metrics['l1']:.6f} cosine={metrics['cosine']:.6f}"
            )


if __name__ == "__main__":
    main()
