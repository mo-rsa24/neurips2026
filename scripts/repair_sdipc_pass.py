"""Targeted SDIPC repair: runs only the p* pass on pairs that have poe.png but
are missing grid_assets/pstar_sdipc.png. Skips the 4 base conditions entirely.

Usage (single GPU, all seeds):
    python scripts/repair_sdipc_pass.py

Usage (multi-GPU, sharded):
    CUDA_VISIBLE_DEVICES=0 python scripts/repair_sdipc_pass.py --worker-index 0 --num-workers 2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/repair_sdipc_pass.py --worker-index 1 --num-workers 2 &
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch
from tqdm.auto import tqdm

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_ECCV_SCRIPTS = _PROJECT_ROOT.parent / "eccv2026" / "scripts"

for _p in [str(_PROJECT_ROOT), str(_SCRIPT_DIR), str(_ECCV_SCRIPTS)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_taxonomy_qualitative_sdxl import (
    _load_models,
    _models_dict_from_tuple,
    DEFAULT_MODEL_ID,
)
from sdxl_sdipc_utils import (
    build_sdxl_sdipc_runtime,
    sdipc_project_sdxl_image,
    run_sdxl_precomputed_cond,
    decode_latents_to_tensor,
    load_shared_init_latents,
    merge_grid_assets,
    write_canonical_grid_assets,
    SDIPC_CONDITION,
    SDIPC_CONDITION_LABELS,
)
from PIL import Image


PILOT_DIR = Path("/datasets/mmolefe/neurips2026/pilot_5seeds")
DEFAULT_SEEDS = [42, 1, 2, 3, 4]


def find_incomplete_pairs(pilot_dir: Path, seeds: list[int]) -> list[Path]:
    """Return pair_dirs that have poe.png but are missing grid_assets/pstar_sdipc.png.

    Layout: pilot_dir/seed_N/group_key/pair_slug/
    """
    incomplete = []
    for seed in seeds:
        seed_dir = pilot_dir / f"seed_{seed}"
        if not seed_dir.exists():
            print(f"  WARN: {seed_dir} not found, skipping")
            continue
        for pair_dir in sorted(seed_dir.glob("*/*")):
            if (pair_dir / "poe.png").exists() and not (pair_dir / "grid_assets" / "pstar_sdipc.png").exists():
                incomplete.append(pair_dir)
    return incomplete


def shard(items: list, num_workers: int, worker_index: int) -> list:
    return [x for i, x in enumerate(items) if i % num_workers == worker_index]


def run_sdipc_on_pair(
    pair_dir: Path,
    models_tuple: tuple,
    sdipc_runtime: dict,
    device: torch.device,
    dtype: torch.dtype,
    guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
) -> None:
    poe_image = Image.open(pair_dir / "poe.png").convert("RGB")

    from run_taxonomy_qualitative_sdxl import _models_dict_from_tuple
    models_dict = _models_dict_from_tuple(models_tuple)
    tokenizer, tokenizer_2, text_encoder, text_encoder_2, unet, vae, scheduler = models_tuple

    euler_sigma = float(getattr(scheduler, "init_noise_sigma", 1.0))

    init_latents = load_shared_init_latents(
        pair_dir=pair_dir,
        euler_init_noise_sigma=euler_sigma,
        device=device,
        dtype=dtype,
        reference_condition="poe",
    )

    prompt_embeds, pooled_prompt_embeds = sdipc_project_sdxl_image(
        poe_image,
        runtime=sdipc_runtime,
        device=device,
        dtype=dtype,
    )

    latents_sdipc, tracker_sdipc = run_sdxl_precomputed_cond(
        init_latents=init_latents,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        models=models_dict,
        runtime=sdipc_runtime,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        device=device,
        dtype=dtype,
        model_id=DEFAULT_MODEL_ID,
        euler_init_noise_sigma=euler_sigma,
        height=height,
        width=width,
    )

    image_sdipc = decode_latents_to_tensor(vae, latents_sdipc)

    merge_grid_assets(
        pair_dir=pair_dir,
        seed=int(pair_dir.parent.parent.name.replace("seed_", "")),  # seed_42/group/pair → parent.parent = seed_42
        decoded_images={SDIPC_CONDITION: image_sdipc},
        trackers={SDIPC_CONDITION: tracker_sdipc},
        projection_method="mds",
        condition_labels=SDIPC_CONDITION_LABELS,
        source_prompts={},
    )

    write_canonical_grid_assets(pair_dir=pair_dir, require_base_flats=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--keep-clip-on-gpu", action="store_true", default=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16

    print(f"Scanning for incomplete pairs in {args.pilot_dir} ...")
    all_incomplete = find_incomplete_pairs(args.pilot_dir, args.seeds)
    my_pairs = shard(all_incomplete, args.num_workers, args.worker_index)

    print(f"Found {len(all_incomplete)} incomplete pair-dirs total.")
    print(f"Worker {args.worker_index}/{args.num_workers}: processing {len(my_pairs)} pairs.")

    if not my_pairs:
        print("Nothing to do.")
        return

    print(f"Loading SDXL from {args.model_id} ...")
    models_tuple = _load_models(args.model_id, device, dtype)
    models_dict = _models_dict_from_tuple(models_tuple)

    print("Building SD-IPC runtime (CLIP-L + CLIP-G) ...")
    sdipc_runtime = build_sdxl_sdipc_runtime(
        models=models_dict,
        model_id=args.model_id,
        device=device,
        dtype=dtype,
        keep_clip_on_device=args.keep_clip_on_gpu,
    )
    print("SD-IPC runtime ready.")

    ok = errors = 0
    for pair_dir in tqdm(my_pairs, desc="SDIPC repair"):
        label = "/".join(pair_dir.parts[-3:])  # seed_N/group/pair
        try:
            run_sdipc_on_pair(
                pair_dir=pair_dir,
                models_tuple=models_tuple,
                sdipc_runtime=sdipc_runtime,
                device=device,
                dtype=dtype,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                height=args.height,
                width=args.width,
            )
            print(f"  ✓ {label}")
            ok += 1
        except Exception:
            print(f"  ✗ {label}")
            traceback.print_exc()
            errors += 1

    print(f"\nDone: {ok} repaired, {errors} errors.")


if __name__ == "__main__":
    main()
