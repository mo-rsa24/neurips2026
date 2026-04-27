"""Combined SDXL taxonomy run: generates all 5 conditions (A, B, A∧B, PoE, PoE p*) in
a single GPU pass into one output directory.

Reuses run_pair() from eccv2026 for the base 4 conditions, then immediately runs the
SD-IPC p* pass on the PoE image within the same pair directory.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Path setup: allow running from repo root or scripts/ directly
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_ECCV_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "eccv2026" / "scripts"

for _p in [str(_PROJECT_ROOT), str(_SCRIPT_DIR), str(_ECCV_SCRIPTS)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Imports from eccv2026 base script
# ---------------------------------------------------------------------------
try:
    from run_taxonomy_qualitative_sdxl import (
        TaxonomyExperimentConfig,
        format_pair_slug,
        _load_models,
        _models_dict_from_tuple,
        _load_roster_manifest,
        _shard_pairs,
        _pair_output_dir,
        _build_run_manifest,
        run_pair,
        DEFAULT_MODEL_ID,
        GROUP_ORDER,
        TAXONOMY_GROUPS,
    )
except ImportError as e:
    raise ImportError(
        f"Cannot import from run_taxonomy_qualitative_sdxl: {e}\n"
        f"sys.path = {sys.path}"
    ) from e

# ---------------------------------------------------------------------------
# Imports from sdxl_sdipc_utils (neurips2026 scripts/ has a copy)
# ---------------------------------------------------------------------------
try:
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
except ImportError as e:
    raise ImportError(
        f"Cannot import from sdxl_sdipc_utils: {e}\n"
        f"sys.path = {sys.path}"
    ) from e

from PIL import Image

# ---------------------------------------------------------------------------
# Taxonomy manifest imports (from neurips2026/scripts/)
# ---------------------------------------------------------------------------
try:
    from taxonomy_manifest import normalize_group_key
except ImportError:
    from scripts.taxonomy_manifest import normalize_group_key


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_pair_token(spec: str) -> tuple[str, str, str]:
    """Parse 'group/prompt_a__x__prompt_b' into (group, prompt_a, prompt_b)."""
    if "/" in spec:
        group_part, slug_part = spec.split("/", 1)
        group = normalize_group_key(group_part)
    else:
        group = ""
        slug_part = spec
    if "__x__" in slug_part:
        raw_a, raw_b = slug_part.split("__x__", 1)
        prompt_a = raw_a.replace("_", " ")
        prompt_b = raw_b.replace("_", " ")
    else:
        raise ValueError(f"Cannot parse pair spec '{spec}'. Expected 'group/a__x__b'.")
    return group, prompt_a, prompt_b


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _claim_path(pair_dir: Path) -> Path:
    return pair_dir / ".run_claim.json"


def _required_base_outputs(pair_dir: Path) -> tuple[Path, ...]:
    return (
        pair_dir / "poe.png",
        pair_dir / "monolithic.png",
        pair_dir / "grid_assets.json",
        pair_dir / "grid_assets" / "trajectory_flat_poe.npy",
        pair_dir / "grid_assets" / "trajectory_flat_monolithic.npy",
        pair_dir / "grid_assets" / "interaction_gap" / "reference_gap_summary.json",
    )


def _is_base_complete(pair_dir: Path) -> bool:
    return all(path.exists() for path in _required_base_outputs(pair_dir))


def _read_claim(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _claim_is_stale(claim: dict[str, Any] | None, timeout_minutes: int) -> bool:
    if not claim:
        return True
    started_at_epoch = claim.get("started_at_epoch")
    if started_at_epoch is None:
        return True
    try:
        age_seconds = time.time() - float(started_at_epoch)
    except Exception:
        return True
    return age_seconds > timeout_minutes * 60


def _acquire_pair_claim(
    *,
    pair_dir: Path,
    worker_index: int,
    run_name: str,
    timeout_minutes: int,
    overwrite_existing: bool,
) -> tuple[bool, str]:
    claim_path = _claim_path(pair_dir)
    if overwrite_existing and claim_path.exists():
        try:
            claim_path.unlink()
        except FileNotFoundError:
            pass

    claim_payload = {
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "worker_index": int(worker_index),
        "run_name": run_name,
        "started_at": _utc_now_iso(),
        "started_at_epoch": time.time(),
    }

    try:
        fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        existing_claim = _read_claim(claim_path)
        if not _claim_is_stale(existing_claim, timeout_minutes):
            owner = existing_claim.get("hostname", "unknown-host") if existing_claim else "unknown-host"
            return False, f"claimed by {owner}"
        try:
            claim_path.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)

    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(claim_payload, handle, indent=2)
    return True, "claimed"


def _release_pair_claim(pair_dir: Path) -> None:
    try:
        _claim_path(pair_dir).unlink()
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Per-pair combined run
# ---------------------------------------------------------------------------

def run_pair_with_sdipc(
    *,
    prompt_a: str,
    prompt_b: str,
    group: str,
    pair_dir: Path,
    models_tuple: tuple,
    sdipc_runtime: dict[str, Any] | None,
    config: TaxonomyExperimentConfig,
    device: torch.device,
    dtype: torch.dtype,
    execution_mode: str,
) -> dict[str, Any]:
    """Run the 4 base conditions then the SD-IPC p* condition in the same pair_dir."""
    tokenizer, tokenizer_2, text_encoder, text_encoder_2, unet, vae, scheduler = models_tuple

    # ------------------------------------------------------------------
    # Step 1: Run base 4 conditions (saves flat .npy + images + grid_assets.json)
    # ------------------------------------------------------------------
    summary = run_pair(
        prompt_a,
        prompt_b,
        pair_dir,
        tokenizer,
        tokenizer_2,
        text_encoder,
        text_encoder_2,
        unet,
        vae,
        scheduler,
        scale=config.guidance_scale,
        steps=config.num_inference_steps,
        seed=config.seed,
        height=config.height,
        width=config.width,
        device=device,
        dtype=dtype,
        model_id=config.model_id,
        projection=config.projection,
        group=group,
    )

    if execution_mode == "base_only" or sdipc_runtime is None:
        return summary

    # ------------------------------------------------------------------
    # Step 2: SD-IPC p* — project PoE image back through CLIP → re-denoise
    # ------------------------------------------------------------------
    poe_img_path = pair_dir / "poe.png"
    if not poe_img_path.exists():
        raise FileNotFoundError(f"PoE image not found after base run: {poe_img_path}")

    poe_image = Image.open(poe_img_path).convert("RGB")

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

    models_dict = _models_dict_from_tuple(models_tuple)

    latents_sdipc, tracker_sdipc = run_sdxl_precomputed_cond(
        init_latents=init_latents,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        models=models_dict,
        runtime=sdipc_runtime,
        guidance_scale=config.guidance_scale,
        num_inference_steps=config.num_inference_steps,
        device=device,
        dtype=dtype,
        model_id=config.model_id,
        euler_init_noise_sigma=euler_sigma,
        height=config.height,
        width=config.width,
    )

    image_sdipc = decode_latents_to_tensor(vae, latents_sdipc)

    # ------------------------------------------------------------------
    # Step 3: Merge pstar_sdipc into the same pair_dir
    # ------------------------------------------------------------------
    merge_grid_assets(
        pair_dir=pair_dir,
        seed=config.seed,
        decoded_images={SDIPC_CONDITION: image_sdipc},
        trackers={SDIPC_CONDITION: tracker_sdipc},
        projection_method=config.projection,
        condition_labels=SDIPC_CONDITION_LABELS,
        source_prompts={},
    )

    # ------------------------------------------------------------------
    # Step 4: Recompute joint MDS over all 5 conditions
    # ------------------------------------------------------------------
    write_canonical_grid_assets(pair_dir=pair_dir, require_base_flats=True)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SDXL taxonomy with combined base+SDIPC p* generation."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--execution-mode",
        type=str,
        default="base_only",
        choices=["base_only", "full_inline"],
        help="Run only the 4 base conditions plus interaction-gap logging, or keep inline SD-IPC.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Single output root directory.")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Taxonomy groups to run (canonical keys). Mutually exclusive with --pairs.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[],
        help="Explicit pairs as 'group/prompt_a__x__prompt_b'. Overrides --groups.",
    )
    parser.add_argument(
        "--roster-manifest",
        type=str,
        default="",
        help="Frozen roster manifest JSON. When set, run only its selected pairs.",
    )
    parser.add_argument("--max-per-group", type=int, default=0, help="Limit N pairs per group (0 = all).")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Seed list.")
    parser.add_argument("--grid-seed", type=int, default=None, help="Representative seed (defaults to first).")
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--projection", type=str, default="mds", choices=["pca", "mds"])
    parser.add_argument(
        "--log-interaction-gap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log theorem-aligned mono-vs-PoE interaction-gap diagnostics.",
    )
    parser.add_argument(
        "--interaction-gap-mode",
        type=str,
        default="reference_and_poe",
        choices=["reference_only", "reference_and_poe"],
        help="Whether to persist only reference-path residuals or both reference and PoE residuals.",
    )
    parser.add_argument(
        "--save-interaction-arrays",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Persist residual heatmap arrays for all pairs.",
    )
    parser.add_argument(
        "--representative-only-interaction-arrays",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist residual heatmap arrays for representative pairs only.",
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gpu-id", type=int, default=None, help="Pin worker to CUDA:N.")
    parser.add_argument("--num-workers", type=int, default=1, help="Shard pair list across N workers.")
    parser.add_argument("--worker-index", type=int, default=0, help="Zero-based worker shard index.")
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip pair-seed records whose base outputs and interaction-gap logs already exist.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ignore completion checks and rerun even if outputs already exist.",
    )
    parser.add_argument(
        "--claim-timeout-minutes",
        type=int,
        default=720,
        help="Treat a pair claim as stale after this many minutes.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="interaction_rerun",
        help="User-facing run label stored in claim metadata.",
    )
    parser.add_argument(
        "--sdipc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate SD-IPC p* condition (default: on). Use --no-sdipc to skip.",
    )
    parser.add_argument(
        "--keep-clip-on-gpu",
        action="store_true",
        default=True,
        help="Keep CLIP models on GPU between records for speed (default: on).",
    )
    parser.add_argument(
        "--no-keep-clip-on-gpu",
        dest="keep_clip_on_gpu",
        action="store_false",
        help="Move CLIP models to CPU between records to save VRAM.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Device setup
    # ------------------------------------------------------------------
    if args.device != "auto" and args.gpu_id is not None:
        raise ValueError("Use either --device or --gpu-id, not both.")
    if args.gpu_id is not None:
        device_str = f"cuda:{args.gpu_id}"
    elif args.device != "auto":
        device_str = args.device
    else:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # ------------------------------------------------------------------
    # Seeds
    # ------------------------------------------------------------------
    seeds = list(args.seeds)
    grid_seed = int(args.grid_seed) if args.grid_seed is not None else seeds[0]
    if grid_seed not in seeds:
        raise ValueError(f"--grid-seed {grid_seed} must be in --seeds {seeds}")
    multi_seed_layout = len(seeds) > 1

    # ------------------------------------------------------------------
    # Output directory
    # ------------------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Pair selection
    # ------------------------------------------------------------------
    if sum([bool(args.roster_manifest), bool(args.pairs), bool(args.groups)]) > 1:
        raise ValueError("Use at most one of --roster-manifest, --pairs, --groups.")

    pairs_to_run: list[tuple[str, str, str]] = []

    if args.roster_manifest:
        pairs_to_run = _load_roster_manifest(Path(args.roster_manifest))
    elif args.pairs:
        seen: set[tuple[str, str, str]] = set()
        for spec in args.pairs:
            resolved = _resolve_pair_token(spec)
            if resolved not in seen:
                seen.add(resolved)
                pairs_to_run.append(resolved)
    else:
        groups = [normalize_group_key(g) for g in (args.groups or GROUP_ORDER)]
        invalid = [g for g in groups if g not in TAXONOMY_GROUPS]
        if invalid:
            raise ValueError(f"Unknown groups: {invalid}. Valid: {sorted(TAXONOMY_GROUPS)}")
        for group in groups:
            added = 0
            for prompt_a, prompt_b in TAXONOMY_GROUPS[group]["pairs"]:
                pairs_to_run.append((group, prompt_a, prompt_b))
                added += 1
                if args.max_per_group > 0 and added >= args.max_per_group:
                    break

    all_pairs_requested = list(pairs_to_run)
    pairs_to_run = _shard_pairs(
        pairs_to_run,
        num_workers=int(args.num_workers),
        worker_index=int(args.worker_index),
    )

    # ------------------------------------------------------------------
    # Run manifest
    # ------------------------------------------------------------------
    run_manifest = _build_run_manifest(
        pairs_to_run=pairs_to_run,
        all_pairs_requested=all_pairs_requested,
        args=args,
        output_dir=output_dir,
        seeds=seeds,
        multi_seed_layout=multi_seed_layout,
    )
    global_manifest = dict(run_manifest)
    global_manifest["selected_pairs"] = list(global_manifest.get("all_requested_pairs", []))
    global_manifest["worker_index"] = None
    global_manifest["worker_pair_count"] = len(all_pairs_requested)
    global_manifest["worker_record_count"] = len(all_pairs_requested) * len(seeds)
    manifest_path = output_dir / "sdxl_qualitative_run_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(global_manifest, indent=2))
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    worker_manifest_path = logs_dir / f"run_manifest_worker_{args.worker_index}.json"
    worker_manifest_path.write_text(json.dumps(run_manifest, indent=2))

    # ------------------------------------------------------------------
    # Load SDXL models
    # ------------------------------------------------------------------
    print(f"Loading SDXL from {args.model_id} on {device}...")
    models_tuple = _load_models(args.model_id, device, dtype)
    models_dict = _models_dict_from_tuple(models_tuple)

    # ------------------------------------------------------------------
    # Load SD-IPC runtime (CLIP models)
    # ------------------------------------------------------------------
    sdipc_runtime: dict[str, Any] | None = None
    if args.execution_mode == "full_inline" and args.sdipc:
        print("Building SD-IPC runtime (loading CLIP-L + CLIP-G)...")
        sdipc_runtime = build_sdxl_sdipc_runtime(
            models=models_dict,
            model_id=args.model_id,
            device=device,
            dtype=dtype,
            keep_clip_on_device=bool(args.keep_clip_on_gpu),
        )
        print("SD-IPC runtime ready.")
    elif args.execution_mode == "base_only":
        print("--execution-mode=base_only: skipping inline SD-IPC and focusing on base outputs.")
    else:
        print("--no-sdipc set: skipping p* condition.")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    total_records = len(pairs_to_run) * len(seeds)
    print(
        f"Running {len(pairs_to_run)} pairs × {len(seeds)} seed(s) "
        f"= {total_records} records | worker {args.worker_index}/{args.num_workers}"
    )

    for group, prompt_a, prompt_b in tqdm(pairs_to_run, desc="Pairs"):
        pair_slug = format_pair_slug(prompt_a, prompt_b)
        for seed in seeds:
            pair_dir = _pair_output_dir(
                output_dir,
                group,
                pair_slug,
                seed=seed,
                multi_seed_layout=multi_seed_layout,
            )
            config = TaxonomyExperimentConfig(
                group=group,
                prompt_a=prompt_a,
                prompt_b=prompt_b,
                model_id=args.model_id,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=seed,
                projection=args.projection,
                height=args.height,
                width=args.width,
                log_interaction_gap=bool(args.log_interaction_gap),
                interaction_gap_mode=str(args.interaction_gap_mode),
                save_interaction_arrays=bool(args.save_interaction_arrays),
                representative_only_interaction_arrays=bool(args.representative_only_interaction_arrays),
            )
            if bool(args.skip_existing) and not bool(args.overwrite_existing) and _is_base_complete(pair_dir):
                print(f"  ↷ {group}/{pair_slug}/seed_{seed}: already complete")
                continue

            acquired, claim_reason = _acquire_pair_claim(
                pair_dir=pair_dir,
                worker_index=int(args.worker_index),
                run_name=str(args.run_name),
                timeout_minutes=int(args.claim_timeout_minutes),
                overwrite_existing=bool(args.overwrite_existing),
            )
            if not acquired:
                print(f"  ↷ {group}/{pair_slug}/seed_{seed}: {claim_reason}")
                continue
            try:
                run_pair_with_sdipc(
                    prompt_a=prompt_a,
                    prompt_b=prompt_b,
                    group=group,
                    pair_dir=pair_dir,
                    models_tuple=models_tuple,
                    sdipc_runtime=sdipc_runtime,
                    config=config,
                    device=device,
                    dtype=dtype,
                    execution_mode=str(args.execution_mode),
                )
                sdipc_tag = "+sdipc" if (sdipc_runtime is not None and args.execution_mode == "full_inline") else ""
                print(f"  ✓ {group}/{pair_slug}/seed_{seed}{sdipc_tag}")
                _release_pair_claim(pair_dir)
            except Exception as exc:
                print(f"  ✗ {group}/{pair_slug}/seed_{seed}: {exc}")

    print("\n✓ Combined taxonomy+SDIPC run complete")
    print(f"  Output: {output_dir}")


if __name__ == "__main__":
    main()
