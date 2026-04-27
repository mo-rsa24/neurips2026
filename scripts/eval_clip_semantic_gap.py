#!/usr/bin/env python3
"""
CLIP-based semantic gap evaluation.

For each pair and seed, computes:
  1. CLIP semantic gap between mono and PoE decoded images:
       clip_mono_poe_gap = 1 - cosine_similarity(CLIP(mono), CLIP(poe))
     High gap = methods produce semantically different images (large interaction field).
     Low gap  = methods produce similar images (negligible interaction).

  2. CLIP solo coverage per condition (mono, poe, pstar_sdipc, c1, c2):
       sim_c1 = cosine_similarity(CLIP(output), CLIP(solo_a))
       sim_c2 = cosine_similarity(CLIP(output), CLIP(solo_b))
       joint_coverage = (sim_c1 + sim_c2) / 2
       balance = 1 - |sim_c1 - sim_c2|

This metric is group-agnostic: the same computation applies to style+content pairs (G2),
entangled pairs (G5), and identity-collision pairs (G6).

Usage
-----
python scripts/eval_clip_semantic_gap.py \\
    --data-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --output results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json \\
    [--device cuda] [--batch-size 32] \\
    [--model openai/clip-vit-large-patch14]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_blip_vqa import (
    CONDITION_ALIASES,
    _find_images_for_pair,
    _infer_pair_metadata,
    _iter_pair_dirs,
    _load_image_from_source,
)

DEFAULT_MODEL = "openai/clip-vit-large-patch14"
DEFAULT_CONDITIONS = ["c1", "c2", "mono", "poe", "pstar_sdipc"]
SOLO_CONDITIONS = ["c1", "c2"]   # reference solo images
JOINT_CONDITIONS = ["mono", "poe", "pstar_sdipc"]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: str, device: str) -> tuple[CLIPModel, CLIPProcessor]:
    print(f"Loading {model_id} on {device} ...")
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return model, processor


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_images(
    images: list[Image.Image],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> torch.Tensor:
    """Return L2-normalised CLIP image embeddings, shape (N, D)."""
    inputs = processor(images=images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    feats = model.get_image_features(**inputs)
    # transformers >= 4.x may return a tensor directly or a dataclass
    if not isinstance(feats, torch.Tensor):
        feats = feats.image_embeds if hasattr(feats, "image_embeds") else feats.pooler_output
    return F.normalize(feats.float(), dim=-1)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two 1-D unit vectors."""
    return float((a * b).sum().clamp(-1.0, 1.0))


# ---------------------------------------------------------------------------
# Image loading helper (wraps eval_blip_vqa source dict)
# ---------------------------------------------------------------------------

def _load_pil(source: dict, image_cache: dict) -> Image.Image | None:
    try:
        return _load_image_from_source(source, image_cache)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-pair evaluation
# ---------------------------------------------------------------------------

def evaluate_pair(
    pair_dir: Path,
    seed: int,
    cond_images: dict[str, dict[int, dict]],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Returns a list of records for this (pair, seed):
    - One record per joint condition (mono, poe, pstar_sdipc) with coverage metrics
    - One record for the mono-PoE semantic gap (keyed condition='_mono_poe_gap')
    """
    image_cache: dict = {}
    records: list[dict[str, Any]] = []

    # Load solo reference images once
    solo_imgs: dict[str, Image.Image | None] = {}
    for cond in SOLO_CONDITIONS:
        seed_map = cond_images.get(cond, {})
        source = seed_map.get(seed) or (next(iter(seed_map.values())) if seed_map else None)
        solo_imgs[cond] = _load_pil(source, image_cache) if source else None

    has_solo_a = solo_imgs.get("c1") is not None
    has_solo_b = solo_imgs.get("c2") is not None

    # Embed solos once
    solo_embeds: dict[str, torch.Tensor | None] = {"c1": None, "c2": None}
    if has_solo_a:
        solo_embeds["c1"] = embed_images([solo_imgs["c1"]], model, processor, device)[0]
    if has_solo_b:
        solo_embeds["c2"] = embed_images([solo_imgs["c2"]], model, processor, device)[0]

    # Embed all joint conditions and compute coverage
    joint_embeds: dict[str, torch.Tensor | None] = {}
    for cond in DEFAULT_CONDITIONS:
        seed_map = cond_images.get(cond, {})
        source = seed_map.get(seed)
        if source is None:
            continue
        img = _load_pil(source, image_cache)
        if img is None:
            continue
        emb = embed_images([img], model, processor, device)[0]
        joint_embeds[cond] = emb

        sim_c1 = cosine_similarity(emb, solo_embeds["c1"]) if solo_embeds["c1"] is not None else None
        sim_c2 = cosine_similarity(emb, solo_embeds["c2"]) if solo_embeds["c2"] is not None else None

        joint_coverage: float | None = None
        balance: float | None = None
        if sim_c1 is not None and sim_c2 is not None:
            joint_coverage = (sim_c1 + sim_c2) / 2.0
            balance = 1.0 - abs(sim_c1 - sim_c2)

        rec = {**meta, "seed": seed, "condition": cond,
               "sim_c1": sim_c1, "sim_c2": sim_c2,
               "joint_coverage": joint_coverage, "balance": balance}
        records.append(rec)

    # Mono-PoE semantic gap
    mono_emb = joint_embeds.get("mono")
    poe_emb = joint_embeds.get("poe")
    if mono_emb is not None and poe_emb is not None:
        sim = cosine_similarity(mono_emb, poe_emb)
        gap_rec = {**meta, "seed": seed, "condition": "_mono_poe_gap",
                   "clip_mono_poe_similarity": sim,
                   "clip_mono_poe_gap": 1.0 - sim,
                   "sim_c1": None, "sim_c2": None,
                   "joint_coverage": None, "balance": None}
        records.append(gap_rec)

    return records


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    data_dir: Path,
    device: str,
    model_id: str,
    batch_size: int,
    conditions: list[str],
) -> list[dict[str, Any]]:
    model, processor = load_model(model_id, device)

    pair_dirs = _iter_pair_dirs(data_dir)
    if not pair_dirs:
        raise SystemExit(f"No pair directories found under {data_dir}")

    print(f"Found {len(pair_dirs)} pair directories")

    all_records: list[dict[str, Any]] = []
    for i, pair_dir in enumerate(pair_dirs):
        pair_concepts, taxonomy_group_key = _infer_pair_metadata(pair_dir)
        if pair_concepts is None or len(pair_concepts) < 2:
            print(f"  Skipping {pair_dir.name}: cannot determine pair concepts")
            continue

        c1, c2 = pair_concepts[0], pair_concepts[1]
        meta = {
            "pair": f"{c1} + {c2}",
            "c1": c1,
            "c2": c2,
            "pair_slug": pair_dir.name,
            "taxonomy_group_key": taxonomy_group_key,
        }

        # Discover images across all conditions and seeds
        aliases = [alias for cond in conditions for alias in CONDITION_ALIASES.get(cond, [cond])]
        cond_images = _find_images_for_pair(pair_dir, aliases)

        # Remap alias keys back to canonical condition names
        canonical_map: dict[str, dict[int, dict]] = {}
        for cond in conditions:
            for alias in CONDITION_ALIASES.get(cond, [cond]):
                if alias in cond_images:
                    canonical_map[cond] = cond_images[alias]
                    break

        # Discover seeds present for mono (as reference seed set)
        mono_seeds = set(canonical_map.get("mono", {}).keys())
        if not mono_seeds:
            print(f"  Skipping {pair_dir.name}: no mono images found")
            continue

        for seed in sorted(mono_seeds):
            recs = evaluate_pair(pair_dir, seed, canonical_map, model, processor, device, meta)
            all_records.extend(recs)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(pair_dirs)} pairs ...")

    return all_records


# ---------------------------------------------------------------------------
# Embedding-saving variant
# ---------------------------------------------------------------------------

def evaluate_and_save_embeddings(
    data_dir: Path,
    device: str,
    model_id: str,
    batch_size: int,
    conditions: list[str],
    embeddings_path: Path,
    index_path: Path,
) -> list[dict[str, Any]]:
    """Like evaluate(), but additionally saves raw CLIP embeddings to disk.

    embeddings_path: .npy file, shape (N, D), float32, one row per image
    index_path: .json file mapping row index → {pair_slug, seed, condition, taxonomy_group_key}
    """
    model, processor = load_model(model_id, device)

    pair_dirs = _iter_pair_dirs(data_dir)
    if not pair_dirs:
        raise SystemExit(f"No pair directories found under {data_dir}")

    print(f"Found {len(pair_dirs)} pair directories")

    all_records: list[dict[str, Any]] = []
    emb_rows: list[np.ndarray] = []
    emb_index: list[dict[str, Any]] = []

    for i, pair_dir in enumerate(pair_dirs):
        pair_concepts, taxonomy_group_key = _infer_pair_metadata(pair_dir)
        if pair_concepts is None or len(pair_concepts) < 2:
            print(f"  Skipping {pair_dir.name}: cannot determine pair concepts")
            continue

        c1, c2 = pair_concepts[0], pair_concepts[1]
        meta = {
            "pair": f"{c1} + {c2}",
            "c1": c1,
            "c2": c2,
            "pair_slug": pair_dir.name,
            "taxonomy_group_key": taxonomy_group_key,
        }

        aliases = [alias for cond in conditions for alias in CONDITION_ALIASES.get(cond, [cond])]
        cond_images = _find_images_for_pair(pair_dir, aliases)

        canonical_map: dict[str, dict[int, dict]] = {}
        for cond in conditions:
            for alias in CONDITION_ALIASES.get(cond, [cond]):
                if alias in cond_images:
                    canonical_map[cond] = cond_images[alias]
                    break

        mono_seeds = set(canonical_map.get("mono", {}).keys())
        if not mono_seeds:
            print(f"  Skipping {pair_dir.name}: no mono images found")
            continue

        image_cache: dict = {}
        for seed in sorted(mono_seeds):
            # Record scalar metrics
            recs = evaluate_pair(pair_dir, seed, canonical_map, model, processor, device, meta)
            all_records.extend(recs)

            # Save raw embeddings for every non-gap condition
            for cond in conditions:
                seed_map = canonical_map.get(cond, {})
                source = seed_map.get(seed)
                if source is None:
                    continue
                try:
                    img = _load_pil(source, image_cache)
                except Exception:
                    img = None
                if img is None:
                    continue
                emb = embed_images([img], model, processor, device)[0]
                emb_rows.append(emb.cpu().numpy().astype(np.float32))
                emb_index.append({
                    "row": len(emb_rows) - 1,
                    "pair_slug": pair_dir.name,
                    "seed": seed,
                    "condition": cond,
                    "taxonomy_group_key": taxonomy_group_key,
                    "c1": c1,
                    "c2": c2,
                })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(pair_dirs)} pairs ...")

    if emb_rows:
        emb_matrix = np.stack(emb_rows, axis=0)
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(embeddings_path), emb_matrix)
        index_path.write_text(json.dumps(emb_index, indent=2))
        print(f"Saved embeddings: {emb_matrix.shape} → {embeddings_path}")
        print(f"Saved index: {len(emb_index)} entries → {index_path}")
    else:
        print("Warning: no embeddings collected.")

    return all_records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True,
                   help="Pilot root with seed_*/group*/pair/ directories.")
    p.add_argument("--output", required=True,
                   help="Output JSON path.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"CLIP model ID (default: {DEFAULT_MODEL})")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    p.add_argument("--save-embeddings", default=None,
                   help="Optional path to save raw CLIP embeddings as .npy (shape: N×D).")
    p.add_argument("--save-embeddings-index", default=None,
                   help="Optional path to save embedding row-index JSON (required if --save-embeddings is set).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.save_embeddings:
        if not args.save_embeddings_index:
            raise SystemExit("--save-embeddings-index is required when --save-embeddings is set.")
        records = evaluate_and_save_embeddings(
            data_dir=data_dir,
            device=args.device,
            model_id=args.model,
            batch_size=args.batch_size,
            conditions=args.conditions,
            embeddings_path=Path(args.save_embeddings).expanduser().resolve(),
            index_path=Path(args.save_embeddings_index).expanduser().resolve(),
        )
    else:
        records = evaluate(
            data_dir=data_dir,
            device=args.device,
            model_id=args.model,
            batch_size=args.batch_size,
            conditions=args.conditions,
        )

    output_path.write_text(json.dumps(records, indent=2))
    n_gap = sum(1 for r in records if r["condition"] == "_mono_poe_gap")
    n_cov = sum(1 for r in records if r["condition"] != "_mono_poe_gap")
    print(f"Wrote {len(records)} records to {output_path}")
    print(f"  {n_gap} mono-PoE gap records, {n_cov} coverage records")


if __name__ == "__main__":
    main()
