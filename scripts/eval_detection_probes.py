#!/usr/bin/env python3
"""
OWL-ViT open-vocabulary detection scorer for concept presence.

For each (pair, seed, condition) image, runs OWL-ViT with text queries for
c1 and c2 independently and records the max detection confidence score (0–1)
over all bounding-box proposals.  This gives a spatially grounded presence
signal that is independent of VLM holistic reasoning.

Output: {out_dir}/detection_scores.json

Schema
------
{
  "scorer": "owlvit",
  "model_id": "google/owlvit-base-patch32",
  "records": [
    {
      "pair_slug": str,
      "taxonomy_group_key": str,
      "pair_type": str,
      "pair": str,
      "c1": str,
      "c2": str,
      "seed": int,
      "condition": str,
      "c1_score": float,      # max detection conf for c1 (0 if none detected)
      "c2_score": float,
      "c1_box": [x0,y0,x1,y1] | null,   # box for highest-conf c1 detection
      "c2_box": [x0,y0,x1,y1] | null,
      "is_style_concept": bool           # True for G2 style factors (c2 only)
    }
  ]
}

Note: G2 style concepts (e.g. "oil painting style") are not spatially localizable.
      c2_score for G2 pairs is set to null and is_style_concept=True.
      c1 (the content subject) is still detected normally.

Usage
-----
python scripts/eval_detection_probes.py \\
    --data-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --seeds 2 \\
    --conditions mono poe \\
    --representative-pairs-only \\
    --out /datasets/mmolefe/neurips2026/pilot_5seeds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_joint_probes import pair_type_for_group
from taxonomy_manifest import REPRESENTATIVE_PAIR_SLUGS

# Flat-file condition → stem mapping (same as eval_vlm_probes.py)
_FLAT_CONDITION_STEMS = {
    "mono": ["monolithic", "mono"],
    "poe":  ["poe"],
    "c1":   ["solo_a", "c1"],
    "c2":   ["solo_b", "c2"],
    "pstar_sdipc": ["pstar_sdipc"],
}

DEFAULT_MODEL_ID = "google/owlvit-base-patch32"

# G2 c2 concepts are styles, not localizable objects.
_STYLE_KEYWORDS = {
    "style", "painting", "watercolour", "watercolor", "sketch",
    "claymation", "pencil", "mosaic", "charcoal", "pixel art",
    "stained glass", "drawing",
}


def _is_style_concept(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in _STYLE_KEYWORDS)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: str, device: str):
    from transformers import OwlViTProcessor, OwlViTForObjectDetection
    print(f"Loading {model_id} ...")
    processor = OwlViTProcessor.from_pretrained(model_id)
    model = OwlViTForObjectDetection.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return model, processor


# ---------------------------------------------------------------------------
# Detection scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def detect_concept(
    model,
    processor,
    image: Image.Image,
    query: str,
    device: str,
    score_threshold: float = 0.0,
) -> tuple[float, list[float] | None]:
    """Return (max_score, box_xyxy) for `query` in `image`.

    max_score is the highest objectness score across all detected boxes for
    the given text query.  box_xyxy is the corresponding [x0,y0,x1,y1] in
    pixel coordinates, or None if no box exceeds score_threshold.
    """
    inputs = processor(text=[[query]], images=image, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)

    # Post-process: logits_per_image shape (1, num_patches, num_queries)
    # We asked for 1 query, so squeeze to (num_patches,)
    target_sizes = torch.tensor([[image.height, image.width]], device=device)
    results = processor.post_process_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=score_threshold,
    )[0]

    scores = results["scores"]  # 1-D tensor
    boxes  = results["boxes"]   # (N, 4) tensor, xyxy pixel coords

    if scores.numel() == 0:
        return 0.0, None

    best_idx = int(scores.argmax().item())
    best_score = float(scores[best_idx].item())
    best_box = boxes[best_idx].tolist()  # [x0, y0, x1, y1]
    return best_score, [round(v, 1) for v in best_box]


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    data_dir: Path,
    conditions: list[str],
    device: str,
    model_id: str,
    pairs_filter: list[str] | None,
    rep_pairs_only: bool,
    seeds_filter: list[int] | None,
    score_threshold: float,
) -> list[dict]:
    from taxonomy_manifest import (
        get_pair_taxonomy_from_slug,
        REPRESENTATIVE_PAIR_SLUGS,
        GROUP_SPECS,
        qualitative_pair_slug,
    )
    _rep_slug_set = set(REPRESENTATIVE_PAIR_SLUGS)
    for _spec in GROUP_SPECS:
        _rep_slug_set.add(qualitative_pair_slug(*_spec["representative_pair"]))

    seed_roots = sorted(
        p for p in data_dir.iterdir()
        if p.is_dir() and p.name.startswith("seed_")
    )
    if not seed_roots:
        sys.exit(f"No seed_N/ directories found under {data_dir}")

    model, processor = load_model(model_id, device)

    records: list[dict] = []
    total = 0

    for seed_root in seed_roots:
        try:
            seed = int(seed_root.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if seeds_filter and seed not in seeds_filter:
            continue

        for group_dir in sorted(p for p in seed_root.iterdir() if p.is_dir()):
            if not group_dir.name.startswith("group"):
                continue
            taxonomy_group_key = group_dir.name

            for pair_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
                slug = pair_dir.name
                if pairs_filter and slug not in pairs_filter:
                    continue
                if rep_pairs_only and slug not in _rep_slug_set:
                    continue

                tax = get_pair_taxonomy_from_slug(slug)
                if tax is None:
                    continue
                c1 = tax["prompt_a"]
                c2 = tax["prompt_b"]
                pair_type = pair_type_for_group(taxonomy_group_key)
                c2_is_style = _is_style_concept(c2)

                for cond in conditions:
                    stems = _FLAT_CONDITION_STEMS.get(cond, [cond])
                    img_path = None
                    for stem in stems:
                        candidate = pair_dir / f"{stem}.png"
                        if candidate.exists():
                            img_path = candidate
                            break
                    if img_path is None:
                        continue

                    img = Image.open(img_path).convert("RGB")

                    c1_score, c1_box = detect_concept(
                        model, processor, img, c1, device, score_threshold
                    )
                    if c2_is_style:
                        c2_score, c2_box = None, None
                    else:
                        c2_score, c2_box = detect_concept(
                            model, processor, img, c2, device, score_threshold
                        )
                    img.close()

                    records.append({
                        "pair": f"{c1} + {c2}",
                        "pair_slug": slug,
                        "taxonomy_group_key": taxonomy_group_key,
                        "pair_type": pair_type,
                        "c1": c1,
                        "c2": c2,
                        "seed": seed,
                        "condition": cond,
                        "c1_score": round(c1_score, 6),
                        "c2_score": round(c2_score, 6) if c2_score is not None else None,
                        "c1_box": c1_box,
                        "c2_box": c2_box,
                        "is_style_concept": c2_is_style,
                    })
                    total += 1
                    if total % 20 == 0:
                        print(f"  [{total}] scored {slug} seed={seed} cond={cond}")

    return records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OWL-ViT detection scorer for concept presence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--data-dir", required=True,
                   help="Pilot run root containing seed_N/<group>/<slug>/ directories.")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help=f"HuggingFace OWL-ViT model ID (default: {DEFAULT_MODEL_ID}).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conditions", nargs="+", default=["mono", "poe"])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--pairs", nargs="+", default=None)
    p.add_argument("--representative-pairs-only", action="store_true")
    p.add_argument("--score-threshold", type=float, default=0.0,
                   help="Min detection score to record a box (default: 0.0 — keep all).")
    p.add_argument("--out", default=None,
                   help="Output directory (default: --data-dir). Writes detection_scores.json.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out) if args.out else data_dir
    out_path = out_dir / "detection_scores.json"

    records = evaluate(
        data_dir=data_dir,
        conditions=args.conditions,
        device=args.device,
        model_id=args.model_id,
        pairs_filter=args.pairs,
        rep_pairs_only=args.representative_pairs_only,
        seeds_filter=args.seeds,
        score_threshold=args.score_threshold,
    )

    payload = {
        "scorer": "owlvit",
        "model_id": args.model_id,
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(records)} detection records to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
