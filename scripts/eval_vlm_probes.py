#!/usr/bin/env python3
"""
LLaVA-1.6 (or InternVL2) replacement for BLIP-VQA probe evaluation.

Runs the same pair-type-aware probe questions as eval_joint_probes.py but
uses a local instruction-following VLM as the scoring backbone.  Confidence
is extracted via softmax over the "yes" / "no" first-token logits — identical
in spirit to the BLIP-VQA approach, giving a calibrated 0–1 float per probe.

Output: {out_dir}/vlm_probe_scores.json
  Same schema as joint_probe_scores.json so all existing plot code works
  unchanged.  Extra header fields:
    "scorer"   : "vlm"
    "model_id" : <hf model id>

Usage
-----
python scripts/eval_vlm_probes.py \\
    --data-dir /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --model-id llava-hf/llava-v1.6-mistral-7b-hf \\
    --seeds 2 \\
    --conditions mono poe \\
    --representative-pairs-only \\
    --out /datasets/mmolefe/neurips2026/pilot_5seeds \\
    --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_blip_vqa import DEFAULT_CONDITIONS, _load_image_from_source

# ---------------------------------------------------------------------------
# Flat-file image discovery for seed_N/group/slug/monolithic.png layout
# ---------------------------------------------------------------------------

# Maps eval condition names to the flat PNG filename stems used on disk.
_FLAT_CONDITION_STEMS = {
    "mono": ["monolithic", "mono"],
    "poe":  ["poe"],
    "c1":   ["solo_a", "c1"],
    "c2":   ["solo_b", "c2"],
    "pstar_sdipc": ["pstar_sdipc"],
}


def _iter_flat_seed_tasks(
    data_dir: Path,
    conditions: list[str],
    seeds_filter: list[int] | None,
    pairs_filter: list[str] | None,
    rep_pairs_only: bool,
) -> list[dict]:
    """Walk seed_N/group/slug/ directories and return image task dicts.

    Each task: {"source": {"kind":"path","path":Path}, "meta": dict, "probes": list}

    This handles the layout where each seed has its own directory tree and
    images are flat files (monolithic.png, poe.png, solo_a.png, solo_b.png)
    rather than seed-encoded filenames.
    """
    from taxonomy_manifest import (
        REPRESENTATIVE_PAIR_SLUGS,
        GROUP_SPECS,
        qualitative_pair_slug,
        get_pair_taxonomy_from_slug,
    )
    from eval_joint_probes import pair_type_for_group, _probe_spec

    # Build a set covering both slug formats (pair_slug and qualitative_pair_slug)
    _rep_slug_set = set(REPRESENTATIVE_PAIR_SLUGS)
    for _spec in GROUP_SPECS:
        _rep_slug_set.add(qualitative_pair_slug(*_spec["representative_pair"]))

    seed_roots = sorted(
        p for p in data_dir.iterdir()
        if p.is_dir() and p.name.startswith("seed_")
    )
    if not seed_roots:
        return []

    tasks: list[dict] = []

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

                # Resolve pair concepts from taxonomy manifest
                tax = get_pair_taxonomy_from_slug(slug)
                if tax is None:
                    continue
                c1 = tax["prompt_a"]
                c2 = tax["prompt_b"]
                pair_type = pair_type_for_group(taxonomy_group_key)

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

                    meta = {
                        "pair": f"{c1} + {c2}",
                        "c1": c1,
                        "c2": c2,
                        "pair_slug": slug,
                        "taxonomy_group_key": taxonomy_group_key,
                        "pair_type": pair_type,
                        "seed": seed,
                        "condition": cond,
                    }
                    probes = _probe_spec(meta)
                    tasks.append({
                        "source": {"kind": "path", "path": img_path},
                        "meta": meta,
                        "probes": probes,
                    })

    return tasks
from eval_joint_probes import (
    PAIR_TYPE_BY_GROUP,
    SEMANTIC_PASS_THRESHOLD,
    HIGH_CONFIDENCE_PASS_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    SEMANTIC_DRIFT_GATE_THRESHOLD,
    pair_type_for_group,
    _probe_spec,
    _aggregate_scores,
    summarize_pairs,
    enrich_records,
)
# ---------------------------------------------------------------------------
# Supported model families
# ---------------------------------------------------------------------------

LLAVA_MODELS = {
    "llava-hf/llava-v1.6-mistral-7b-hf",
    "llava-hf/llava-v1.6-vicuna-7b-hf",
    "llava-hf/llava-v1.6-vicuna-13b-hf",
}

INTERNVL_MODELS = {
    "OpenGVLab/InternVL2-8B",
    "OpenGVLab/InternVL2-4B",
    "OpenGVLab/InternVL2-2B",
}

DEFAULT_MODEL_ID = "llava-hf/llava-v1.6-mistral-7b-hf"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _is_llava(model_id: str) -> bool:
    return any(m in model_id for m in ["llava", "LLaVA"])


def _is_internvl(model_id: str) -> bool:
    return "InternVL" in model_id or "internvl" in model_id.lower()


def load_model(model_id: str, device: str):
    """Load VLM model + processor/tokenizer.  Returns (model, processor, family)."""
    print(f"Loading {model_id} ...")

    if _is_llava(model_id):
        from transformers import (
            LlavaNextProcessor, LlavaNextForConditionalGeneration,
            LlavaNextImageProcessor, AutoTokenizer,
        )
        # LlavaNextProcessor.from_pretrained fails on newer transformers when
        # preprocessor_config.json lacks image_processor_type.  Build manually.
        try:
            processor = LlavaNextProcessor.from_pretrained(model_id)
        except ValueError:
            # Newer transformers can't auto-detect the image processor when
            # preprocessor_config.json lacks image_processor_type.  Build manually.
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            image_processor = LlavaNextImageProcessor.from_pretrained(model_id)
            processor = LlavaNextProcessor(image_processor=image_processor, tokenizer=tokenizer)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto" if device == "cuda" else None,
        )
        if device != "cuda":
            model.to(device)
        model.eval()
        return model, processor, "llava"

    if _is_internvl(model_id):
        from transformers import AutoTokenizer, AutoModel
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto" if device == "cuda" else None,
        )
        if device != "cuda":
            model.to(device)
        model.eval()
        return model, tokenizer, "internvl"

    raise ValueError(
        f"Unknown model family for '{model_id}'. "
        "Use a llava-hf/* or OpenGVLab/InternVL2-* model."
    )


# ---------------------------------------------------------------------------
# Confidence extraction: P("yes") from first-token logits
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_yes_no_llava(
    model,
    processor,
    image: Image.Image,
    question: str,
    device: str,
) -> float:
    """Return P("yes") for a single (image, question) pair via LLaVA-1.6."""
    # LLaVA-1.6 chat template
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model(**inputs)
    # logits shape: (1, seq_len, vocab_size) — take the last position
    logits = outputs.logits[0, -1, :]  # (vocab_size,)

    tok = processor.tokenizer
    yes_ids = tok.encode("yes", add_special_tokens=False)
    no_ids  = tok.encode("no",  add_special_tokens=False)
    yes_id = yes_ids[0] if yes_ids else tok.convert_tokens_to_ids("yes")
    no_id  = no_ids[0]  if no_ids  else tok.convert_tokens_to_ids("no")

    selected = logits[[yes_id, no_id]].float()
    probs = torch.softmax(selected, dim=0)
    return float(probs[0].item())  # P("yes")


@torch.no_grad()
def _score_yes_no_internvl(
    model,
    tokenizer,
    image: Image.Image,
    question: str,
    device: str,
) -> float:
    """Return P("yes") for a single (image, question) pair via InternVL2."""
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    transform = T.Compose([
        T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    pixel_values = transform(image.convert("RGB")).unsqueeze(0).to(
        dtype=torch.bfloat16, device=model.device
    )

    # InternVL2 generate with return_dict_in_generate to get scores
    generation_config = dict(
        max_new_tokens=1,
        return_dict_in_generate=True,
        output_scores=True,
    )
    prompt = f"<image>\n{question}"
    response = model.chat(
        tokenizer,
        pixel_values,
        prompt,
        generation_config,
        history=None,
        return_history=False,
    )
    # response is a string when return_dict_in_generate not threaded through chat()
    # Fall back: generate directly for logit access
    input_ids = tokenizer(
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        return_tensors="pt",
    ).input_ids.to(model.device)

    outputs = model.language_model(
        input_ids=input_ids,
        pixel_values=pixel_values,
    )
    logits = outputs.logits[0, -1, :].float()

    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id  = tokenizer.convert_tokens_to_ids("no")
    selected = logits[[yes_id, no_id]]
    probs = torch.softmax(selected, dim=0)
    return float(probs[0].item())


def score_one(model, processor, family: str, image: Image.Image, question: str, device: str) -> float:
    """Dispatch to the correct family scorer."""
    if family == "llava":
        return _score_yes_no_llava(model, processor, image, question, device)
    if family == "internvl":
        return _score_yes_no_internvl(model, processor, image, question, device)
    raise ValueError(f"Unknown VLM family: {family}")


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
) -> tuple[list[dict], list[dict]]:
    image_tasks = _iter_flat_seed_tasks(
        data_dir=data_dir,
        conditions=conditions,
        seeds_filter=seeds_filter,
        pairs_filter=pairs_filter,
        rep_pairs_only=rep_pairs_only,
    )

    if not image_tasks:
        sys.exit(
            f"No matching image tasks found under {data_dir}.\n"
            "Check that seed_N/group*/slug/monolithic.png (or poe.png) exist."
        )

    model, processor, family = load_model(model_id, device)

    total_probes = sum(len(t["probes"]) for t in image_tasks)
    print(f"Found {len(image_tasks)} image tasks, {total_probes} probe questions")

    probe_records: list[dict] = []
    image_cache: dict = {}
    done = 0

    for task in image_tasks:
        img = _load_image_from_source(task["source"], image_cache)
        for probe in task["probes"]:
            score = score_one(model, processor, family, img, probe["question"], device)
            probe_records.append({
                **task["meta"],
                "probe": probe["probe"],
                "question": probe["question"],
                "probe_positive": probe["positive"],
                "probe_component": probe["component"],
                "score": round(float(score), 6),
            })
            done += 1
            if done % 50 == 0:
                print(f"  [{done}/{total_probes}] ...")
        img.close()

    for img in image_cache.values():
        img.close()

    # Aggregate to image-level scores
    image_scores: list[dict] = []
    grouped: dict[tuple, list[dict]] = {}
    for row in probe_records:
        key = (row["pair_slug"], row["seed"], row["condition"])
        grouped.setdefault(key, []).append(row)

    for rows in grouped.values():
        base = {k: rows[0][k] for k in (
            "pair", "c1", "c2", "pair_slug", "taxonomy_group_key", "pair_type", "seed", "condition"
        )}
        image_scores.append({**base, **_aggregate_scores(base, rows)})

    return probe_records, image_scores


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLaVA-1.6 / InternVL2 drop-in replacement for BLIP-VQA probe eval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--data-dir", required=True,
                   help="Pilot run root containing seed_N/<group>/<slug>/ directories.")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help=f"HuggingFace model ID (default: {DEFAULT_MODEL_ID}).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conditions", nargs="+", default=["mono", "poe"],
                   help="Conditions to evaluate (default: mono poe).")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Seeds to evaluate (default: all found).")
    p.add_argument("--pairs", nargs="+", default=None,
                   help="Restrict to specific pair slugs.")
    p.add_argument("--representative-pairs-only", action="store_true",
                   help="Only score the 6 representative pairs (one per group).")
    p.add_argument("--out", default=None,
                   help="Output directory (default: --data-dir). Writes vlm_probe_scores.json.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out) if args.out else data_dir
    out_path = out_dir / "vlm_probe_scores.json"

    probe_records, image_scores = evaluate(
        data_dir=data_dir,
        conditions=args.conditions,
        device=args.device,
        model_id=args.model_id,
        pairs_filter=args.pairs,
        rep_pairs_only=args.representative_pairs_only,
        seeds_filter=args.seeds,
    )

    probe_records = enrich_records(probe_records)
    image_scores = enrich_records(image_scores)

    payload = {
        "scorer": "vlm",
        "model_id": args.model_id,
        "version": 1,
        "semantic_pass_threshold": SEMANTIC_PASS_THRESHOLD,
        "high_confidence_pass_threshold": HIGH_CONFIDENCE_PASS_THRESHOLD,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "semantic_drift_gate_threshold": SEMANTIC_DRIFT_GATE_THRESHOLD,
        "probe_records": probe_records,
        "image_scores": image_scores,
        "pair_summaries": enrich_records(summarize_pairs(image_scores)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(probe_records)} probe records and {len(image_scores)} image scores to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
