#!/usr/bin/env python3
"""Project decoded endpoint images into CLIP embedding space and plot them in 2D."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

try:
    from eval_blip_vqa import _find_images_for_pair, _infer_pair_metadata, _iter_pair_dirs, _load_image_from_source
except ImportError:
    from scripts.eval_blip_vqa import _find_images_for_pair, _infer_pair_metadata, _iter_pair_dirs, _load_image_from_source

try:
    from taxonomy_manifest import GROUP_COLOR_BY_KEY, GROUP_LABEL_BY_KEY
except ImportError:
    from scripts.taxonomy_manifest import GROUP_COLOR_BY_KEY, GROUP_LABEL_BY_KEY


CONDITION_ALIASES = {
    "prompt_a": "c1",
    "prompt_b": "c2",
    "monolithic": "mono",
    "poe": "poe",
    "pstar_sdipc": "pstar_sdipc",
}
CONDITION_COLORS = {
    "prompt_a": "#4E79A7",
    "prompt_b": "#59A14F",
    "monolithic": "#E15759",
    "poe": "#F28E2B",
    "pstar_sdipc": "#E8A838",
}
CONDITION_MARKERS = {
    "prompt_a": "o",
    "prompt_b": "s",
    "monolithic": "^",
    "poe": "D",
    "pstar_sdipc": "v",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a 2D CLIP endpoint semantic map from decoded endpoint images.")
    parser.add_argument("--data-dir", required=True, help="Pilot root or analysis bundle root containing pair images.")
    parser.add_argument("--output", required=True, help="Output PNG path.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["prompt_a", "prompt_b", "monolithic", "poe", "pstar_sdipc"],
        help="Endpoint conditions to include.",
    )
    parser.add_argument("--device", default="", help="Torch device override. Defaults to cuda when available.")
    parser.add_argument("--max-points", type=int, default=400, help="Optional cap on plotted points for readability.")
    return parser.parse_args()


def _pca_2d(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, _vh = np.linalg.svd(matrix, full_matrices=False)
    coords = u[:, :2] * s[:2]
    return coords.astype(np.float32)


def _load_clip(device: torch.device):
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


@torch.no_grad()
def _embed_images(images: list[Image.Image], processor, model, device: torch.device) -> np.ndarray:
    batch = processor(images=images, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    feats = model.get_image_features(**batch)
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return feats.detach().cpu().numpy().astype(np.float32)


def _collect_rows(data_dir: Path, conditions: list[str]) -> tuple[list[dict], list[Image.Image]]:
    rows: list[dict] = []
    images: list[Image.Image] = []
    image_cache: dict[Path, Image.Image] = {}
    try:
        pair_dirs = _iter_pair_dirs(data_dir)
    except Exception as exc:
        raise SystemExit(f"Could not discover pair directories under {data_dir}: {exc}") from exc

    for pair_dir in pair_dirs:
        pair_concepts, taxonomy_group_key = _infer_pair_metadata(pair_dir)
        if pair_concepts is None or len(pair_concepts) < 2:
            continue
        cond_map = _find_images_for_pair(pair_dir, [CONDITION_ALIASES.get(cond, cond) for cond in conditions])
        for cond in conditions:
            alias = CONDITION_ALIASES.get(cond, cond)
            for seed, source in sorted(cond_map.get(alias, {}).items()):
                rows.append(
                    {
                        "pair_slug": pair_dir.name,
                        "seed": int(seed),
                        "condition": cond,
                        "taxonomy_group_key": taxonomy_group_key,
                        "taxonomy_group_label": GROUP_LABEL_BY_KEY.get(taxonomy_group_key, taxonomy_group_key),
                    }
                )
                images.append(_load_image_from_source(source, image_cache))
    return rows, images


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows, images = _collect_rows(data_dir, args.conditions)
    if not rows:
        raise SystemExit(f"No endpoint images found under {data_dir}")

    if args.max_points and len(rows) > args.max_points:
        idx = np.linspace(0, len(rows) - 1, args.max_points, dtype=int)
        rows = [rows[i] for i in idx]
        images = [images[i] for i in idx]

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    processor, model = _load_clip(device)
    embeddings = _embed_images(images, processor, model, device)
    coords = _pca_2d(embeddings)

    df = pd.DataFrame(rows)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    for cond in args.conditions:
        sub = df[df["condition"] == cond]
        if sub.empty:
            continue
        ax.scatter(
            sub["x"],
            sub["y"],
            label=cond,
            s=42,
            alpha=0.78,
            c=CONDITION_COLORS.get(cond, "#666666"),
            marker=CONDITION_MARKERS.get(cond, "o"),
            edgecolors="white",
            linewidths=0.6,
        )

    ax.set_title("CLIP endpoint semantic map", fontsize=12, fontweight="bold")
    ax.set_xlabel("PC 1", fontsize=10)
    ax.set_ylabel("PC 2", fontsize=10)
    ax.grid(alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Condition", fontsize=9, title_fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    for image in images:
        image.close()


if __name__ == "__main__":
    main()
