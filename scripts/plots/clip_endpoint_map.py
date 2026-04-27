"""2D CLIP embedding of decoded representative endpoint images.

Produces ``plot_clip_endpoint_map.png`` — a semantic similarity map of
endpoint images across conditions and representative pairs.  Distinct from the
latent-path MDS figures: those visualize shared-noise trajectory geometry;
this visualizes output-level semantic proximity.

Callable via ``plot_gap_analysis.py --plot clip_endpoint_map`` or directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from plots.utils import GROUP_LABEL_BY_KEY, GROUP_ORDER, save_fig
except ImportError:
    from utils import GROUP_LABEL_BY_KEY, GROUP_ORDER, save_fig


_COND_COLOR = {
    "c1": "#4E79A7",
    "c2": "#59A14F",
    "mono": "#E15759",
    "poe": "#F28E2B",
    "pstar_sdipc": "#E8A838",
    "prompt_a": "#4E79A7",
    "prompt_b": "#59A14F",
    "monolithic": "#E15759",
}
_COND_MARKER = {
    "c1": "o", "prompt_a": "o",
    "c2": "s", "prompt_b": "s",
    "mono": "^", "monolithic": "^",
    "poe": "D",
    "pstar_sdipc": "v",
}
_COND_LABEL = {
    "c1": "c1", "prompt_a": "c1",
    "c2": "c2", "prompt_b": "c2",
    "mono": "mono", "monolithic": "mono",
    "poe": "PoE",
    "pstar_sdipc": r"PoE $p^\star$",
}


def _pca_2d(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, _vh = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :2] * s[:2]).astype(np.float32)


def _load_clip(device):
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        raise ImportError(
            "transformers is required for the CLIP endpoint map. "
            "Install with: pip install transformers"
        )
    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def _embed_images(images, processor, model, device) -> np.ndarray:
    import torch
    with torch.no_grad():
        batch = processor(images=images, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        feats = model.get_image_features(**batch)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return feats.cpu().numpy().astype(np.float32)


def _discover_endpoint_images(
    data_dir: Path,
    conditions: list[str],
    rep_pairs_only: bool,
) -> tuple[list[dict], list[Any]]:
    """Walk *data_dir* for decoded endpoint PNGs.

    Returns a list of metadata dicts and the corresponding PIL Images.
    """
    from PIL import Image

    # Attempt to import pair-discovery helpers from the eval scripts.
    try:
        from scripts.eval_blip_vqa import (
            _find_images_for_pair,
            _infer_pair_metadata,
            _iter_pair_dirs,
            _load_image_from_source,
        )
    except ImportError:
        try:
            from eval_blip_vqa import (
                _find_images_for_pair,
                _infer_pair_metadata,
                _iter_pair_dirs,
                _load_image_from_source,
            )
        except ImportError:
            raise ImportError(
                "eval_blip_vqa helpers not found. "
                "Ensure scripts/ is on sys.path or run from the repo root."
            )

    # Build canonical representative pair slugs for filtering.
    rep_slugs: set[str] | None = None
    if rep_pairs_only:
        try:
            from scripts.taxonomy_manifest import TAXONOMY_GROUPS
        except ImportError:
            from taxonomy_manifest import TAXONOMY_GROUPS
        rep_slugs = set()
        for grp in TAXONOMY_GROUPS:
            a, b = grp.get("representative_pair", ("", ""))
            if a and b:
                slug = f"{a.replace(' ', '_')}__x__{b.replace(' ', '_')}"
                rep_slugs.add(slug)

    # Normalise condition names to the aliases used in image filenames.
    _ALIAS = {
        "prompt_a": "c1", "prompt_b": "c2",
        "monolithic": "mono", "poe": "poe", "pstar_sdipc": "pstar_sdipc",
        "c1": "c1", "c2": "c2", "mono": "mono",
    }
    aliases = [_ALIAS.get(c, c) for c in conditions]

    rows: list[dict] = []
    images: list[Any] = []
    image_cache: dict[Path, Any] = {}

    for pair_dir in _iter_pair_dirs(data_dir):
        if rep_slugs is not None and pair_dir.name not in rep_slugs:
            continue
        pair_concepts, taxonomy_group_key = _infer_pair_metadata(pair_dir)
        if not pair_concepts or len(pair_concepts) < 2:
            continue
        cond_map = _find_images_for_pair(pair_dir, aliases)
        for cond, alias in zip(conditions, aliases):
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


def render_clip_endpoint_map(
    data_dir: Path,
    out_path: Path,
    conditions: list[str] | None = None,
    rep_pairs_only: bool = True,
    max_points: int = 400,
    device_str: str = "",
) -> None:
    """Embed decoded endpoint images with CLIP and plot a 2D PCA semantic map.

    Parameters
    ----------
    data_dir:
        Pilot root or analysis bundle root containing pair image directories.
    out_path:
        Destination PNG path.
    conditions:
        Endpoint conditions to include.  Defaults to the four main conditions.
    rep_pairs_only:
        When True (default) restrict to the canonical representative pair per
        taxonomy group (6 pairs total).  Set to False to include all pairs.
    max_points:
        Cap plotted points for readability.
    device_str:
        Torch device override.  Defaults to CUDA when available.
    """
    import torch

    if conditions is None:
        conditions = ["prompt_a", "prompt_b", "monolithic", "poe"]

    rows, images = _discover_endpoint_images(data_dir, conditions, rep_pairs_only)
    if not rows:
        raise SystemExit(f"No endpoint images found under {data_dir}")

    if max_points and len(rows) > max_points:
        idx = np.linspace(0, len(rows) - 1, max_points, dtype=int)
        rows = [rows[i] for i in idx]
        images = [images[i] for i in idx]

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    processor, model = _load_clip(device)
    embeddings = _embed_images(images, processor, model, device)
    coords = _pca_2d(embeddings)

    import pandas as pd
    df = pd.DataFrame(rows)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    plotted_conditions = []
    for cond in conditions:
        sub = df[df["condition"] == cond]
        if sub.empty:
            continue
        ax.scatter(
            sub["x"],
            sub["y"],
            label=_COND_LABEL.get(cond, cond),
            s=52,
            alpha=0.80,
            c=_COND_COLOR.get(cond, "#666666"),
            marker=_COND_MARKER.get(cond, "o"),
            edgecolors="white",
            linewidths=0.6,
        )
        plotted_conditions.append(cond)

    # Annotate points with group short labels if rep_pairs_only
    if rep_pairs_only:
        for _, row in df[df["condition"] == plotted_conditions[0]].iterrows() if plotted_conditions else []:
            ax.annotate(
                row["taxonomy_group_label"],
                (row["x"], row["y"]),
                fontsize=6.5,
                alpha=0.6,
                ha="center",
                va="bottom",
                xytext=(0, 4),
                textcoords="offset points",
            )

    ax.set_title(
        "CLIP endpoint semantic map\n"
        "(2D PCA of CLIP ViT-B/32 embeddings — semantic similarity, not latent-path geometry)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("PC 1", fontsize=9)
    ax.set_ylabel("PC 2", fontsize=9)
    ax.grid(alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Condition", fontsize=9, title_fontsize=9.5, frameon=False)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_fig(fig, out_path)

    for img in images:
        try:
            img.close()
        except Exception:
            pass
