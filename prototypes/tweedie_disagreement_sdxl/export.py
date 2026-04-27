from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import METHOD_NAME


def load_existing_image(pair_dir: Path, metadata: dict[str, Any], condition: str) -> torch.Tensor | None:
    decoded_paths = dict(metadata.get("decoded_image_paths", {}) or {})
    rel = decoded_paths.get(condition)
    if not rel:
        canonical = {
            "prompt_a": "solo_a.png",
            "prompt_b": "solo_b.png",
            "monolithic": "monolithic.png",
            "poe": "poe.png",
        }.get(condition)
        if canonical and (pair_dir / canonical).exists():
            rel = canonical
    if not rel:
        return None
    img_path = pair_dir / rel
    if not img_path.exists():
        return None
    arr = np.array(Image.open(img_path).convert("RGB"), copy=True)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0)


def save_tensor_png(image_tensor: torch.Tensor, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor = image_tensor[0] if image_tensor.ndim == 4 else image_tensor
    array = tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(array).save(out_path)


def compute_image_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.detach().float().cpu()
    cand = candidate.detach().float().cpu()
    mse = float(torch.mean((ref - cand) ** 2).item())
    l1 = float(torch.mean(torch.abs(ref - cand)).item())
    cosine = float(
        torch.nn.functional.cosine_similarity(ref.flatten(start_dim=1), cand.flatten(start_dim=1), dim=1).mean().item()
    )
    return {"mse": mse, "l1": l1, "cosine": cosine}


def build_comparison_panel(images: dict[str, torch.Tensor], out_path: Path) -> None:
    labels = list(images.keys())
    pil_images: list[Image.Image] = []
    font = ImageFont.load_default()
    for label in labels:
        tensor = images[label]
        if tensor.ndim == 4:
            tensor = tensor[0]
        array = tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
        image = Image.fromarray(array)
        canvas = Image.new("RGB", (image.width, image.height + 24), color="white")
        canvas.paste(image, (0, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), label, fill="black", font=font)
        pil_images.append(canvas)

    total_width = sum(img.width for img in pil_images)
    max_height = max(img.height for img in pil_images)
    panel = Image.new("RGB", (total_width, max_height), color="white")
    offset = 0
    for image in pil_images:
        panel.paste(image, (offset, 0))
        offset += image.width
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)


def save_prototype_bundle(
    *,
    output_dir: Path,
    pair_slug: str,
    source_pair_dir: Path,
    prompt_a: str,
    prompt_b: str,
    seed: int,
    guidance: float,
    steps: int,
    td_lambda: float,
    td_gamma: float,
    td_active_frac: float,
    image_tensor: torch.Tensor,
    tracker,
    source_metadata: dict[str, Any],
    comparisons: dict[str, dict[str, float]],
    source_images: dict[str, torch.Tensor],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"{METHOD_NAME}.png"
    traj_path = output_dir / f"trajectory_flat_{METHOD_NAME}.npy"
    metrics_path = output_dir / "metrics.json"
    bundle_path = output_dir / "prototype_assets.json"
    panel_path = output_dir / "comparison_panel.png"

    save_tensor_png(image_tensor, image_path)
    np.save(traj_path, tracker.trajectories[:, 0].reshape(tracker.trajectories.shape[0], -1).numpy().astype(np.float16))

    comparison_images = {k: v for k, v in source_images.items() if v is not None}
    comparison_images[METHOD_NAME] = image_tensor.detach().cpu()
    build_comparison_panel(comparison_images, panel_path)

    metrics_payload = {
        "pair_slug": pair_slug,
        "pair": [prompt_a, prompt_b],
        "seed": int(seed),
        "guidance": float(guidance),
        "steps": int(steps),
        "td_lambda": float(td_lambda),
        "td_gamma": float(td_gamma),
        "td_active_frac": float(td_active_frac),
        "comparisons": comparisons,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    bundle_payload = {
        "method": METHOD_NAME,
        "pair_slug": pair_slug,
        "pair": [prompt_a, prompt_b],
        "seed": int(seed),
        "source_pair_dir": str(source_pair_dir),
        "source_grid_assets": str(source_pair_dir / "grid_assets.json"),
        "guidance": float(guidance),
        "steps": int(steps),
        "td_lambda": float(td_lambda),
        "td_gamma": float(td_gamma),
        "td_active_frac": float(td_active_frac),
        "prototype_outputs": {
            "image": image_path.name,
            "trajectory_flat": traj_path.name,
            "metrics": metrics_path.name,
            "comparison_panel": panel_path.name,
        },
        "source_metadata": {
            "pair_slug": source_metadata.get("pair_slug"),
            "taxonomy_group_key": source_metadata.get("taxonomy_group_key"),
            "taxonomy_group_label": source_metadata.get("taxonomy_group_label"),
            "seed": source_metadata.get("seed"),
            "decoded_image_paths": source_metadata.get("decoded_image_paths"),
        },
    }
    bundle_path.write_text(json.dumps(bundle_payload, indent=2))
