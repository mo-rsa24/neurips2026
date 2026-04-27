from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2))


def save_array(path: Path, array: np.ndarray) -> None:
    ensure_dir(path.parent)
    np.save(path, array)


def save_tensor_png(image_tensor, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    tensor = image_tensor[0] if image_tensor.ndim == 4 else image_tensor
    array = tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(array).save(out_path)
