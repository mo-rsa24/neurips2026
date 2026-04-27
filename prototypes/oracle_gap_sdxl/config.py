from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_METHOD_NAME = "oracle_gap"
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 7.5
DEFAULT_IMAGE_SIZE = 1024
DEFAULT_ORACLE_THRESHOLD = 5.0
DEFAULT_JOINT_PROMPT_STYLE = "naive"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "prototypes" / "oracle_gap_sdxl"


@dataclass(frozen=True)
class PrototypeConfig:
    method_name: str = DEFAULT_METHOD_NAME
    model_id: str = DEFAULT_MODEL_ID
    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE
    image_size: int = DEFAULT_IMAGE_SIZE
    oracle_threshold: float = DEFAULT_ORACLE_THRESHOLD
    joint_prompt_style: str = DEFAULT_JOINT_PROMPT_STYLE
