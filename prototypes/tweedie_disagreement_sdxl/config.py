from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


METHOD_NAME = "tweedie_disagreement"
DEFAULT_METHOD = "gradient_penalty"
DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_GUIDANCE = 7.5
DEFAULT_STEPS = 50
DEFAULT_TD_LAMBDA = 0.5
DEFAULT_TD_GAMMA = 8.0
DEFAULT_TD_ACTIVE_FRAC = 0.3
DEFAULT_CO3_BETA = 0.8
DEFAULT_CO3_ANCHOR_WEIGHT = 2.0
DEFAULT_CO3_MIX = 0.5
DEFAULT_TWO_REGION_AXIS = "x"
DEFAULT_TWO_REGION_SOFTNESS = 0.15
DEFAULT_TWO_REGION_MIX = 0.7
DEFAULT_PROTO_MASK_EMA = 0.8
DEFAULT_PROTO_MASK_BLUR = 9
DEFAULT_PROTO_MASK_MIX = 0.8
DEFAULT_PROTO_MASK_REFINE_MIX = 0.25
DEFAULT_IMAGE_SIZE = 1024

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "prototypes" / "tweedie_disagreement_sdxl"


@dataclass(frozen=True)
class PrototypeConfig:
    method: str = DEFAULT_METHOD
    model_id: str = DEFAULT_MODEL_ID
    guidance: float = DEFAULT_GUIDANCE
    steps: int = DEFAULT_STEPS
    td_lambda: float = DEFAULT_TD_LAMBDA
    td_gamma: float = DEFAULT_TD_GAMMA
    td_active_frac: float = DEFAULT_TD_ACTIVE_FRAC
    co3_beta: float = DEFAULT_CO3_BETA
    co3_anchor_weight: float = DEFAULT_CO3_ANCHOR_WEIGHT
    co3_mix: float = DEFAULT_CO3_MIX
    two_region_axis: str = DEFAULT_TWO_REGION_AXIS
    two_region_softness: float = DEFAULT_TWO_REGION_SOFTNESS
    two_region_mix: float = DEFAULT_TWO_REGION_MIX
    proto_mask_ema: float = DEFAULT_PROTO_MASK_EMA
    proto_mask_blur: int = DEFAULT_PROTO_MASK_BLUR
    proto_mask_mix: float = DEFAULT_PROTO_MASK_MIX
    proto_mask_refine_mix: float = DEFAULT_PROTO_MASK_REFINE_MIX
    image_size: int = DEFAULT_IMAGE_SIZE
    method_name: str = METHOD_NAME
