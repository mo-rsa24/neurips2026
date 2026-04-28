"""Configuration dataclasses for the spatial-interaction SDXL prototype.

All entry-point CLIs accept a small set of overrides; the dataclasses below
fix the canonical defaults. Defaults are tuned for SDXL on a single A100 with
the existing 5-seed pilot.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_DTYPE = "fp16"
DEFAULT_GUIDANCE = 7.5
DEFAULT_NUM_INFERENCE_STEPS = 50
DEFAULT_HEIGHT = 1024
DEFAULT_WIDTH = 1024


def _default_pilot_dir() -> Path:
    env = os.environ.get("PILOT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    canonical = Path("/datasets/mmolefe/neurips2026/pilot_5seeds")
    if canonical.exists():
        return canonical
    fallback = Path("/home/molefe/PhD/neurips2026/debug_runs/run_taxonomy_smoke")
    return fallback.resolve()


def _default_output_root() -> Path:
    env = os.environ.get("SPATIAL_INTERACTION_OUT")
    if env:
        return Path(env).expanduser().resolve()
    return Path("/home/molefe/PhD/neurips2026/experiments/prototypes/spatial_interaction_sdxl").resolve()


@dataclass
class Paths:
    """Canonical input/output paths for the prototype."""

    pilot_dir: Path = field(default_factory=_default_pilot_dir)
    output_root: Path = field(default_factory=_default_output_root)
    synthesizer_checkpoint: Path = field(
        default_factory=lambda: _default_output_root() / "synthesizer" / "residual_mlp" / "best.pt"
    )

    def metrics_dir(self, run_name: str) -> Path:
        return self.output_root / run_name / "metrics"

    def figures_dir(self, run_name: str) -> Path:
        return self.output_root / run_name / "figures"

    def pairs_dir(self, run_name: str) -> Path:
        return self.output_root / run_name / "pairs"


@dataclass
class SynthConfig:
    """Defaults for the embedding synthesizer pipeline."""

    arch: str = "residual_mlp"  # one of: residual_mlp, gated_attn, linear
    seq_dim: int = 2048           # CLIP-L (768) + OpenCLIP-G (1280) concat
    pooled_dim: int = 1280
    seq_len: int = 77
    hidden_dim: int = 1024
    num_layers: int = 3
    dropout: float = 0.0

    # Training
    n_train_pairs: int = 60_000
    n_val_pairs: int = 5_000
    n_taxonomy_oversample: int = 5_000
    n_supercategory_oversample: int = 5_000
    batch_size: int = 64
    num_steps: int = 100_000
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 1_000
    cosine_loss_weight: float = 1.0
    mse_loss_weight: float = 1.0
    pooled_loss_weight: float = 1.0
    seq_loss_weight: float = 1.0
    log_interval: int = 250
    val_interval: int = 1_000
    val_batches: int = 32
    seed: int = 0

    # Joint template
    joint_template: str = "{a} and {b}"
    held_out_template: str = "{a} next to {b}"


@dataclass
class ADPoEConfig:
    """Defaults for the Attention-Disjointness PoE sampler."""

    inner_steps: int = 2
    inner_lr: float = 5.0
    overlap_loss: str = "iou_soft"  # iou_soft, js, mass
    coverage_weight: float = 0.05
    anchor_weight: float = 1.0  # multiplied by sigma_t inside the loss
    anchor_schedule: str = "sigma_t"
    skip_threshold: float = 0.0  # if overlap below this, skip the inner loop
    active_t_lo_frac: float = 0.6
    active_t_hi_frac: float = 0.9
    attn_resolution: int = 16
    layers: Tuple[str, ...] = ("down", "mid", "up")
    cross_only_grad: bool = True


@dataclass
class DiagConfig:
    """Defaults for diagnostics (D1-D4)."""

    n_t_snapshots: int = 5
    snapshot_window_around_onset: int = 5  # +/- this many steps around onset
    encoder_modes: Tuple[str, ...] = ("pooled", "seq_mean", "seq_frob")
    overlap_metrics: Tuple[str, ...] = ("iou_soft", "js", "mass")
    capacity_grid: Tuple[str, ...] = ("linear", "residual_mlp", "gated_attn")


@dataclass
class RunConfig:
    """Top-level run configuration container."""

    model_id: str = DEFAULT_MODEL_ID
    dtype: str = DEFAULT_DTYPE
    height: int = DEFAULT_HEIGHT
    width: int = DEFAULT_WIDTH
    guidance: float = DEFAULT_GUIDANCE
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS
    paths: Paths = field(default_factory=Paths)
    synth: SynthConfig = field(default_factory=SynthConfig)
    adpoe: ADPoEConfig = field(default_factory=ADPoEConfig)
    diag: DiagConfig = field(default_factory=DiagConfig)


def joint_prompt(prompt_a: str, prompt_b: str, template: str = "{a} and {b}") -> str:
    """Format a joint prompt from two singleton prompts using a template."""
    return template.format(a=prompt_a, b=prompt_b)
