"""Synthesizer training-curve visualization.

Reads ``synthesizer/<arch>/training_log.json`` and plots train + val
``loss``, ``seq_cos``, ``pool_cos`` over training steps. The validation
set is the held-out G6 canonical pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from prototypes.spatial_interaction_sdxl.diagnostics.shared import read_json
from prototypes.spatial_interaction_sdxl.figures._common import save_fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesizer training curves")
    parser.add_argument("--training-log", required=True, help="synthesizer/<arch>/training_log.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    history = read_json(args.training_log)
    if isinstance(history, dict):
        history = history.get("history") or []
    if not history:
        raise RuntimeError("training_log.json is empty.")

    steps = np.array([row["step"] for row in history])
    train_loss = np.array([row["train"].get("loss", np.nan) for row in history])
    train_seq_cos = np.array([row["train"].get("seq_cos", np.nan) for row in history])
    train_pool_cos = np.array([row["train"].get("pool_cos", np.nan) for row in history])
    val_seq_cos = np.array([row["val"].get("seq_cos", np.nan) for row in history])
    val_pool_cos = np.array([row["val"].get("pool_cos", np.nan) for row in history])

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.plot(steps, train_loss, label="train loss", color="#888")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Synthesizer training loss")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(steps, train_seq_cos, label="train seq cos", color="#3a7ca5", linestyle=":")
    ax.plot(steps, train_pool_cos, label="train pool cos", color="#f4a261", linestyle=":")
    ax.plot(steps, val_seq_cos, label="val seq cos", color="#3a7ca5")
    ax.plot(steps, val_pool_cos, label="val pool cos", color="#f4a261")
    ax.set_xlabel("step")
    ax.set_ylabel("cosine similarity")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Synthesizer cosine fidelity")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    save_fig(fig, Path(args.output))
    print(f"[synth_training_curves] wrote {args.output}")


if __name__ == "__main__":
    main()
