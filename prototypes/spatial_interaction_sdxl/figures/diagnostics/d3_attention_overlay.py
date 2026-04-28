"""D3 attention overlay — visualize ``M_A`` and ``M_B`` over the decoded image.

For one (pair, seed) and a chosen step index, this script:

1. Loads the saved PoE trajectory state ``x_t``.
2. Captures branch-A and branch-B cross-attention via the existing
   ``capture_attention_at_step`` (no grad needed for visualization).
3. Aggregates token-group attention to a chosen resolution.
4. Renders a 4-panel figure:
   - decoded PoE endpoint (or the most recent decoded image we can find);
   - ``M_A`` heatmap;
   - ``M_B`` heatmap;
   - overlay of ``M_A`` (red) and ``M_B`` (blue) with the IoU value annotated.

This is the *primary* sanity-check artifact — without it, scalar overlap
values from D3 are uninterpretable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from attention_utils import capture_attention_at_step
from prototypes.spatial_interaction_sdxl.attention.overlap_loss import (
    aggregate_branch_attention,
    overlap_scalar,
    select_subject_token_groups,
)
from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    load_trajectory_snapshots,
)
from prototypes.spatial_interaction_sdxl.figures._common import save_fig
from prototypes.spatial_interaction_sdxl.runtime import (
    discover_pilot_pair_seeds,
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
)


def _add_time_ids(*, height, width, batch_size, device, dtype):
    base = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device)
    return base.repeat(batch_size, 1)


@torch.no_grad()
def _capture(*, unet, latents, timestep, seq_emb, pool_emb, height, width, scheduler):
    timestep_tensor = torch.tensor(timestep, device=latents.device)
    latent_input = scheduler.scale_model_input(latents, timestep_tensor)
    time_ids = _add_time_ids(
        height=height, width=width, batch_size=latents.shape[0], device=latents.device, dtype=latents.dtype
    )
    cond = {"text_embeds": pool_emb, "time_ids": time_ids}
    return capture_attention_at_step(
        unet,
        latent_input,
        timestep_tensor,
        encoder_hidden_states=seq_emb,
        added_cond_kwargs=cond,
    )


def _load_decoded(pair_dir: Path) -> Optional[np.ndarray]:
    for name in ("poe.png", "monolithic.png", "solo_a.png"):
        p = pair_dir / name
        if p.exists():
            from PIL import Image

            return np.asarray(Image.open(p))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="D3 attention overlay for one (pair, seed, step)")
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--pair-slug", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--step-index", type=int, default=25, help="Step index into the saved trajectory.")
    parser.add_argument("--res", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = RunConfig()
    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype or cfg.dtype, device)
    pilot_dir = Path(args.pilot_dir or cfg.paths.pilot_dir)

    cells = discover_pilot_pair_seeds(pilot_dir, pair_filter=[args.pair_slug], seed_filter=[args.seed])
    if not cells:
        raise RuntimeError(f"Could not find {args.pair_slug} seed={args.seed} under {pilot_dir}")
    cell = cells[0]

    models = load_sdxl_models(model_id=args.model_id or cfg.model_id, device=device, dtype=dtype)
    scheduler = load_ddim_scheduler(args.model_id or cfg.model_id)
    scheduler.set_timesteps(args.num_inference_steps or cfg.num_inference_steps)

    snapshots = load_trajectory_snapshots(
        cell.trajectory_flat_poe_path,
        step_indices=[args.step_index],
        scheduler=scheduler,
        device=device,
        dtype=dtype,
    )
    if not snapshots:
        raise RuntimeError(f"No trajectory snapshot at step={args.step_index}.")
    snap = snapshots[0]

    seq_a, pool_a = encode_prompt_sdxl(cell.prompt_a, models=models, device=device, dtype=dtype)
    seq_b, pool_b = encode_prompt_sdxl(cell.prompt_b, models=models, device=device, dtype=dtype)
    groups_a = select_subject_token_groups(models["tokenizer"], cell.prompt_a)
    groups_b = select_subject_token_groups(models["tokenizer"], cell.prompt_b)

    store_a = _capture(unet=models["unet"], latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_a, pool_emb=pool_a, height=cell.height, width=cell.width, scheduler=scheduler)
    store_b = _capture(unet=models["unet"], latents=snap.latent, timestep=snap.timestep_int, seq_emb=seq_b, pool_emb=pool_b, height=cell.height, width=cell.width, scheduler=scheduler)

    map_a = aggregate_branch_attention(store_a, token_groups=groups_a, res=args.res).cpu().numpy()
    map_b = aggregate_branch_attention(store_b, token_groups=groups_b, res=args.res).cpu().numpy()

    iou = overlap_scalar(torch.from_numpy(map_a), torch.from_numpy(map_b), kind="iou_soft")

    decoded = _load_decoded(cell.pair_dir)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    titles = [
        f"PoE endpoint — {cell.pair_slug}",
        f"$M_A$ for '{cell.prompt_a}'",
        f"$M_B$ for '{cell.prompt_b}'",
        f"overlay (IoU-soft = {iou:.3f})",
    ]
    if decoded is not None:
        axes[0].imshow(decoded)
    axes[0].axis("off")
    axes[0].set_title(titles[0])

    axes[1].imshow(map_a, cmap="Reds")
    axes[1].axis("off")
    axes[1].set_title(titles[1])

    axes[2].imshow(map_b, cmap="Blues")
    axes[2].axis("off")
    axes[2].set_title(titles[2])

    overlay = np.zeros((args.res, args.res, 3), dtype=np.float32)
    a_norm = map_a / (map_a.max() + 1e-8)
    b_norm = map_b / (map_b.max() + 1e-8)
    overlay[..., 0] = a_norm
    overlay[..., 2] = b_norm
    axes[3].imshow(overlay)
    axes[3].axis("off")
    axes[3].set_title(titles[3])

    fig.suptitle(
        f"D3 overlay — {cell.pair_slug} seed={cell.seed} step={args.step_index} "
        f"timestep={snap.timestep_int} res={args.res}"
    )
    save_fig(fig, Path(args.output))
    print(f"[d3_attention_overlay] wrote {args.output}")


if __name__ == "__main__":
    main()
