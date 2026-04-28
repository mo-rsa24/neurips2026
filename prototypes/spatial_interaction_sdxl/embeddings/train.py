"""Train the embedding synthesizer.

Cosine + MSE on both sequence and pooled outputs:

    L_total = w_cos * (1 - cos(seq_pred, seq_gt)) + w_mse * MSE(seq_pred, seq_gt)
            + w_cos * (1 - cos(pool_pred, pool_gt)) + w_mse * MSE(pool_pred, pool_gt)

Held-out validation uses canonical taxonomy pairs (G1-G6) by default.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.diagnostics.shared import ensure_dir, write_json
from prototypes.spatial_interaction_sdxl.embeddings.dataset import (
    TextPairDataset,
    iter_minibatches,
)
from prototypes.spatial_interaction_sdxl.embeddings.synthesizer import build_synthesizer
from prototypes.spatial_interaction_sdxl.runtime import (
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_sdxl_models,
)
from scripts.taxonomy_manifest import GROUP_SPECS


def _to_device(batch: dict[str, torch.Tensor], *, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {k: v.to(device=device, dtype=dtype) for k, v in batch.items()}


def _step_loss(
    synth,
    batch: dict[str, torch.Tensor],
    *,
    seq_loss_weight: float,
    pooled_loss_weight: float,
    cosine_weight: float,
    mse_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = synth(
        seq_a=batch["seq_a"],
        seq_b=batch["seq_b"],
        seq_e=batch["seq_e"],
        pool_a=batch["pool_a"],
        pool_b=batch["pool_b"],
        pool_e=batch["pool_e"],
    )
    seq_pred, pool_pred = out.seq, out.pooled
    seq_gt, pool_gt = batch["seq_j"], batch["pool_j"]

    # Cosine on flattened token sequences and pooled vectors.
    seq_cos = F.cosine_similarity(seq_pred.flatten(start_dim=1), seq_gt.flatten(start_dim=1), dim=-1).mean()
    pool_cos = F.cosine_similarity(pool_pred, pool_gt, dim=-1).mean()
    seq_mse = F.mse_loss(seq_pred, seq_gt)
    pool_mse = F.mse_loss(pool_pred, pool_gt)

    loss = (
        seq_loss_weight * (cosine_weight * (1.0 - seq_cos) + mse_weight * seq_mse)
        + pooled_loss_weight * (cosine_weight * (1.0 - pool_cos) + mse_weight * pool_mse)
    )
    metrics = {
        "loss": float(loss.detach().item()),
        "seq_cos": float(seq_cos.detach().item()),
        "pool_cos": float(pool_cos.detach().item()),
        "seq_mse": float(seq_mse.detach().item()),
        "pool_mse": float(pool_mse.detach().item()),
    }
    return loss, metrics


@torch.no_grad()
def _build_holdout_set(
    *, models, device, dtype, joint_template: str
) -> list[dict[str, torch.Tensor]]:
    holdout = []
    for spec in GROUP_SPECS:
        if spec["key"] != "group6_coherent_collision":
            continue
        for pair in spec["pairs"]:
            a, b = pair
            seq_a, pool_a = encode_prompt_sdxl(a, models=models, device=device, dtype=dtype)
            seq_b, pool_b = encode_prompt_sdxl(b, models=models, device=device, dtype=dtype)
            seq_e, pool_e = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)
            seq_j, pool_j = encode_prompt_sdxl(
                joint_prompt(a, b, joint_template), models=models, device=device, dtype=dtype
            )
            holdout.append(
                {
                    "seq_a": seq_a,
                    "pool_a": pool_a,
                    "seq_b": seq_b,
                    "pool_b": pool_b,
                    "seq_e": seq_e,
                    "pool_e": pool_e,
                    "seq_j": seq_j,
                    "pool_j": pool_j,
                }
            )
    return holdout


def _cosine_lr(step: int, total: int, warmup: int, lr_max: float) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * lr_max * (1 + math.cos(math.pi * min(progress, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train embedding synthesizer (M2)")
    parser.add_argument("--arch", default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--joint-template", default=None)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-train-pairs", type=int, default=None)
    parser.add_argument("--n-taxonomy-oversample", type=int, default=None)
    parser.add_argument("--n-supercategory-oversample", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run (dataset of 64, 10 steps).")
    args = parser.parse_args()

    cfg = RunConfig()
    arch = args.arch or cfg.synth.arch
    device = infer_device(args.device)
    dtype_str = args.dtype or cfg.dtype
    dtype = infer_dtype(dtype_str, device)
    # Train in fp32 even when text encoder runs fp16 to keep AdamW stable.
    train_dtype = torch.float32

    output_name = args.output_name or arch
    out_dir = ensure_dir(cfg.paths.output_root / "synthesizer" / output_name)

    models = load_sdxl_models(model_id=args.model_id or cfg.model_id, device=device, dtype=dtype)

    n_train = args.n_train_pairs or cfg.synth.n_train_pairs
    n_taxonomy = args.n_taxonomy_oversample or cfg.synth.n_taxonomy_oversample
    n_super = args.n_supercategory_oversample or cfg.synth.n_supercategory_oversample
    if args.smoke:
        n_train, n_taxonomy, n_super = 32, 16, 16

    dataset = TextPairDataset(
        models=models,
        device=device,
        dtype=dtype,
        n_pairs=n_train,
        n_taxonomy_oversample=n_taxonomy,
        n_supercategory_oversample=n_super,
        joint_template=args.joint_template or cfg.synth.joint_template,
        seed=args.seed if args.seed is not None else cfg.synth.seed,
        cache_in_memory=False,
    )
    print(f"[train] dataset size = {len(dataset)}")

    synth = build_synthesizer(
        arch,
        seq_dim=cfg.synth.seq_dim,
        pooled_dim=cfg.synth.pooled_dim,
        hidden_dim=cfg.synth.hidden_dim,
        num_layers=cfg.synth.num_layers,
        dropout=cfg.synth.dropout,
    ).to(device=device, dtype=train_dtype)
    optim = torch.optim.AdamW(synth.parameters(), lr=cfg.synth.lr, weight_decay=cfg.synth.weight_decay)

    holdout = _build_holdout_set(
        models=models, device=device, dtype=dtype, joint_template=cfg.synth.joint_template
    )

    num_steps = args.num_steps if args.num_steps is not None else cfg.synth.num_steps
    if args.smoke:
        num_steps = 10
    batch_size = args.batch_size or cfg.synth.batch_size
    log_interval = max(1, min(cfg.synth.log_interval, num_steps // 20))
    val_interval = max(1, min(cfg.synth.val_interval, num_steps // 10))

    train_iter = iter_minibatches(dataset, batch_size=batch_size, seed=cfg.synth.seed)
    history: list[dict] = []
    best_val_cos = -math.inf
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    synth.train()
    for step in range(num_steps):
        for g in optim.param_groups:
            g["lr"] = _cosine_lr(step, num_steps, cfg.synth.warmup_steps, args.lr or cfg.synth.lr)
        batch = next(train_iter)
        batch = _to_device(batch, device=device, dtype=train_dtype)
        loss, metrics = _step_loss(
            synth,
            batch,
            seq_loss_weight=cfg.synth.seq_loss_weight,
            pooled_loss_weight=cfg.synth.pooled_loss_weight,
            cosine_weight=cfg.synth.cosine_loss_weight,
            mse_weight=cfg.synth.mse_loss_weight,
        )
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(synth.parameters(), max_norm=1.0)
        optim.step()
        if step % log_interval == 0:
            print(f"[train] step={step}/{num_steps} {metrics}")

        if step % val_interval == 0 or step == num_steps - 1:
            synth.eval()
            val_metrics = _evaluate_holdout(synth, holdout, dtype=train_dtype, device=device)
            history.append({"step": step, "train": metrics, "val": val_metrics})
            print(f"[val   ] step={step} {val_metrics}")
            cur = val_metrics["seq_cos"]
            if cur > best_val_cos:
                best_val_cos = cur
                torch.save({"state_dict": synth.state_dict(), "arch": arch, "config": asdict(cfg.synth)}, best_path)
                print(f"[val   ] new best (seq_cos={cur:.4f}) saved to {best_path}")
            torch.save({"state_dict": synth.state_dict(), "arch": arch, "config": asdict(cfg.synth)}, last_path)
            synth.train()

    write_json(out_dir / "training_log.json", history)
    print(f"[train] done. best_val seq_cos = {best_val_cos:.4f}; checkpoints in {out_dir}")


@torch.no_grad()
def _evaluate_holdout(synth, holdout, *, dtype: torch.dtype, device: torch.device) -> dict[str, float]:
    seq_cos_total, pool_cos_total = 0.0, 0.0
    n = 0
    for ex in holdout:
        seq_a = ex["seq_a"].to(device=device, dtype=dtype)
        seq_b = ex["seq_b"].to(device=device, dtype=dtype)
        seq_e = ex["seq_e"].to(device=device, dtype=dtype)
        pool_a = ex["pool_a"].to(device=device, dtype=dtype)
        pool_b = ex["pool_b"].to(device=device, dtype=dtype)
        pool_e = ex["pool_e"].to(device=device, dtype=dtype)
        seq_j = ex["seq_j"].to(device=device, dtype=dtype)
        pool_j = ex["pool_j"].to(device=device, dtype=dtype)
        out = synth(seq_a=seq_a, seq_b=seq_b, seq_e=seq_e, pool_a=pool_a, pool_b=pool_b, pool_e=pool_e)
        seq_cos_total += float(F.cosine_similarity(out.seq.flatten(start_dim=1), seq_j.flatten(start_dim=1), dim=-1).mean().item())
        pool_cos_total += float(F.cosine_similarity(out.pooled, pool_j, dim=-1).mean().item())
        n += 1
    return {"seq_cos": seq_cos_total / max(n, 1), "pool_cos": pool_cos_total / max(n, 1), "n": n}


if __name__ == "__main__":
    main()
