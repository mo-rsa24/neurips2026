"""D1 — Embedding orthogonality measurement.

Tests **H1**: the joint embedding ``e_J = E("a A and a B")`` carries
information not in ``span{e_A, e_B, e_empty}``, with magnitude that
stratifies across the SDXL six-group taxonomy.

For each canonical taxonomy pair, encode singletons, joint, and unconditional
through both SDXL text encoders. Compute three operationalizations of the
orthogonality fraction ``rho = ‖d_J^perp‖ / ‖d_J‖``:

- **pooled** — on pooled OpenCLIP-G outputs (single 1280-d vector).
- **seq_mean** — on token-mean of concatenated 2048-d sequence.
- **seq_frob** — Frobenius-norm decomposition of the full 77x2048 sequence
  matrix, treating the singleton matrices as basis matrices.

Outputs:

- ``metrics/d1_rho.json`` — per-pair-per-mode
- ``metrics/d1_rho_summary.json`` — group means with bootstrap CI

Cost: ~30 minutes on a single GPU. Pure text-encoder forward passes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from prototypes.spatial_interaction_sdxl.config import RunConfig, joint_prompt
from prototypes.spatial_interaction_sdxl.diagnostics.shared import (
    ensure_dir,
    group_short_label,
    write_json,
)
from prototypes.spatial_interaction_sdxl.runtime import (
    encode_prompt_sdxl,
    infer_device,
    infer_dtype,
    load_sdxl_models,
)
from scripts.taxonomy_manifest import GROUP_SPECS


@dataclass
class PairOrthogonality:
    pair: tuple[str, str]
    pair_slug: str
    taxonomy_group_key: str
    rho_pooled: float
    rho_seq_mean: float
    rho_seq_frob: float


def _project_orthogonal_residual(
    target: torch.Tensor, basis_vectors: Sequence[torch.Tensor], eps: float = 1e-8
) -> torch.Tensor:
    """Project ``target`` onto the span of ``basis_vectors`` and return residual."""
    basis = torch.stack([b.flatten() for b in basis_vectors], dim=0)
    target_flat = target.flatten()
    # Solve least-squares: coefficients = (B B^T)^-1 B target
    gram = basis @ basis.T
    rhs = basis @ target_flat
    coeffs = torch.linalg.solve(gram + eps * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype), rhs)
    proj = (coeffs @ basis).reshape_as(target)
    return target - proj


def _frob_orthogonality(joint_seq: torch.Tensor, basis_seqs: Sequence[torch.Tensor]) -> float:
    """Operationalization on full 77x2048 sequence matrices via Frobenius norm.

    Treats each (77, 2048) sequence as a flattened vector; uses least-squares
    to project the joint onto the singleton subspace and reports
    ``‖residual‖_F / ‖joint - empty‖_F``.
    """
    target = joint_seq.float()
    basis = [b.float() for b in basis_seqs]
    residual = _project_orthogonal_residual(target, basis)
    denom = target.norm().clamp_min(1e-8)
    return float(residual.norm() / denom)


def _pooled_orthogonality(d_J: torch.Tensor, d_A: torch.Tensor, d_B: torch.Tensor) -> float:
    """Single-vector orthogonal-residual fraction.

    ``rho = ‖d_J - proj_{span(d_A, d_B)}(d_J)‖ / ‖d_J‖``.
    """
    target = d_J.float()
    if target.norm().item() < 1e-12:
        return 0.0
    residual = _project_orthogonal_residual(target, [d_A.float(), d_B.float()])
    return float(residual.norm() / target.norm())


def _seq_mean_orthogonality(joint_seq: torch.Tensor, a_seq: torch.Tensor, b_seq: torch.Tensor) -> float:
    """Token-mean operationalization. Average across the 77-token axis first."""
    return _pooled_orthogonality(joint_seq.mean(dim=0), a_seq.mean(dim=0), b_seq.mean(dim=0))


@torch.no_grad()
def measure_pair(
    *,
    prompt_a: str,
    prompt_b: str,
    template: str,
    models: dict,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float, float]:
    seq_a, pool_a = encode_prompt_sdxl(prompt_a, models=models, device=device, dtype=dtype)
    seq_b, pool_b = encode_prompt_sdxl(prompt_b, models=models, device=device, dtype=dtype)
    seq_e, pool_e = encode_prompt_sdxl("", models=models, device=device, dtype=dtype)
    seq_J, pool_J = encode_prompt_sdxl(joint_prompt(prompt_a, prompt_b, template), models=models, device=device, dtype=dtype)

    seq_a, seq_b, seq_e, seq_J = (s.squeeze(0) for s in (seq_a, seq_b, seq_e, seq_J))
    pool_a, pool_b, pool_e, pool_J = (p.squeeze(0) for p in (pool_a, pool_b, pool_e, pool_J))

    rho_pooled = _pooled_orthogonality(pool_J - pool_e, pool_a - pool_e, pool_b - pool_e)
    rho_seq_mean = _seq_mean_orthogonality(seq_J - seq_e, seq_a - seq_e, seq_b - seq_e)
    rho_seq_frob = _frob_orthogonality(seq_J - seq_e, [seq_a - seq_e, seq_b - seq_e])
    return rho_pooled, rho_seq_mean, rho_seq_frob


def aggregate_by_group(records: Sequence[PairOrthogonality]) -> dict[str, dict[str, float]]:
    """Compute per-group mean and 95% bootstrap CI for each rho metric."""
    rng = np.random.default_rng(0)
    by_group: dict[str, list[PairOrthogonality]] = {}
    for r in records:
        by_group.setdefault(r.taxonomy_group_key, []).append(r)

    out: dict[str, dict[str, float]] = {}
    for group_key, group_records in by_group.items():
        group_summary: dict[str, float] = {"n_pairs": float(len(group_records))}
        for metric in ("rho_pooled", "rho_seq_mean", "rho_seq_frob"):
            values = np.array([getattr(r, metric) for r in group_records], dtype=np.float64)
            if values.size == 0:
                continue
            mean = float(values.mean())
            samples = []
            for _ in range(200):
                idx = rng.integers(0, values.size, values.size)
                samples.append(values[idx].mean())
            ci_lo, ci_hi = (float(x) for x in np.quantile(samples, [0.025, 0.975]))
            group_summary[f"{metric}_mean"] = mean
            group_summary[f"{metric}_ci_lo"] = ci_lo
            group_summary[f"{metric}_ci_hi"] = ci_hi
        out[group_key] = group_summary
    return out


def run_d1(
    *,
    output_run_dir: Path,
    template: str,
    device: torch.device,
    dtype: torch.dtype,
    model_id: str,
) -> Path:
    """Compute D1 over all canonical taxonomy pairs and write JSON outputs."""
    models = load_sdxl_models(model_id=model_id, device=device, dtype=dtype)

    records: list[PairOrthogonality] = []
    for spec in GROUP_SPECS:
        for pair in spec["pairs"]:
            from scripts.taxonomy_manifest import pair_slug
            rho_p, rho_sm, rho_sf = measure_pair(
                prompt_a=pair[0],
                prompt_b=pair[1],
                template=template,
                models=models,
                device=device,
                dtype=dtype,
            )
            records.append(
                PairOrthogonality(
                    pair=tuple(pair),
                    pair_slug=pair_slug(*pair),
                    taxonomy_group_key=spec["key"],
                    rho_pooled=rho_p,
                    rho_seq_mean=rho_sm,
                    rho_seq_frob=rho_sf,
                )
            )

    metrics_dir = ensure_dir(output_run_dir / "metrics")
    per_pair_path = metrics_dir / "d1_rho.json"
    summary_path = metrics_dir / "d1_rho_summary.json"

    write_json(
        per_pair_path,
        {
            "template": template,
            "records": [
                {
                    "pair": list(r.pair),
                    "pair_slug": r.pair_slug,
                    "taxonomy_group_key": r.taxonomy_group_key,
                    "taxonomy_group_short": group_short_label(r.taxonomy_group_key),
                    "rho_pooled": r.rho_pooled,
                    "rho_seq_mean": r.rho_seq_mean,
                    "rho_seq_frob": r.rho_seq_frob,
                }
                for r in records
            ],
        },
    )
    write_json(summary_path, {"template": template, "by_group": aggregate_by_group(records)})
    return per_pair_path


def main() -> None:
    parser = argparse.ArgumentParser(description="D1 — Embedding orthogonality across the taxonomy")
    parser.add_argument("--output-run-name", default="d1")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--template", default=None, help="Joint template, e.g. '{a} and {b}'.")
    args = parser.parse_args()

    cfg = RunConfig()
    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype or cfg.dtype, device)
    model_id = args.model_id or cfg.model_id
    template = args.template or cfg.synth.joint_template
    output_run_dir = cfg.paths.output_root / args.output_run_name

    out = run_d1(
        output_run_dir=output_run_dir,
        template=template,
        device=device,
        dtype=dtype,
        model_id=model_id,
    )
    print(f"D1 — wrote {out}")


if __name__ == "__main__":
    main()
