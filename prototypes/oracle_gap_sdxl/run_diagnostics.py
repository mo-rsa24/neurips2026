from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_OUTPUT_ROOT, PrototypeConfig
from .export import save_json
from .figures import plot_groupwise_oracle_summary, render_heatmap_panel, render_oracle_gap_timeline, render_trajectory_divergence, save_pair_artifacts
from .metrics import run_oracle_gap_pair
from .runtime import (
    discover_pair_contexts,
    infer_device,
    infer_dtype,
    load_ddim_scheduler,
    load_sdxl_models,
    load_shared_latents,
)


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = PrototypeConfig()
    parser = argparse.ArgumentParser(description="Prototype oracle-gap diagnostics for strict PoE in SDXL.")
    parser.add_argument("--data-dir", required=True, help="Existing SDXL run root or pair directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT), help="Prototype output root.")
    parser.add_argument("--pairs", nargs="*", default=[], help="Optional pair slug / prompt substring filters.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[], help="Optional seed filters.")
    parser.add_argument("--steps", type=int, default=cfg.steps)
    parser.add_argument("--guidance", type=float, default=cfg.guidance)
    parser.add_argument("--oracle-threshold", type=float, default=cfg.oracle_threshold, dest="oracle_threshold")
    parser.add_argument("--save-heatmaps", action="store_true", help="Write per-pair heatmap PNGs.")
    parser.add_argument("--save-raw-arrays", action="store_true", help="Write raw per-pair heatmap arrays.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda or cpu.")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16", "fp16", "fp32", "bf16"])
    parser.add_argument(
        "--mode",
        default="single",
        choices=["single", "groupwise"],
        help=(
            "single (default): run oracle-gap inference and save per-pair artifacts.\n"
            "groupwise: aggregate existing oracle_gap_summary.json files under --data-dir "
            "into a grouped summary and figure without running inference."
        ),
    )
    return parser


def _run_groupwise(args) -> None:
    """Aggregate existing oracle_gap_summary.json files and produce a grouped figure."""
    import json

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve() / "groupwise"

    summary_paths = sorted(data_dir.glob("**/oracle_gap_summary.json"))
    if not summary_paths:
        raise SystemExit(f"No oracle_gap_summary.json files found under {data_dir}")

    oracle_records: list[dict] = []
    for path in summary_paths:
        payload = json.loads(path.read_text())
        for row in payload.get("pair_summaries", []):
            oracle_records.append(row)

    if not oracle_records:
        raise SystemExit("oracle_gap_summary.json files found but contained no pair_summaries rows.")

    plot_groupwise_oracle_summary(oracle_records, out_dir)
    print(f"[oracle_gap groupwise] wrote grouped outputs to {out_dir}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.mode == "groupwise":
        _run_groupwise(args)
        return

    device = infer_device(args.device)
    dtype = infer_dtype(args.dtype, device)
    contexts = discover_pair_contexts(
        data_dir=args.data_dir,
        pair_filters=args.pairs,
        seed_filters=args.seeds,
        joint_prompt_style=PrototypeConfig().joint_prompt_style,
    )
    if not contexts:
        raise SystemExit("No matching pair contexts found for the prototype run.")

    run_name = Path(args.data_dir).expanduser().resolve().name
    out_root = Path(args.output_dir).expanduser().resolve() / run_name
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"
    pairs_dir = out_root / "pairs"

    all_timeseries = []
    seed_summaries = []

    # Reuse loaded models by model_id to avoid repeated initialization.
    model_cache: dict[str, tuple[dict, object]] = {}
    for ctx in contexts:
        print(f"[oracle_gap] pair={ctx.pair_slug} seed={ctx.seed} group={ctx.taxonomy_group_key}")
        if ctx.model_id not in model_cache:
            models = load_sdxl_models(model_id=ctx.model_id, device=device, dtype=dtype)
            scheduler = load_ddim_scheduler(ctx.model_id)
            model_cache[ctx.model_id] = (models, scheduler)
        models, scheduler = model_cache[ctx.model_id]

        init_latents, euler_sigma = load_shared_latents(
            pair_dir=ctx.pair_dir,
            seed=ctx.seed,
            device=device,
            dtype=dtype,
            models=models,
            height=ctx.height,
            width=ctx.width,
        )

        diagnostics = run_oracle_gap_pair(
            pair_ctx=ctx,
            models=models,
            scheduler=scheduler,
            init_latents=init_latents,
            euler_init_noise_sigma=euler_sigma,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            oracle_threshold=args.oracle_threshold,
            device=device,
            dtype=dtype,
        )

        pair_output_dir = pairs_dir / ctx.pair_slug
        artifact_paths = save_pair_artifacts(
            pair_output_dir=pair_output_dir,
            pair_slug=ctx.pair_slug,
            peak_step=diagnostics.pair_artifacts["peak_step"],
            poe_image_tensor=diagnostics.pair_artifacts["poe_image_tensor"],
            joint_image_tensor=diagnostics.pair_artifacts["joint_image_tensor"],
            peak_heatmap=diagnostics.pair_artifacts["peak_heatmap"],
            save_raw_arrays=args.save_raw_arrays,
            poe_trajectory=diagnostics.pair_artifacts["poe_trajectory"],
            joint_trajectory=diagnostics.pair_artifacts["joint_trajectory"],
        )

        summary = dict(diagnostics.seed_summary)
        summary["artifact_paths"] = artifact_paths
        seed_summaries.append(summary)
        all_timeseries.extend(diagnostics.timeseries)

    # Aggregate pair/group summaries
    pair_groups: dict[tuple[str, str], list[dict]] = {}
    for summary in seed_summaries:
        key = (summary["pair_slug"], summary["taxonomy_group_key"])
        pair_groups.setdefault(key, []).append(summary)

    pair_summaries = []
    for (pair_slug, group_key), rows in pair_groups.items():
        peak_vals = [float(r["oracle_peak_value"]) for r in rows]
        onset_vals = [float(r["oracle_onset_step"]) for r in rows]
        corr_vals = [float(r["corr_proxy_oracle_within_seed"]) for r in rows]
        pair_summaries.append(
            {
                "pair_slug": pair_slug,
                "taxonomy_group_key": group_key,
                "taxonomy_group_label": rows[0]["taxonomy_group_label"],
                "n_seeds": len(rows),
                "oracle_peak_mean": float(sum(peak_vals) / len(peak_vals)),
                "oracle_peak_std": float((sum((x - sum(peak_vals) / len(peak_vals)) ** 2 for x in peak_vals) / max(1, len(peak_vals) - 1)) ** 0.5) if len(peak_vals) > 1 else 0.0,
                "oracle_onset_mean": float(sum(onset_vals) / len(onset_vals)),
                "corr_proxy_oracle_mean": float(sum(corr_vals) / len(corr_vals)),
            }
        )

    summary_payload = {
        "run_name": run_name,
        "n_pairs": len({ctx.pair_slug for ctx in contexts}),
        "n_pair_seed_records": len(seed_summaries),
        "oracle_threshold": args.oracle_threshold,
        "pair_seed_summaries": seed_summaries,
        "pair_summaries": pair_summaries,
    }

    save_json(metrics_dir / "oracle_gap_timeseries.json", all_timeseries)
    save_json(metrics_dir / "oracle_gap_summary.json", summary_payload)
    save_json(
        out_root / "run_config.json",
        {
            "data_dir": str(Path(args.data_dir).expanduser().resolve()),
            "pairs": args.pairs,
            "seeds": args.seeds,
            "steps": args.steps,
            "guidance": args.guidance,
            "oracle_threshold": args.oracle_threshold,
            "save_heatmaps": bool(args.save_heatmaps),
            "save_raw_arrays": bool(args.save_raw_arrays),
            "device": str(device),
            "dtype": str(dtype),
        },
    )

    render_oracle_gap_timeline(timeseries=all_timeseries, out_path=figures_dir / "oracle_gap_timeline.png")
    render_trajectory_divergence(seed_summaries=seed_summaries, out_path=figures_dir / "oracle_vs_poe_trajectory.png")
    render_heatmap_panel(seed_summaries=seed_summaries, out_path=figures_dir / "oracle_gap_heatmap_panel.png")

    print(f"[oracle_gap] wrote prototype outputs to {out_root}")


if __name__ == "__main__":
    main()
