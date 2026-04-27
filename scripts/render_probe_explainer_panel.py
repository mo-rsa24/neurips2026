#!/usr/bin/env python3
"""Render a paper-facing joint-probe explainer panel.

Supports both the historical single-condition mode and the paper-facing
side-by-side Monolithic vs PoE comparison mode.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_taxonomy_paper_figure import _resolve_pair_dir  # noqa: E402


DEFAULT_DATA_DIR = PROJECT_ROOT / "experiments" / "eccv2026" / "sdxl_final" / "sdxl_six_group_seed42_steps50_cfg7p5_frozen"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "paper" / "figures"
CONDITION_TO_METRIC = {
    "prompt_a": "c1",
    "prompt_b": "c2",
    "monolithic": "mono",
    "poe": "poe",
    "pstar_sdipc": "pstar_sdipc",
}
DISPLAY_LABEL = {
    "prompt_a": "A",
    "prompt_b": "B",
    "monolithic": "A∧B",
    "poe": "PoE",
    "pstar_sdipc": "PoE p*",
}
PROBE_LABEL = {
    "a_present": "+A",
    "b_present": "+B",
    "distinct_entities": "+distinct",
    "both_present": "+both",
    "c1_independent_realization": "+indep",
    "content_preserved": "+content",
    "factor_applied": "+factor",
    "merged_or_absorbed": "merged",
    "one_missing": "missing",
    "dominance_failure": "dom",
    "hybrid_object": "hybrid",
    "concept_confusion": "confused",
    "intentional_composition": "intended",
    "c1_not_subsumed_by_c2": "not-sub",
    "semantic_role_correct": "role",
}
PROBE_ORDER = [
    "a_present",
    "b_present",
    "content_preserved",
    "factor_applied",
    "distinct_entities",
    "both_present",
    "c1_independent_realization",
    "merged_or_absorbed",
    "one_missing",
    "dominance_failure",
    "hybrid_object",
    "concept_confusion",
    "intentional_composition",
    "c1_not_subsumed_by_c2",
    "semantic_role_correct",
]
SUMMARY_FIELDS = [
    ("cue_presence_score", "Cue"),
    ("anti_collapse_score", "Anti-collapse"),
    ("omission_score", "Anti-omit"),
    ("hybrid_score", "Anti-hybrid"),
    ("joint_correctness_score", "Joint"),
]
SUMMARY_COLORS = {
    "cue_presence_score": "#4E79A7",
    "anti_collapse_score": "#59A14F",
    "omission_score": "#F28E2B",
    "hybrid_score": "#B07AA1",
    "joint_correctness_score": "#E15759",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one or more decoded endpoints plus structured joint-probe inspection.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--metrics-dir", default="", help="Directory containing joint_probe_scores.json and optional blip_vqa_scores.json.")
    parser.add_argument("--pair", required=True, help="Pair slug, e.g. a_typewriter__x__a_cactus")
    parser.add_argument("--group", default="", help="Optional group key for disambiguation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--condition",
        choices=["monolithic", "poe", "prompt_a", "prompt_b", "pstar_sdipc"],
        default="",
        help="Historical single-condition mode. Prefer --conditions for paired paper panels.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=["monolithic", "poe", "prompt_a", "prompt_b", "pstar_sdipc"],
        default=[],
        help="One or more decoded endpoint conditions to inspect. Default: monolithic poe.",
    )
    parser.add_argument("--out", default="", help="Output PNG path.")
    parser.add_argument("--output-dir", default="", help="Optional directory to also save filtered JSON artifacts.")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--device", default="cpu", help="Unused compatibility flag retained for older commands.")
    return parser.parse_args()


def _load_json(path: Path) -> object:
    return json.loads(path.read_text())


def _resolve_metrics_dir(data_dir: Path, metrics_dir: str, pair_dir: Path, seed: int | None) -> Path:
    candidates: list[Path] = []
    if metrics_dir:
        candidates.append(Path(metrics_dir))
    if seed is not None:
        candidates.append(data_dir / f"seed_{seed}")
    candidates.append(data_dir)
    if len(pair_dir.parents) >= 2:
        candidates.append(pair_dir.parents[1])
    for candidate in candidates:
        if (candidate / "joint_probe_scores.json").exists():
            return candidate
        if (candidate / "metrics" / "joint_probe_scores.json").exists():
            return candidate / "metrics"
    raise FileNotFoundError(
        "Could not resolve a metrics directory containing joint_probe_scores.json. "
        "Pass --metrics-dir explicitly."
    )


def _load_probe_payload(metrics_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    joint_path = metrics_root / "joint_probe_scores.json"
    if not joint_path.exists():
        raise FileNotFoundError(f"Missing {joint_path}")
    payload = _load_json(joint_path)
    if not isinstance(payload, dict):
        raise ValueError(f"{joint_path} does not contain the expected dict payload.")
    probe_df = pd.DataFrame(payload.get("probe_records", []))
    image_df = pd.DataFrame(payload.get("image_scores", []))
    return probe_df, image_df, payload


def _load_optional_blip_df(metrics_root: Path) -> pd.DataFrame:
    blip_path = metrics_root / "blip_vqa_scores.json"
    if not blip_path.exists():
        return pd.DataFrame()
    payload = _load_json(blip_path)
    return pd.DataFrame(payload if isinstance(payload, list) else payload.get("rows", []))


def _decoded_image_path(pair_dir: Path, condition: str) -> Path:
    asset_path = pair_dir / "grid_assets.json"
    asset = _load_json(asset_path) if asset_path.exists() else {}
    decoded = asset.get("decoded_image_paths") or asset.get("decoded_paths") or {}
    rel_path = decoded.get(condition)
    if rel_path:
        candidate = pair_dir / rel_path
        if candidate.exists():
            return candidate

    fallback = {
        "prompt_a": "solo_a.png",
        "prompt_b": "solo_b.png",
        "monolithic": "monolithic.png",
        "poe": "poe.png",
        "pstar_sdipc": "pstar_sdipc.png",
    }
    candidate = pair_dir / fallback[condition]
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find decoded image for {condition!r} under {pair_dir}")


def _canonical_probe_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return rows
    rows = rows.copy()
    rows["order"] = rows["probe"].map({name: idx for idx, name in enumerate(PROBE_ORDER)}).fillna(999)
    rows["label"] = rows["probe"].map(PROBE_LABEL).fillna(rows["probe"])
    rows["component_score"] = np.where(rows["probe_positive"].fillna(True), rows["score"], 1.0 - rows["score"])
    return rows.sort_values(["order", "probe"]).reset_index(drop=True)


def _condition_summary_text(image_row: dict, payload_meta: dict, probe_rows: pd.DataFrame, metric_condition: str) -> str:
    semantic_thr = payload_meta.get("semantic_pass_threshold", 0.58)
    high_thr = payload_meta.get("high_confidence_pass_threshold", 0.72)
    low_thr = payload_meta.get("low_confidence_threshold", 0.52)
    pair_type = str(image_row.get("pair_type") or "object_object")
    if metric_condition in {"c1", "c2"}:
        formula = "Singleton rule: joint correctness = cue presence."
    elif pair_type == "factorized":
        formula = "Factorized rule: joint correctness = avg(content_preserved, factor_applied)."
    else:
        present = [name for name in probe_rows["probe"].tolist() if name in {"a_present", "b_present", "distinct_entities", "both_present", "c1_independent_realization"}]
        formula = (
            "Object-object rule: joint = 0.40 * presence + 0.60 * quality.\n"
            f"presence averages {', '.join(present) if present else 'available positive probes'}.\n"
            "quality is the structural / semantic consistency summary from eval_joint_probes.py."
        )

    pass_flag = image_row.get("semantic_pass")
    high_flag = image_row.get("high_confidence_pass")
    low_flag = image_row.get("low_confidence")
    return (
        f"{formula}\n"
        f"Thresholds: semantic ≥ {semantic_thr:.2f}, high ≥ {high_thr:.2f}, low < {low_thr:.2f}\n"
        f"Flags: semantic_pass={pass_flag} | high_confidence={high_flag} | low_confidence={low_flag}"
    )


def _representative_gate_report(pair_slug: str, seed: int, image_df: pd.DataFrame, blip_df: pd.DataFrame) -> dict:
    report = {
        "pair_slug": pair_slug,
        "seed": seed,
        "singleton_a_prefers_a": None,
        "singleton_b_prefers_b": None,
        "monolithic_exceeds_wrong_singleton_levels": None,
        "monolithic_semantic_pass": None,
        "automatic_gate_pass": None,
        "manual_legibility_review_required": True,
    }

    if not blip_df.empty:
        sub = blip_df[(blip_df["pair_slug"] == pair_slug) & (blip_df["seed"] == seed)]
        by_cond = {row["condition"]: row for _, row in sub.iterrows()}
        row_a = by_cond.get("c1")
        row_b = by_cond.get("c2")
        row_m = by_cond.get("mono")
        if row_a is not None:
            report["singleton_a_prefers_a"] = bool(float(row_a["p_c1"]) > float(row_a["p_c2"]))
        if row_b is not None:
            report["singleton_b_prefers_b"] = bool(float(row_b["p_c2"]) > float(row_b["p_c1"]))
        if row_a is not None and row_b is not None and row_m is not None:
            report["monolithic_exceeds_wrong_singleton_levels"] = bool(
                float(row_m["p_c1"]) > float(row_b["p_c1"]) and float(row_m["p_c2"]) > float(row_a["p_c2"])
            )

    mono_rows = image_df[
        (image_df["pair_slug"] == pair_slug)
        & (image_df["seed"] == seed)
        & (image_df["condition"] == "mono")
    ]
    if not mono_rows.empty:
        report["monolithic_semantic_pass"] = bool(mono_rows.iloc[0].get("semantic_pass"))

    checks = [
        report["singleton_a_prefers_a"],
        report["singleton_b_prefers_b"],
        report["monolithic_exceeds_wrong_singleton_levels"],
        report["monolithic_semantic_pass"],
    ]
    concrete = [flag for flag in checks if flag is not None]
    report["automatic_gate_pass"] = bool(all(concrete)) if concrete else None
    return report


def _condition_payload(
    *,
    pair_dir: Path,
    pair_slug: str,
    condition: str,
    seed: int,
    probe_df: pd.DataFrame,
    image_df: pd.DataFrame,
    payload_meta: dict,
) -> dict:
    metric_condition = CONDITION_TO_METRIC[condition]
    image_rows = image_df[
        (image_df["pair_slug"] == pair_slug)
        & (image_df["seed"] == seed)
        & (image_df["condition"] == metric_condition)
    ]
    if image_rows.empty:
        raise ValueError(f"No image_scores row found for pair={pair_slug} seed={seed} condition={metric_condition}")
    image_row = image_rows.iloc[0].to_dict()

    probe_rows = probe_df[
        (probe_df["pair_slug"] == pair_slug)
        & (probe_df["seed"] == seed)
        & (probe_df["condition"] == metric_condition)
    ].copy()
    if probe_rows.empty:
        raise ValueError(f"No probe_records rows found for pair={pair_slug} seed={seed} condition={metric_condition}")
    probe_rows = _canonical_probe_rows(probe_rows)

    return {
        "condition": condition,
        "metric_condition": metric_condition,
        "display_label": DISPLAY_LABEL[condition],
        "image_path": _decoded_image_path(pair_dir, condition),
        "image_row": image_row,
        "probe_rows": probe_rows,
        "summary_text": _condition_summary_text(image_row, payload_meta, probe_rows, metric_condition),
    }


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def _plot_condition_card(fig, outer_spec, payload: dict, thresholds: tuple[float, float, float]) -> None:
    inner = outer_spec.subgridspec(2, 2, width_ratios=[1.0, 1.6], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.28)
    ax_img = fig.add_subplot(inner[:, 0])
    ax_raw = fig.add_subplot(inner[0, 1])
    ax_summary = fig.add_subplot(inner[1, 1])

    ax_img.imshow(_read_rgb(payload["image_path"]))
    ax_img.set_title(f"{payload['display_label']} endpoint", fontsize=12, fontweight="bold")
    ax_img.axis("off")

    probe_rows = payload["probe_rows"]
    xs = np.arange(len(probe_rows))
    raw_colors = ["#4C956C" if bool(v) else "#C44E52" for v in probe_rows["probe_positive"].tolist()]
    contrib_colors = ["#4C956C" if bool(v) else "#7E62BD" for v in probe_rows["probe_positive"].tolist()]

    ax_raw.bar(xs, probe_rows["score"].astype(float), color=raw_colors, alpha=0.9)
    ax_raw.set_xticks(xs)
    ax_raw.set_xticklabels(probe_rows["label"].tolist(), rotation=45, ha="right", fontsize=8)
    ax_raw.set_ylim(0.0, 1.02)
    ax_raw.set_ylabel('Raw P("yes")')
    ax_raw.set_title("Per-question yes-probability", fontsize=11, fontweight="bold")
    ax_raw.grid(alpha=0.18, axis="y")

    summary_items = [(field, label) for field, label in SUMMARY_FIELDS if payload["image_row"].get(field) is not None and not pd.isna(payload["image_row"].get(field))]
    if summary_items:
        sx = np.arange(len(summary_items))
        sval = [float(payload["image_row"][field]) for field, _ in summary_items]
        scolors = [SUMMARY_COLORS[field] for field, _ in summary_items]
        ax_summary.bar(sx, sval, color=scolors, alpha=0.92)
        ax_summary.set_xticks(sx)
        ax_summary.set_xticklabels([label for _, label in summary_items], rotation=25, ha="right", fontsize=8.5)
        ax_summary.set_ylim(0.0, 1.02)
        ax_summary.set_ylabel("Summary score")
        ax_summary.set_title("Score summary used downstream", fontsize=11, fontweight="bold")
        ax_summary.grid(alpha=0.18, axis="y")
    else:
        ax_summary.text(0.5, 0.5, "No summary scores available", ha="center", va="center", transform=ax_summary.transAxes)
        ax_summary.set_xticks([])
        ax_summary.set_yticks([])

    low_thr, sem_thr, high_thr = thresholds
    for ax in (ax_raw, ax_summary):
        ax.axhline(low_thr, color="#9C9C9C", linestyle=":", linewidth=1.0, alpha=0.9)
        ax.axhline(sem_thr, color="#A67C00", linestyle="--", linewidth=1.0, alpha=0.9)
        ax.axhline(high_thr, color="#2F6DB0", linestyle=":", linewidth=1.0, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_summary.text(
        1.02,
        0.98,
        payload["summary_text"],
        transform=ax_summary.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color="#2A2F36",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#F7F8FB",
            "edgecolor": "#D7DEE8",
            "linewidth": 0.9,
        },
    )


def render_probe_explainer_png(
    *,
    pair_dir: Path,
    pair_slug: str,
    seed: int,
    condition_payloads: list[dict],
    payload_meta: dict,
    gate_report: dict | None,
    out_path: Path,
    dpi: int,
) -> None:
    n = len(condition_payloads)
    fig = plt.figure(figsize=(8.2 * n, 8.0), facecolor="white")
    outer = fig.add_gridspec(1, n, left=0.03, right=0.97, top=0.88, bottom=0.08, wspace=0.22)
    thresholds = (
        float(payload_meta.get("low_confidence_threshold", 0.52)),
        float(payload_meta.get("semantic_pass_threshold", 0.58)),
        float(payload_meta.get("high_confidence_pass_threshold", 0.72)),
    )

    for idx, payload in enumerate(condition_payloads):
        _plot_condition_card(fig, outer[idx], payload, thresholds)

    title = f"{pair_slug} — representative pair only"
    subtitle = "Pair-type-aware joint-probe explainer comparison"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=16, fontweight="bold", y=0.975)
    if gate_report:
        fig.text(
            0.5,
            0.02,
            (
                "Representative gate "
                f"(automatic) = {gate_report.get('automatic_gate_pass')}; "
                "manual legibility review still required."
            ),
            ha="center",
            va="bottom",
            fontsize=9,
            color="#4A5663",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _write_artifacts(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "probe_explainer_payload.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()
    requested_conditions = list(args.conditions)
    if not requested_conditions:
        requested_conditions = [args.condition] if args.condition else ["monolithic", "poe"]

    data_dir = Path(args.data_dir)
    pair_dir = _resolve_pair_dir(data_dir, args.pair, seed=args.seed)
    metrics_root = _resolve_metrics_dir(data_dir, args.metrics_dir, pair_dir, args.seed)
    probe_df, image_df, payload_meta = _load_probe_payload(metrics_root)
    blip_df = _load_optional_blip_df(metrics_root)
    pair_slug = Path(args.pair).name

    condition_payloads = [
        _condition_payload(
            pair_dir=pair_dir,
            pair_slug=pair_slug,
            condition=condition,
            seed=args.seed,
            probe_df=probe_df,
            image_df=image_df,
            payload_meta=payload_meta,
        )
        for condition in requested_conditions
    ]

    gate_report = _representative_gate_report(pair_slug, args.seed, image_df, blip_df)
    output_path = Path(args.out) if args.out else DEFAULT_OUTPUT_DIR / f"{'_vs_'.join(requested_conditions)}_probe_explainer.png"
    render_probe_explainer_png(
        pair_dir=pair_dir,
        pair_slug=pair_slug,
        seed=args.seed,
        condition_payloads=condition_payloads,
        payload_meta=payload_meta,
        gate_report=gate_report,
        out_path=output_path,
        dpi=args.dpi,
    )
    print(f"Saved -> {output_path}")
    print(f"Representative gate: {json.dumps(gate_report, indent=2)}")

    if args.output_dir:
        export_payload = {
            "pair_slug": pair_slug,
            "seed": args.seed,
            "conditions": requested_conditions,
            "metrics_root": str(metrics_root),
            "gate_report": gate_report,
            "condition_payloads": [
                {
                    "condition": payload["condition"],
                    "metric_condition": payload["metric_condition"],
                    "display_label": payload["display_label"],
                    "image_path": str(payload["image_path"]),
                    "image_row": payload["image_row"],
                    "probe_rows": payload["probe_rows"].to_dict(orient="records"),
                    "summary_text": payload["summary_text"],
                }
                for payload in condition_payloads
            ],
        }
        _write_artifacts(Path(args.output_dir), export_payload)
        print(f"Saved artifacts -> {args.output_dir}")


if __name__ == "__main__":
    main()
