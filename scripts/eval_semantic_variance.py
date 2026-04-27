#!/usr/bin/env python3
"""
Semantic variance asymmetry ratio.

Measures how much more variable PoE's outputs are than monolithic outputs
across seeds, in CLIP semantic space. High ratio = PoE is metastable.

Two computation paths:

  Scalar proxy (always available):
    Uses joint_coverage from clip_semantic_gap.json as a 1-D position proxy.
    variance_ratio = Var(joint_coverage | poe) / Var(joint_coverage | mono)

  Full-space covariance (when --embeddings and --index are provided):
    Uses trace of the cross-seed covariance matrix in 768-dim CLIP space.
    trace_cov_ratio = tr(Cov(poe_embeddings)) / tr(Cov(mono_embeddings))
    This is the correct multivariate generalisation; captures dispersion
    in all semantic directions, not just the joint_coverage projection axis.

Output record fields:
  pair_slug, taxonomy_group_key, c1, c2
  var_mono          — seed-variance of joint_coverage (mono), scalar proxy
  var_poe           — seed-variance of joint_coverage (poe), scalar proxy
  var_mono_abs      — same as var_mono (absolute, not normalized)
  var_poe_abs       — same as var_poe (absolute, not normalized)
  variance_ratio    — var_poe / var_mono  (scalar proxy)
  mean_mono_coverage, mean_poe_coverage
  std_mono_coverage, std_poe_coverage
  n_seeds_mono, n_seeds_poe
  trace_cov_mono    — tr(Cov) in full CLIP space (mono), if embeddings provided
  trace_cov_poe     — tr(Cov) in full CLIP space (poe), if embeddings provided
  trace_cov_ratio   — trace_cov_poe / trace_cov_mono, if embeddings provided
  ambiguous_pair    — True when both var_mono_abs and var_poe_abs are high AND
                      variance_ratio is near 1 (legitimately multi-modal pair)

Usage
-----
# Scalar proxy only:
python scripts/eval_semantic_variance.py \\
    --input  results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json \\
    --output results/sdxl_pilot_bundle/metrics/semantic_variance.json

# Full-space covariance (recommended):
python scripts/eval_semantic_variance.py \\
    --input      results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json \\
    --embeddings results/sdxl_pilot_bundle/metrics/clip_embeddings.npy \\
    --index      results/sdxl_pilot_bundle/metrics/clip_embeddings_index.json \\
    --output     results/sdxl_pilot_bundle/metrics/semantic_variance.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Thresholds for ambiguous-pair flag
# ---------------------------------------------------------------------------

# A pair is flagged as potentially ambiguous (not a PoE failure) when:
#  - variance_ratio is near 1  (ratio < this threshold)
#  - both absolute variances are above a corpus-relative threshold
_RATIO_NEAR_ONE = 1.5          # ratio below this → PoE not much more variable than mono
_HIGH_ABS_VAR_QUANTILE = 0.75  # absolute variance above this corpus quantile → both are high


# ---------------------------------------------------------------------------
# Scalar proxy computation
# ---------------------------------------------------------------------------

def compute_scalar_variance(records: list[dict]) -> dict[str, dict]:
    """
    Returns a dict keyed by pair_slug with:
      var_mono, var_poe, mean_mono_coverage, mean_poe_coverage,
      std_mono_coverage, std_poe_coverage, n_seeds_mono, n_seeds_poe,
      taxonomy_group_key, c1, c2
    """
    coverage: dict[tuple[str, str], list[float]] = defaultdict(list)
    meta_by_pair: dict[str, dict] = {}

    for rec in records:
        cond = rec.get("condition", "")
        if cond == "_mono_poe_gap":
            continue
        jc = rec.get("joint_coverage")
        if jc is None:
            continue
        pair_slug = rec["pair_slug"]
        coverage[(pair_slug, cond)].append(float(jc))
        if pair_slug not in meta_by_pair:
            meta_by_pair[pair_slug] = {
                "pair_slug": pair_slug,
                "taxonomy_group_key": rec.get("taxonomy_group_key"),
                "c1": rec.get("c1"),
                "c2": rec.get("c2"),
            }

    results: dict[str, dict] = {}
    for pair_slug, meta in sorted(meta_by_pair.items()):
        mono_vals = coverage.get((pair_slug, "mono"), [])
        poe_vals = coverage.get((pair_slug, "poe"), [])

        if len(mono_vals) < 2 or len(poe_vals) < 2:
            continue

        var_mono = float(np.var(mono_vals, ddof=1))
        var_poe = float(np.var(poe_vals, ddof=1))

        if var_mono < 1e-9:
            variance_ratio = float("inf") if var_poe > 1e-9 else 1.0
        else:
            variance_ratio = var_poe / var_mono

        results[pair_slug] = {
            **meta,
            "var_mono": var_mono,
            "var_poe": var_poe,
            "var_mono_abs": var_mono,
            "var_poe_abs": var_poe,
            "variance_ratio": variance_ratio if np.isfinite(variance_ratio) else None,
            "mean_mono_coverage": float(np.mean(mono_vals)),
            "mean_poe_coverage": float(np.mean(poe_vals)),
            "std_mono_coverage": float(np.std(mono_vals, ddof=1)),
            "std_poe_coverage": float(np.std(poe_vals, ddof=1)),
            "n_seeds_mono": len(mono_vals),
            "n_seeds_poe": len(poe_vals),
            # full-space fields, filled in if embeddings are available
            "trace_cov_mono": None,
            "trace_cov_poe": None,
            "trace_cov_ratio": None,
        }

    return results


# ---------------------------------------------------------------------------
# Full-space trace-of-covariance computation
# ---------------------------------------------------------------------------

def compute_trace_covariance(
    embeddings: np.ndarray,
    index: list[dict],
) -> dict[str, dict]:
    """
    For each (pair_slug, condition), gather cross-seed embedding matrix and
    compute trace of the sample covariance matrix = sum of per-dimension variances.

    Returns dict keyed by pair_slug:
      trace_cov_mono, trace_cov_poe, trace_cov_ratio
    """
    # Group embeddings by (pair_slug, condition)
    embs_by_pair_cond: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for row_idx, entry in enumerate(index):
        key = (entry["pair_slug"], entry["condition"])
        embs_by_pair_cond[key].append(embeddings[row_idx])

    pair_slugs = sorted({e["pair_slug"] for e in index})
    results: dict[str, dict] = {}

    for pair_slug in pair_slugs:
        mono_embs = embs_by_pair_cond.get((pair_slug, "mono"), [])
        poe_embs = embs_by_pair_cond.get((pair_slug, "poe"), [])

        if len(mono_embs) < 2 or len(poe_embs) < 2:
            continue

        # Stack to (N, D) matrices
        M_mono = np.stack(mono_embs, axis=0).astype(np.float64)
        M_poe = np.stack(poe_embs, axis=0).astype(np.float64)

        # Trace of sample covariance = sum of per-dimension sample variances
        trace_cov_mono = float(np.var(M_mono, axis=0, ddof=1).sum())
        trace_cov_poe = float(np.var(M_poe, axis=0, ddof=1).sum())

        if trace_cov_mono < 1e-12:
            trace_cov_ratio = float("inf") if trace_cov_poe > 1e-12 else 1.0
        else:
            trace_cov_ratio = trace_cov_poe / trace_cov_mono

        results[pair_slug] = {
            "trace_cov_mono": trace_cov_mono,
            "trace_cov_poe": trace_cov_poe,
            "trace_cov_ratio": trace_cov_ratio if np.isfinite(trace_cov_ratio) else None,
        }

    return results


# ---------------------------------------------------------------------------
# Ambiguous-pair flagging
# ---------------------------------------------------------------------------

def _flag_ambiguous_pairs(records: list[dict]) -> list[dict]:
    """
    Flag pairs where both methods are legitimately multi-modal.

    A pair is ambiguous when:
      - variance_ratio is near 1 (PoE not substantially more variable than mono)
      - both var_mono_abs and var_poe_abs are in the top quartile of their
        respective corpus distributions (both methods are genuinely variable)

    These are NOT PoE failures — they are pairs with multiple valid joint
    realizations.  They should not be counted as instability evidence.
    """
    mono_abs_vals = [r["var_mono_abs"] for r in records if r.get("var_mono_abs") is not None]
    poe_abs_vals = [r["var_poe_abs"] for r in records if r.get("var_poe_abs") is not None]

    if not mono_abs_vals or not poe_abs_vals:
        for r in records:
            r["ambiguous_pair"] = False
        return records

    mono_threshold = float(np.quantile(mono_abs_vals, _HIGH_ABS_VAR_QUANTILE))
    poe_threshold = float(np.quantile(poe_abs_vals, _HIGH_ABS_VAR_QUANTILE))

    for rec in records:
        ratio = rec.get("variance_ratio")
        v_mono = rec.get("var_mono_abs")
        v_poe = rec.get("var_poe_abs")
        ambiguous = (
            ratio is not None
            and ratio < _RATIO_NEAR_ONE
            and v_mono is not None and v_mono > mono_threshold
            and v_poe is not None and v_poe > poe_threshold
        )
        rec["ambiguous_pair"] = bool(ambiguous)

    return records


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_group_summary(records: list[dict]) -> None:
    try:
        from taxonomy_manifest import GROUP_ORDER, GROUP_LABEL_BY_KEY
    except ImportError:
        GROUP_ORDER = sorted({r.get("taxonomy_group_key", "unknown") for r in records})
        GROUP_LABEL_BY_KEY = {}

    group_data: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        gkey = rec.get("taxonomy_group_key") or "unknown"
        group_data[gkey].append(rec)

    ordered = [k for k in GROUP_ORDER if k in group_data]
    for k in sorted(group_data):
        if k not in ordered:
            ordered.append(k)

    has_trace = any(r.get("trace_cov_ratio") is not None for r in records)

    print("\nVariance Asymmetry — Group Summary")
    header = f"  {'Group':<50}  {'N':>4}  {'Ratio(scalar)':>13}  {'VarMono(abs)':>12}  {'VarPoE(abs)':>11}"
    if has_trace:
        header += f"  {'Ratio(trace)':>12}"
    print(header)
    print("  " + "-" * (110 if has_trace else 95))

    for gkey in ordered:
        recs = group_data[gkey]
        label = GROUP_LABEL_BY_KEY.get(gkey, gkey)
        ratios = [r["variance_ratio"] for r in recs if r.get("variance_ratio") is not None]
        v_mono = [r["var_mono_abs"] for r in recs if r.get("var_mono_abs") is not None]
        v_poe = [r["var_poe_abs"] for r in recs if r.get("var_poe_abs") is not None]
        ratio_str = f"{np.mean(ratios):.3f}" if ratios else "   N/A"
        vm_str = f"{np.mean(v_mono):.5f}" if v_mono else "      N/A"
        vp_str = f"{np.mean(v_poe):.5f}" if v_poe else "     N/A"
        row = f"  {label:<50}  {len(recs):>4}  {ratio_str:>13}  {vm_str:>12}  {vp_str:>11}"
        if has_trace:
            trace_ratios = [r["trace_cov_ratio"] for r in recs if r.get("trace_cov_ratio") is not None]
            tr_str = f"{np.mean(trace_ratios):.3f}" if trace_ratios else "       N/A"
            row += f"  {tr_str:>12}"
        print(row)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True,
                   help="clip_semantic_gap.json from eval_clip_semantic_gap.py")
    p.add_argument("--output", required=True,
                   help="Output JSON path for semantic_variance.json")
    p.add_argument("--embeddings", default=None,
                   help="Optional: clip_embeddings.npy for full-space trace-of-covariance")
    p.add_argument("--index", default=None,
                   help="Optional: clip_embeddings_index.json (required if --embeddings is set)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        sys.exit(f"Input not found: {input_path}")

    records_raw = json.loads(input_path.read_text())
    print(f"Loaded {len(records_raw)} records from {input_path}")

    # Scalar proxy (always computed)
    scalar_results = compute_scalar_variance(records_raw)
    print(f"Computed scalar variance for {len(scalar_results)} pairs")

    # Full-space trace-of-covariance (optional)
    trace_results: dict[str, dict] = {}
    if args.embeddings:
        if not args.index:
            sys.exit("--index is required when --embeddings is set.")
        emb_path = Path(args.embeddings).expanduser().resolve()
        idx_path = Path(args.index).expanduser().resolve()
        if not emb_path.exists():
            sys.exit(f"Embeddings file not found: {emb_path}")
        if not idx_path.exists():
            sys.exit(f"Index file not found: {idx_path}")
        embeddings = np.load(str(emb_path)).astype(np.float32)
        index = json.loads(idx_path.read_text())
        print(f"Computing trace-of-covariance in {embeddings.shape[1]}-dim CLIP space ...")
        trace_results = compute_trace_covariance(embeddings, index)
        print(f"  Computed trace covariance for {len(trace_results)} pairs")

    # Merge
    final_records = []
    for pair_slug, rec in scalar_results.items():
        if pair_slug in trace_results:
            rec.update(trace_results[pair_slug])
        final_records.append(rec)

    # Flag ambiguous pairs
    final_records = _flag_ambiguous_pairs(final_records)
    n_ambiguous = sum(1 for r in final_records if r.get("ambiguous_pair"))
    if n_ambiguous:
        print(f"  Flagged {n_ambiguous} pairs as potentially ambiguous "
              f"(high variance in both mono and PoE, ratio near 1)")

    print_group_summary(final_records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_records, indent=2))
    print(f"Wrote {len(final_records)} records to {output_path}")


if __name__ == "__main__":
    main()
