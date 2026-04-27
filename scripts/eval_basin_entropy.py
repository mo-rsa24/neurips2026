#!/usr/bin/env python3
"""
Semantic basin cluster entropy.

Two clustering modes:

  --mode local  (default, recommended for paper)
    For each pair, cluster only its own ~25 embeddings (5 seeds × up to 5 conditions)
    locally. Basin assignments are defined within the pair's own semantic neighbourhood.
    This is the primary mode for per-pair wrong-basin rate and cluster overlap, because
    global cluster boundaries are dominated by cross-pair semantic variation (animals vs
    objects vs scenes) rather than within-pair PoE instability.

  --mode global
    Cluster all embeddings jointly across all pairs, seeds, and conditions. Useful as a
    corpus-level sanity check but less meaningful for per-pair failure analysis.

Metrics per pair:
  entropy_mono       — Shannon entropy of monolithic cluster assignments across seeds
  entropy_poe        — Shannon entropy of PoE cluster assignments across seeds
  entropy_delta      — entropy_poe - entropy_mono  (positive = PoE more metastable)
  cluster_overlap    — fraction of seeds where mono and PoE land in the same cluster
  wrong_basin_rate   — fraction of PoE seeds NOT in the monolithic majority cluster
                       (local mode only; None in global mode)

Theoretical interpretation:
  When g_{12,t} ≈ 0: mono and PoE are drawn to the same basin → entropy_delta ≈ 0,
    cluster_overlap ≈ 1, wrong_basin_rate ≈ 0.
  When g_{12,t} is large: PoE hovers near a basin boundary → seeds tip into different
    clusters → high entropy_poe, positive entropy_delta, low cluster_overlap, high
    wrong_basin_rate.

Usage
-----
python scripts/eval_basin_entropy.py \\
    --embeddings  results/sdxl_pilot_bundle/metrics/clip_embeddings.npy \\
    --index       results/sdxl_pilot_bundle/metrics/clip_embeddings_index.json \\
    --output      results/sdxl_pilot_bundle/metrics/basin_entropy.json \\
    [--mode local]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Clustering helpers
# ---------------------------------------------------------------------------

def _import_sklearn() -> None:
    try:
        import sklearn  # noqa: F401
    except ImportError:
        sys.exit("sklearn is required: pip install scikit-learn")


def _fit_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    return km.fit_predict(X)


def _fit_kmeans_best_k(
    X: np.ndarray,
    k_range: range,
    random_state: int = 42,
) -> tuple[np.ndarray, int, float]:
    """Fit k-means over a range of k; return (labels, best_k, best_silhouette)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    best_k = k_range.start
    best_score = -2.0
    best_labels: np.ndarray | None = None

    for k in k_range:
        if k >= len(X):
            break
        labels = _fit_kmeans(X, k, random_state)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(
            X, labels,
            sample_size=min(2000, len(X)),
            random_state=random_state,
        )
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    if best_labels is None:
        best_labels = _fit_kmeans(X, k_range.start, random_state)
        best_k = k_range.start
        best_score = -1.0

    return best_labels, best_k, best_score


def _shannon_entropy(assignments: list[int], n_clusters: int) -> float:
    """Shannon entropy over n_clusters bins."""
    if not assignments:
        return 0.0
    counts = np.bincount(assignments, minlength=n_clusters).astype(float)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def _majority_cluster(labels: list[int]) -> int | None:
    """Return the most frequent cluster label, or None if list is empty."""
    if not labels:
        return None
    return int(np.bincount(labels).argmax())


# ---------------------------------------------------------------------------
# Per-pair record construction (shared by both modes)
# ---------------------------------------------------------------------------

def _build_pair_record(
    pair_meta: dict,
    mono_labels: list[int],
    poe_labels: list[int],
    c1_labels: list[int],
    c2_labels: list[int],
    common_seeds_mono: list[int],
    common_seeds_poe: list[int],
    cluster_by_key: dict,
    pair_slug: str,
    n_clusters: int,
    mode: str,
) -> dict:
    entropy_mono = _shannon_entropy(mono_labels, n_clusters)
    entropy_poe = _shannon_entropy(poe_labels, n_clusters)
    entropy_delta = entropy_poe - entropy_mono

    # Cluster overlap: fraction of seeds where mono and PoE share the same cluster
    common_seeds = sorted(set(common_seeds_mono) & set(common_seeds_poe))
    if common_seeds:
        overlap_count = sum(
            1 for s in common_seeds
            if cluster_by_key.get((pair_slug, "mono", s)) == cluster_by_key.get((pair_slug, "poe", s))
        )
        cluster_overlap = overlap_count / len(common_seeds)
    else:
        cluster_overlap = None

    # Wrong-basin rate: fraction of PoE seeds NOT in the monolithic majority cluster
    # Only meaningful in local mode where the majority cluster is the joint-concept basin
    wrong_basin_rate: float | None = None
    if mode == "local" and mono_labels and poe_labels:
        mono_majority = _majority_cluster(mono_labels)
        if mono_majority is not None and poe_labels:
            wrong = sum(1 for lbl in poe_labels if lbl != mono_majority)
            wrong_basin_rate = wrong / len(poe_labels)

    return {
        **pair_meta,
        "entropy_mono": entropy_mono,
        "entropy_poe": entropy_poe,
        "entropy_delta": entropy_delta,
        "cluster_overlap": cluster_overlap,
        "wrong_basin_rate": wrong_basin_rate,
        "entropy_c1": _shannon_entropy(c1_labels, n_clusters) if c1_labels else None,
        "entropy_c2": _shannon_entropy(c2_labels, n_clusters) if c2_labels else None,
        "n_seeds_mono": len(mono_labels),
        "n_seeds_poe": len(poe_labels),
        "mono_cluster_labels": mono_labels,
        "poe_cluster_labels": poe_labels,
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Local mode: cluster each pair's embeddings independently
# ---------------------------------------------------------------------------

def _local_k_for_pair(n_images: int, min_k: int, max_k: int) -> range:
    """Return a sensible k search range for a pair with n_images embeddings."""
    # With ~25 images per pair, silhouette search over 2–6 is stable
    lo = max(2, min(min_k, n_images // 4))
    hi = max(lo + 1, min(max_k, n_images // 3))
    return range(lo, hi + 1)


def compute_basin_entropy_local(
    embeddings: np.ndarray,
    index: list[dict],
    min_k: int,
    max_k: int,
) -> tuple[list[dict], dict]:
    """Per-pair local clustering.

    For each pair, clusters only its own embeddings. Basin labels are local
    to that pair, so cluster 0 in pair A has no relation to cluster 0 in pair B.
    This is the correct mode for per-pair wrong-basin rate.
    """
    _import_sklearn()

    # Group row indices by pair_slug
    rows_by_pair: dict[str, list[int]] = defaultdict(list)
    for row_idx, entry in enumerate(index):
        rows_by_pair[entry["pair_slug"]].append(row_idx)

    # Also collect metadata and seed/condition structure
    pair_meta_map: dict[str, dict] = {}
    seeds_by_pair_cond: dict[tuple[str, str], list[int]] = defaultdict(list)
    for entry in index:
        slug = entry["pair_slug"]
        if slug not in pair_meta_map:
            pair_meta_map[slug] = {
                "pair_slug": slug,
                "taxonomy_group_key": entry.get("taxonomy_group_key"),
                "c1": entry.get("c1"),
                "c2": entry.get("c2"),
            }
        seeds_by_pair_cond[(slug, entry["condition"])].append(entry["seed"])

    results = []
    pair_k_map: dict[str, int] = {}

    for pair_slug in sorted(rows_by_pair):
        row_indices = rows_by_pair[pair_slug]
        X_pair = embeddings[row_indices]
        n = len(X_pair)

        k_range = _local_k_for_pair(n, min_k, max_k)
        if k_range.start >= n:
            # Too few images to cluster meaningfully; assign all to cluster 0
            local_labels = np.zeros(n, dtype=int)
            best_k = 1
        else:
            local_labels, best_k, _ = _fit_kmeans_best_k(X_pair, k_range)

        pair_k_map[pair_slug] = best_k

        # Build local lookup: (pair_slug, condition, seed) → local cluster label
        cluster_by_key: dict[tuple[str, str, int], int] = {}
        for local_idx, global_row in enumerate(row_indices):
            entry = index[global_row]
            key = (entry["pair_slug"], entry["condition"], entry["seed"])
            cluster_by_key[key] = int(local_labels[local_idx])

        def _labels_for(cond: str) -> list[int]:
            return [
                cluster_by_key[(pair_slug, cond, s)]
                for s in seeds_by_pair_cond.get((pair_slug, cond), [])
                if (pair_slug, cond, s) in cluster_by_key
            ]

        mono_labels = _labels_for("mono")
        poe_labels = _labels_for("poe")
        c1_labels = _labels_for("c1")
        c2_labels = _labels_for("c2")

        rec = _build_pair_record(
            pair_meta=pair_meta_map[pair_slug],
            mono_labels=mono_labels,
            poe_labels=poe_labels,
            c1_labels=c1_labels,
            c2_labels=c2_labels,
            common_seeds_mono=seeds_by_pair_cond.get((pair_slug, "mono"), []),
            common_seeds_poe=seeds_by_pair_cond.get((pair_slug, "poe"), []),
            cluster_by_key=cluster_by_key,
            pair_slug=pair_slug,
            n_clusters=best_k,
            mode="local",
        )
        results.append(rec)

    meta = {
        "mode": "local",
        "n_embeddings": len(embeddings),
        "n_pairs": len(results),
        "pair_k_values": pair_k_map,
    }
    return results, meta


# ---------------------------------------------------------------------------
# Global mode: one clustering over all embeddings
# ---------------------------------------------------------------------------

def compute_basin_entropy_global(
    embeddings: np.ndarray,
    index: list[dict],
    n_clusters: int | None,
    min_k: int,
    max_k: int,
) -> tuple[list[dict], dict]:
    """Global clustering across all pairs."""
    _import_sklearn()
    print(f"Embedding matrix shape: {embeddings.shape}")

    if n_clusters is not None:
        labels = _fit_kmeans(embeddings, n_clusters)
        best_k = n_clusters
        silhouette = float("nan")
        print(f"Using fixed k={n_clusters}")
    else:
        k_range = range(min_k, max_k + 1)
        print(f"Selecting best k in {list(k_range)} by silhouette score ...")
        labels, best_k, silhouette = _fit_kmeans_best_k(embeddings, k_range)
        print(f"Best k={best_k}, silhouette={silhouette:.4f}")

    cluster_by_key: dict[tuple[str, str, int], int] = {}
    for entry, label in zip(index, labels):
        key = (entry["pair_slug"], entry["condition"], entry["seed"])
        cluster_by_key[key] = int(label)

    pair_meta_map: dict[str, dict] = {}
    seeds_by_pair_cond: dict[tuple[str, str], list[int]] = defaultdict(list)
    for entry in index:
        slug = entry["pair_slug"]
        if slug not in pair_meta_map:
            pair_meta_map[slug] = {
                "pair_slug": slug,
                "taxonomy_group_key": entry.get("taxonomy_group_key"),
                "c1": entry.get("c1"),
                "c2": entry.get("c2"),
            }
        seeds_by_pair_cond[(slug, entry["condition"])].append(entry["seed"])

    results = []
    for pair_slug in sorted(pair_meta_map):
        def _labels_for(cond: str) -> list[int]:
            return [
                cluster_by_key[(pair_slug, cond, s)]
                for s in seeds_by_pair_cond.get((pair_slug, cond), [])
                if (pair_slug, cond, s) in cluster_by_key
            ]

        mono_labels = _labels_for("mono")
        poe_labels = _labels_for("poe")
        c1_labels = _labels_for("c1")
        c2_labels = _labels_for("c2")

        rec = _build_pair_record(
            pair_meta=pair_meta_map[pair_slug],
            mono_labels=mono_labels,
            poe_labels=poe_labels,
            c1_labels=c1_labels,
            c2_labels=c2_labels,
            common_seeds_mono=seeds_by_pair_cond.get((pair_slug, "mono"), []),
            common_seeds_poe=seeds_by_pair_cond.get((pair_slug, "poe"), []),
            cluster_by_key=cluster_by_key,
            pair_slug=pair_slug,
            n_clusters=best_k,
            mode="global",
        )
        results.append(rec)

    meta = {
        "mode": "global",
        "best_k": best_k,
        "silhouette": silhouette if np.isfinite(silhouette) else None,
        "n_embeddings": len(embeddings),
        "n_pairs": len(results),
    }
    return results, meta


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_group_summary(results: list[dict]) -> None:
    try:
        from taxonomy_manifest import GROUP_ORDER, GROUP_LABEL_BY_KEY
    except ImportError:
        GROUP_ORDER = sorted({r.get("taxonomy_group_key", "unknown") for r in results})
        GROUP_LABEL_BY_KEY = {}

    group_data: dict[str, list[dict]] = defaultdict(list)
    for rec in results:
        gkey = rec.get("taxonomy_group_key") or "unknown"
        group_data[gkey].append(rec)

    ordered = [k for k in GROUP_ORDER if k in group_data]
    for k in sorted(group_data):
        if k not in ordered:
            ordered.append(k)

    mode = results[0].get("mode", "?") if results else "?"
    has_wrong_basin = any(r.get("wrong_basin_rate") is not None for r in results)

    header = f"  {'Group':<50}  {'N':>4}  {'H(poe)':>8}  {'H(mono)':>8}  {'ΔH':>8}  {'Overlap':>8}"
    if has_wrong_basin:
        header += f"  {'WrongBasin':>10}"
    print(f"\nBasin Entropy — Group Summary  (mode={mode})")
    print(header)
    print("  " + "-" * (110 if has_wrong_basin else 100))

    for gkey in ordered:
        recs = group_data[gkey]
        label = GROUP_LABEL_BY_KEY.get(gkey, gkey)
        h_poe = np.mean([r["entropy_poe"] for r in recs])
        h_mono = np.mean([r["entropy_mono"] for r in recs])
        delta = np.mean([r["entropy_delta"] for r in recs])
        overlaps = [r["cluster_overlap"] for r in recs if r["cluster_overlap"] is not None]
        ov_str = f"{np.mean(overlaps):.3f}" if overlaps else "   N/A"
        row = f"  {label:<50}  {len(recs):>4}  {h_poe:>8.4f}  {h_mono:>8.4f}  {delta:>8.4f}  {ov_str:>8}"
        if has_wrong_basin:
            wbr = [r["wrong_basin_rate"] for r in recs if r.get("wrong_basin_rate") is not None]
            wb_str = f"{np.mean(wbr):.3f}" if wbr else "   N/A"
            row += f"  {wb_str:>10}"
        print(row)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", required=True,
                   help="clip_embeddings.npy from eval_clip_semantic_gap.py --save-embeddings")
    p.add_argument("--index", required=True,
                   help="clip_embeddings_index.json produced alongside embeddings")
    p.add_argument("--output", required=True,
                   help="Output JSON path for basin_entropy.json")
    p.add_argument("--mode", choices=["local", "global"], default="local",
                   help="local: cluster per-pair (default, primary); global: cluster all jointly")
    p.add_argument("--n-clusters", type=int, default=None,
                   help="Fixed k (global mode only). If omitted, chosen by silhouette.")
    p.add_argument("--min-k", type=int, default=2,
                   help="Minimum k for silhouette search (default: 2)")
    p.add_argument("--max-k", type=int, default=6,
                   help="Maximum k for silhouette search in local mode (default: 6); "
                        "use larger values (e.g. 20) for global mode")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    emb_path = Path(args.embeddings).expanduser().resolve()
    idx_path = Path(args.index).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()

    if not emb_path.exists():
        sys.exit(f"Embeddings file not found: {emb_path}")
    if not idx_path.exists():
        sys.exit(f"Index file not found: {idx_path}")

    embeddings = np.load(str(emb_path)).astype(np.float32)
    index = json.loads(idx_path.read_text())
    print(f"Loaded {len(index)} index entries, embeddings shape {embeddings.shape}")

    if len(embeddings) != len(index):
        sys.exit(f"Mismatch: {len(embeddings)} embeddings vs {len(index)} index entries")

    if args.mode == "local":
        print(f"Running local per-pair clustering (min_k={args.min_k}, max_k={args.max_k})")
        results, cluster_meta = compute_basin_entropy_local(
            embeddings=embeddings,
            index=index,
            min_k=args.min_k,
            max_k=args.max_k,
        )
    else:
        print(f"Running global clustering (n_clusters={args.n_clusters}, "
              f"min_k={args.min_k}, max_k={args.max_k})")
        results, cluster_meta = compute_basin_entropy_global(
            embeddings=embeddings,
            index=index,
            n_clusters=args.n_clusters,
            min_k=args.min_k,
            max_k=args.max_k,
        )

    print_group_summary(results)

    payload = {"meta": cluster_meta, "records": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {len(results)} pair records to {out_path}")


if __name__ == "__main__":
    main()
