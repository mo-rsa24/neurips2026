"""Score method outputs against the canonical joint-probe and BLIP-VQA evaluators.

We do not reimplement the probes — we *call* the existing
``scripts/eval_joint_probes.py`` and ``scripts/eval_blip_vqa.py`` with a
synthesized data root that contains the new method's images organized under
the same per-pair-seed convention the probes already understand.

Strategy:

1. For each method run dir (e.g. ``$RUN/m2_replace/pairs/<pair>/seed_<n>/m2_replace.png``),
   create a sibling ``--probe-input`` directory that mirrors the original
   pilot layout but where the ``poe.png`` / ``monolithic.png`` slot is
   replaced by the method's image.
2. Invoke the existing scripts via ``subprocess`` with that synthesized root.
3. Copy / parse the resulting JSON outputs into the method run dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from prototypes.spatial_interaction_sdxl.config import RunConfig
from prototypes.spatial_interaction_sdxl.diagnostics.shared import ensure_dir, write_json
from prototypes.spatial_interaction_sdxl.runtime import discover_pilot_pair_seeds


@dataclass
class MethodImagePair:
    pair_slug: str
    seed: int
    taxonomy_group_key: str
    method_image_path: Path
    method_label: str
    pair_dir: Path  # source pair dir in the original pilot


def _candidate_image(pair_dir: Path, method_label: str) -> Path | None:
    """Find the decoded image for a method label inside a pair-seed dir.

    We accept any of:
      - ``<pair_dir>/<label>.png``
      - ``<pair_dir>/m2_replace.png`` etc.
    """
    direct = pair_dir / f"{method_label}.png"
    if direct.exists():
        return direct
    for child in pair_dir.glob("*.png"):
        if child.stem == method_label:
            return child
    return None


def discover_method_images(method_run_dir: Path, *, method_label: str, pilot_dir: Path) -> list[MethodImagePair]:
    """Walk the method run dir and pair its outputs against the pilot."""
    pilot = {(c.pair_slug, c.seed): c for c in discover_pilot_pair_seeds(pilot_dir)}
    pairs_root = method_run_dir / "pairs"
    out: list[MethodImagePair] = []
    if not pairs_root.exists():
        return out
    for pair_dir in pairs_root.iterdir():
        if not pair_dir.is_dir():
            continue
        for seed_dir in pair_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            cand = _candidate_image(seed_dir, method_label)
            if cand is None:
                continue
            cell = pilot.get((pair_dir.name, seed))
            if cell is None:
                continue
            out.append(
                MethodImagePair(
                    pair_slug=cell.pair_slug,
                    seed=cell.seed,
                    taxonomy_group_key=cell.taxonomy_group_key,
                    method_image_path=cand,
                    method_label=method_label,
                    pair_dir=cell.pair_dir,
                )
            )
    return out


def _materialize_probe_input(
    *,
    method_run_dir: Path,
    method_label: str,
    pilot_dir: Path,
    probe_label_in_pilot: str = "poe",
) -> Path:
    """Create a directory tree that the probes can consume.

    Each pair-seed dir is a *clone* of the pilot pair-seed dir except that
    ``<probe_label_in_pilot>.png`` is replaced by the method's image. We
    use symlinks for the unaffected files to avoid duplicating data.
    """
    probe_input = method_run_dir / "probe_input"
    if probe_input.exists():
        shutil.rmtree(probe_input)
    ensure_dir(probe_input)

    images = discover_method_images(method_run_dir, method_label=method_label, pilot_dir=pilot_dir)
    for img in images:
        # Mirror layout: probe_input/seed_<n>/<group>/<pair>/...
        target_dir = probe_input / f"seed_{img.seed}" / img.taxonomy_group_key / img.pair_slug
        ensure_dir(target_dir)
        # Symlink everything from the original pair dir.
        for source in img.pair_dir.iterdir():
            target = target_dir / source.name
            if source.is_dir():
                target.symlink_to(source.resolve(), target_is_directory=True)
            else:
                if not target.exists():
                    target.symlink_to(source.resolve())
        # Replace poe.png (or whichever slot we want scored) with the method image.
        replaced = target_dir / f"{probe_label_in_pilot}.png"
        if replaced.is_symlink() or replaced.exists():
            try:
                replaced.unlink()
            except FileNotFoundError:
                pass
        replaced.symlink_to(img.method_image_path.resolve())
    return probe_input


def _run_probe(*, script: Path, data_dir: Path, output_dir: Path, extra_args: list[str]) -> Path | None:
    cmd = [sys.executable, str(script), "--data-dir", str(data_dir), *extra_args]
    print(f"[score_pilot_outputs] running {' '.join(cmd)}")
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[score_pilot_outputs] probe FAILED: {res.stderr[:500]}")
        return None
    return data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a method's outputs against the canonical evaluators")
    parser.add_argument("--method-run-dir", required=True)
    parser.add_argument("--method-label", required=True, help="Image stem in seed dirs, e.g. 'm2_replace', 'm3', 'm23'")
    parser.add_argument("--pilot-dir", default=None)
    parser.add_argument("--probe-label-in-pilot", default="poe", help="Which pilot slot to overwrite with the method image.")
    parser.add_argument("--repo-root", default="/home/molefe/PhD/neurips2026")
    parser.add_argument("--joint-probe-extra", nargs="*", default=[])
    parser.add_argument("--blip-vqa-extra", nargs="*", default=[])
    parser.add_argument("--skip-blip", action="store_true")
    args = parser.parse_args()

    method_run_dir = Path(args.method_run_dir)
    cfg = RunConfig()
    pilot_dir = Path(args.pilot_dir or cfg.paths.pilot_dir)
    probe_input = _materialize_probe_input(
        method_run_dir=method_run_dir,
        method_label=args.method_label,
        pilot_dir=pilot_dir,
        probe_label_in_pilot=args.probe_label_in_pilot,
    )
    print(f"[score_pilot_outputs] probe input materialized at {probe_input}")

    repo_root = Path(args.repo_root)
    joint_probe_script = repo_root / "scripts" / "eval_joint_probes.py"
    blip_script = repo_root / "scripts" / "eval_blip_vqa.py"

    if joint_probe_script.exists():
        _run_probe(
            script=joint_probe_script,
            data_dir=probe_input,
            output_dir=method_run_dir,
            extra_args=list(args.joint_probe_extra),
        )
        joint_path = probe_input / "joint_probe_scores.json"
        if joint_path.exists():
            shutil.copy(joint_path, method_run_dir / "joint_probe_scores.json")
    else:
        print(f"[score_pilot_outputs] joint probe script not found at {joint_probe_script}; skipping.")

    if not args.skip_blip and blip_script.exists():
        _run_probe(
            script=blip_script,
            data_dir=probe_input,
            output_dir=method_run_dir,
            extra_args=list(args.blip_vqa_extra),
        )
        blip_path = probe_input / "blip_vqa_scores.json"
        if blip_path.exists():
            shutil.copy(blip_path, method_run_dir / "blip_vqa_scores.json")

    write_json(
        method_run_dir / "score_pilot_outputs_manifest.json",
        {
            "method_label": args.method_label,
            "probe_input": str(probe_input),
            "pilot_dir": str(pilot_dir),
            "probe_label_in_pilot": args.probe_label_in_pilot,
        },
    )


if __name__ == "__main__":
    main()
