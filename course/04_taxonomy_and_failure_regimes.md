# 04 Taxonomy And Failure Regimes

## Topic

How the repo refines three abstract interaction regimes into six empirical groups.

## Why It Matters In This Repo

[scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py) is the canonical measurement design. It decides what the repo studies, how many pairs per group exist, which representatives appear in figures, and how groupwise summaries should be interpreted.

## Key Files To Read

- [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py)
- [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)
- [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md)
- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)

## Canonical Groups

- G1 Co-occurrence: supported joint modes
- G2 Factorization: approximate feature-space separability
- G3 Object-Scene: role allocation under strain
- G4 Dual-Object: unsupported staging and separation
- G5 Prior Entanglement: prior hijack or attribute/material conflict
- G6 Coherent Collision: same-slot or same-identity competition

Canonical representatives:

- G1 `a butterfly` × `a flower meadow`
- G2 `a dog` × `oil painting style`
- G3 `a picnic table` × `a snowstorm`
- G4 `a typewriter` × `a cactus`
- G5 `fluffy` × `a stone`
- G6 `a cat` × `a dog`

## Example Anchors

- G1 Co-occurrence:
  Example pair `a butterfly` × `a flower meadow` from [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py). The expectation is small semantic and oracle gap because the joint mode is naturally supported.
- G2 Factorization:
  Example pair `a dog` × `oil painting style`. This is important because it teaches that "easy composition" can arise from feature-space separability rather than real co-occurrence support.
- G3 Object-Scene:
  Example pair `a picnic table` × `a snowstorm`. The likely failure is role allocation or scene/object imbalance rather than same-slot collision.
- G4 Dual-Object:
  Example pair `a typewriter` × `a cactus`. Pair-aware probes matter here because marginal presence can be high even when the model fails to stage both objects correctly.
- G5 Prior Entanglement:
  Example pair `fluffy` × `a stone`. This group teaches how attribute and prior conflicts can hijack intended composition.
- G6 Coherent Collision:
  Example pair `a cat` × `a dog`. The repo also uses this pair in prototype diagnostics under [experiments/prototypes/oracle_gap_sdxl/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/experiments/prototypes/oracle_gap_sdxl), because it is a clear same-slot competition case.
- Theory-to-taxonomy bridge:
  The mapping table in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md) connects negligible interaction to G1-G2, structured interaction to G3-G5, and complex interaction to G6. That bridge is conceptual; it is not a theorem.

## Important Tension To Notice

The taxonomy file contains canonical data and legacy compatibility helpers in the same module. That is useful operationally, but pedagogically dangerous.

Learn this order:

1. canonical `GROUP_SPECS`
2. canonical group order, labels, and representative pairs
3. alias helpers
4. only then legacy groups and subgroup remnants

Do not start with the legacy sections, or you will learn the wrong group structure.

## Exercises Using The Repo

1. Read `GROUP_SPECS` in [scripts/taxonomy_manifest.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/taxonomy_manifest.py). For each group, write down the dominant mechanism and what kind of failure you expect from PoE.
2. Explain why six groups are justified even though the theory only gives three regimes.
3. Inspect the legacy alias sections in the manifest and write a short note on why backward compatibility exists.

## Signs Of Mastery

- You can name all six groups and their dominant mechanisms from memory.
- You can explain the difference between theory-level regimes and empirical subclasses.
- You can recognize when a figure or result is using a non-canonical roster.
