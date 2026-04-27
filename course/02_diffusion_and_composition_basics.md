# 02 Diffusion And Composition Basics

## Topic

How diffusion composition works in this repo before the interaction-field correction enters.

## Why It Matters In This Repo

The project's central contrast is between:

- monolithic semantic prompting: directly prompt the joint concept
- logical composition: combine singleton experts through PoE-like score addition

If you do not understand those two routes concretely, the theory later looks like an abstract rebranding rather than a real explanation.

## Key Files To Read

- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)
- [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py)
- [scripts/sdxl_sdipc_utils.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/sdxl_sdipc_utils.py)
- [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md)

## Key Concepts To Learn

- four core conditions in the pilot: `prompt_a`, `prompt_b`, `monolithic`, `poe`
- optional appendix condition: `pstar_sdipc`
- shared-noise design
- trajectory flats and decoded endpoints
- why SD-IPC exists in the repo but is secondary to the main story

## Example Anchors

- Four core conditions:
  [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py) first runs the base four conditions, then optionally appends `pstar_sdipc`. The conditions reappear in bundle constants like `TERMINAL_CONDITION_ORDER` in [scripts/build_sdxl_pilot_gap_metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_sdxl_pilot_gap_metrics.py).
- Optional appendix condition:
  `pstar_sdipc` is merged into pair assets by `merge_grid_assets(...)` in [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py). In the paper plan it is explicitly appendix-only in [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md).
- Shared-noise design:
  The point is to compare methods from the same `x_T`. In code, shared latents are loaded by `load_shared_init_latents(...)` in [scripts/sdxl_sdipc_utils.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/sdxl_sdipc_utils.py) and reused for downstream conditions.
- Trajectory flats and decoded endpoints:
  The expected artifacts are listed in [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md): files such as `trajectory_flat_poe.npy` and images such as `poe.png`. Trajectory figures use the flats; semantic metrics use the decoded images.
- Why SD-IPC is secondary:
  The SD-IPC branch exists in generation code and appendix figures such as `trajectory_3x2_sdxl_sdipc.png`, but [plans/03_figure_storyboard.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/03_figure_storyboard.md) places it in the appendix because the main question is the semantic-versus-PoE gap, not recoverability.

## How The Repo Instantiates Composition

Generation is orchestrated by [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py). It delegates base SDXL generation and then optionally adds the SD-IPC `pstar_sdipc` pass.

The core scientific comparison is not "baseline versus improved method." It is "semantic joint prompt versus PoE under the same starting latent and scheduler."

That design turns a vague composition question into a controlled comparison:

- same pair
- same seed
- same model family
- same step count
- same guidance scale
- different composition rule

## Exercises Using This Repo

1. In [FIGURE_PIPELINE.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/FIGURE_PIPELINE.md), trace the expected pilot directory layout and list what each artifact means scientifically.
2. In [scripts/run_taxonomy_with_sdipc.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py), identify where the base four conditions end and the SD-IPC branch begins.
3. Explain why `pstar_sdipc` is not needed to ask the paper's main question.

## Signs Of Mastery

- You can define each pilot condition and its role.
- You can explain why the repo stores both trajectory flats and decoded images.
- You can explain why SD-IPC is present but not central.
