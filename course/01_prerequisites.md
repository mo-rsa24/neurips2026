# 01 Prerequisites

## Topic

The smallest outside knowledge base that unlocks most of the repo.

## Why It Matters In This Repo

Much of the code was AI-generated, but the scientific ideas are not recoverable from code syntax alone. You need a compact theoretical toolkit so that files like [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex), [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py), and [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py) feel inevitable rather than arbitrary.

## Foundational Background To Bring In

Probability and graphical thinking:

- conditional independence
- dependent versus independent joints
- factorization and non-identifiability
- why matching marginals does not determine a joint

Diffusion basics:

- latent diffusion setup
- noisy state `x_t` and denoising trajectory
- conditional score or noise predictor
- classifier-free guidance and unconditional subtraction
- scheduler timesteps and shared-noise comparisons

Representation and evaluation basics:

- cosine similarity
- embedding variance and clustering
- what a proxy metric is and why proxies can fail
- pilot studies, seeds, confidence bands, and aggregation

## Repo Files That Assume These Prerequisites

- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)
- [part1.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/part1.md)
- [part2.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/part2.md)
- [scripts/sdxl_sdipc_utils.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/sdxl_sdipc_utils.py)
- [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py)

## Minimum Learning Goals

- Understand why `eps_a + eps_b - eps_uncond` is a natural PoE-style construction.
- Understand why semantic joint prompting can differ even when the same two concepts are involved.
- Understand why a score-space gap and an image-space gap are related but not identical.
- Understand why a metric can be convenient but scientifically weak.

## Example Anchors

- Why `eps_a + eps_b - eps_uncond` appears:
  In classifier-free guidance, unconditional prediction acts as a baseline. The repo reuses that idea in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py) via `poe_eps(eps_a, eps_b, eps_uncond)`, which returns `eps_a + eps_b - eps_uncond`.
- Why the semantic joint can differ:
  In [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex), the difference is formalized by the extra term `g_{12,t}(x_t)`. In code, the oracle prototype compares `eps_joint` against `eps_poe` at the same saved latent state `x_t`.
- Score-space gap versus image-space gap:
  Score-space disagreement is measured by quantities such as `oracle_residual_l2` in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py). Image-space semantic divergence is measured by CLIP-based values in [scripts/eval_clip_semantic_gap.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_clip_semantic_gap.py) and stored in [results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/clip_semantic_gap.json).
- Convenient but weak metrics:
  [plans/06_figure_metric_recommendations.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/06_figure_metric_recommendations.md) explains why latent MSE was demoted: it can invert semantic difficulty ordering. The corresponding trajectory distances still exist in [results/sdxl_pilot_bundle/metrics/trajectory_distances.json](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics/trajectory_distances.json), but are no longer treated as primary semantic evidence.

## Suggested Exercises

1. Derive, informally, why unconditional subtraction appears in classifier-free guidance and in PoE-like score addition.
2. Construct two different joint distributions with the same marginals. Explain how that analogy supports the repo's non-identifiability claim.
3. Explain why shared initial noise is a control variable in this repo rather than just a convenience.

## Signs Of Mastery

- You can explain the difference between a marginal and a joint without examples from this repo.
- You can explain why score addition is plausible before you explain why it is incomplete.
- You can read the first half of [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) without being blocked by notation.
