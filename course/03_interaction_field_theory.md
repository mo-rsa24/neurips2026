# 03 Interaction-Field Theory

## Topic

The formal heart of the repo: PoE as a zero-interaction special case.

## Why It Matters In This Repo

This is the main conceptual compression of the whole project. It explains why semantic prompting and PoE can agree sometimes, disagree sometimes, and why no universal marginal-only fix should be expected in general.

## Key Files To Read

- [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex)
- [part1.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/part1.md)
- [part2.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/part2.md)
- [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md)

## Key Concepts To Learn

- exact dependent-joint factorization
- Bayes base term
- interaction expert `G_{12,t}`
- interaction field `g_{12,t} = \nabla \log G_{12,t}`
- PoE as `g_{12,t} = 0`
- conditional independence as a sufficient condition for zero interaction contribution
- non-identifiability of the joint from singleton marginals

## Example Anchors

- Exact dependent-joint factorization:
  Equation `p_t(x_t \mid c_1, c_2) \propto p_t(x_t \mid c_1)p_t(x_t \mid c_2)p_t(x_t)^{-1} G_{12,t}(x_t)` in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) is the formal starting point. The rest of the theory just differentiates this factorization.
- Bayes base term:
  The base term is the score sum `s_t(x_t \mid c_1) + s_t(x_t \mid c_2) - s_t(x_t)`. In code, the oracle prototype's `poe_eps(...)` function is the operational version of that base term.
- Interaction expert and interaction field:
  `G_{12,t}` is the multiplicative correction in density space; `g_{12,t}` is its gradient in score space. The code never computes a true symbolic `g_{12,t}`, but `oracle_residual = eps_joint - eps_poe` in [prototypes/oracle_gap_sdxl/metrics.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/prototypes/oracle_gap_sdxl/metrics.py) is used as a proxy for it.
- PoE as `g_{12,t}=0`:
  This is Proposition 1 in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex). It is why the repo treats raw PoE as an assumption about missing interaction, not just as an algorithm.
- Conditional independence:
  Proposition 2 says that if `c_1 ⟂ c_2 | x_t`, then the interaction contribution is zero. In practice, G1 and G2 are the empirical places where the repo expects this approximation to be most defensible.
- Non-identifiability:
  Proposition 3 blocks any universal marginal-only corrector claim. This is why [plans/01_scientific_narrative.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/01_scientific_narrative.md) keeps correction methods out of the main contribution hierarchy.

## What Must Be Understood Before What

Understand Bayes-style factorization before the score decomposition.

Understand score decomposition before the interaction regimes.

Understand non-identifiability before you ask whether the repo has a general corrector.

Understand the theory-to-taxonomy bridge before interpreting the six groups as scientific rather than aesthetic categories.

## Why The Theory Is Careful

The repo repeatedly avoids an overclaim: it does not say semantic prompting provably recovers the true interaction field. It says semantic prompting and PoE share the same Bayes base term, and their discrepancy is governed by omitted interaction structure.

That distinction matters because it turns this from a solver paper into a characterization paper.

## Suggested Exercises

1. Re-derive Equation 1 through Equation 3 in [paper/neurips_2024.tex](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/neurips_2024.tex) informally, without worrying about every constant.
2. Produce one everyday-language example of each abstract regime: negligible, structured, and complex interaction.
3. Explain why "singleton marginals do not identify the joint" blocks any theorem-strength universal corrector claim.

## Signs Of Mastery

- You can explain the role of `g_{12,t}` without reading from the TeX.
- You can state the three paper-safe propositions.
- You can explain why the theory motivates diagnosis rather than a universal fix.
