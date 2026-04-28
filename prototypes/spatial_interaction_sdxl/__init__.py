"""Spatial-Interaction SDXL prototype.

Tests an M2/M3 decomposition of the omitted interaction field
g_{12,t} = eps_theta(x_t, e_J) - eps_PoE(x_t) and proposes two partial
correction methods:

- M2 Embedding-Space Repair: learn a synthesizer e_hat_J = f(e_A, e_B, e_empty)
  on text-encoder outputs alone; replace PoE conditioning with e_hat_J on
  selected steps.
- M3 Attention-Disjointness PoE (AD-PoE): inner-loop x_t optimization against a
  branch-wise cross-attention overlap loss, then a normal PoE step.

Both are evaluated against four diagnostics (D1-D4) before any method is
trusted, and the project is gated on a decision table (see ``README.md``).
"""

__all__ = [
    "config",
    "runtime",
]
