# Methods Design — Why Each Method is What It Is

This file explains the *design choices* behind the M2 and M3 methods. Run
instructions and CLI flags are in the module READMEs
([embeddings/](../../prototypes/spatial_interaction_sdxl/embeddings/README.md),
[attention/](../../prototypes/spatial_interaction_sdxl/attention/README.md)).
Phase sequencing is in
[plans/08_spatial_interaction_project_plan.md](../../plans/08_spatial_interaction_project_plan.md).

The audience is someone about to extend, ablate, or argue with a design choice.

## 1. M2 — `replace` vs `correction` modes

The M2 method ships in two deployment modes (see
[methods/m2_run_repair.py](../../prototypes/spatial_interaction_sdxl/methods/m2_run_repair.py)):

- **`replace`**: at active timesteps, do a single guided UNet branch on
  $\hat{e}_J$ and use it in place of the PoE sum entirely.
  $\varepsilon_t = \varepsilon_\theta(x_t, t, \hat{e}_J)$.
- **`correction`**: keep the PoE sum, add the synthesizer's contribution as a
  correction term.
  $\varepsilon_t = \varepsilon_t^{\text{PoE}} + \lambda \cdot (\varepsilon_\theta(x_t, t, \hat{e}_J) - \varepsilon_\theta(x_t, t, e_\emptyset))$.

These test *different scientific questions* and we keep both deliberately.

**`replace` asks: is the PoE forward actually wrong, or is the joint forward
just better?** If `replace` fixes G6 outputs, the implication is that PoE's
factorization is the bottleneck on these pairs and a single joint forward
through a synthesized embedding is enough. This is the strong M2 reading.

**`correction` asks: can we leave PoE alone and still benefit from the M2
channel?** If `correction` produces partial improvement at small $\lambda$,
the implication is that M2 contributes additively on top of PoE — which
matters because real-world deployments often want to keep PoE's
marginal-only inference structure (e.g., when each branch comes from a
different specialized model). This is the weaker, more deployable M2 reading.

`replace` is the headline mode in the paper figures because it gives the
cleaner attribution; `correction` is the ablation. If the two disagree
qualitatively (one helps, the other does not), that is itself a finding —
it tells us whether M2 acts by *replacing* the wrong forward or by *augmenting*
the right one.

A third option we considered and rejected: scheduling, i.e. doing PoE at some
timesteps and replace at others. This would let M2 act only when it helps
most. We rejected it for v1 because the schedule is a free hyperparameter
that obscures the mechanism — a paper "M2 helps when scheduled appropriately"
is harder to falsify than "M2 helps under a fixed deployment". A schedule
ablation is allowed in v2 if v1 succeeds.

## 2. AD-PoE — branch-wise tokens, not joint-prompt tokens

The attention-overlap loss $\mathcal{L}_{\text{att}}(x_t) =
\text{overlap}(M_A(x_t), M_B(x_t))$ requires a choice: where do $M_A$ and
$M_B$ come from? Two natural options:

1. **Branch-wise**: $M_A$ from the prompt-A branch (UNet forward conditioned
   on $e_A$); $M_B$ from the prompt-B branch (conditioned on $e_B$). Each
   branch reads attention only on *its own* subject token group.
2. **Joint-prompt**: a single forward conditioned on $e_J$, with two token
   groups (the "A" tokens and the "B" tokens) read from the same attention
   tensor.

We commit to **branch-wise** and document why here so this is not relitigated.

Reasons:

- **The hypothesis is about the PoE forward, not the joint forward.** M3 is the
  claim that the *PoE forward's spatial-allocation pathway* is broken. PoE
  literally runs the two branches separately. If we measured overlap inside a
  joint forward, we would be measuring a different model — single-prompt SDXL
  with $e_J$ — and our intervention would target the wrong thing. The branches
  are exactly the forwards we are trying to fix.
- **The intervention has to be applicable at sampling time without ever
  running the joint forward.** PoE's whole appeal is that it composes from
  marginal forwards. A method that requires a joint-prompt forward to compute
  its loss is not a PoE intervention; it is a different inference scheme. By
  sourcing $M_A, M_B$ from the same two forwards PoE already does, we add
  attention-graph retention overhead (≈1.4–1.8× per branch — see
  [attention/README.md](../../prototypes/spatial_interaction_sdxl/attention/README.md))
  but no extra UNet calls.
- **Joint-prompt token groups are token-position-dependent**, and SDXL's two
  text encoders concatenate to 77×2048 with subtle padding/truncation rules
  that vary with prompt length. Branch-wise tokens are clean: each branch
  knows its own subject tokens unambiguously. The token-group selection lives
  in `select_subject_token_groups` in
  [attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py).

The cost of branch-wise is small: two backward-graph-retaining forward passes
per inner step instead of one. The benefit is alignment with the M3
hypothesis. If a future variant wants to try joint-prompt tokens as an
ablation, the gradient-attention utility supports it; we just do not commit
to it as the headline.

## 3. Gradient-attention design — the technically novel utility

The technical core of M3 is a custom attention processor that *retains the
autograd graph through cross-attention*. The reasoning is in
[attention/README.md](../../prototypes/spatial_interaction_sdxl/attention/README.md);
the design rationale is here.

**The problem.** The repo's existing
[attention_utils.py](../../attention_utils.py) `SDXLAttnProcessor` calls
`.detach()` before storing attention probabilities into its store. This is
correct for diagnostics (D3 only needs to *read* attention; pinning the graph
would explode memory) but fatal for AD-PoE, which has to differentiate the
overlap loss with respect to $x_t$.

**Three design choices that make this fit on a single GPU.**

1. **Cross-attention only retains the graph; self-attention falls through to
   fused SDPA with no grad.** Self-attention dominates memory by an order of
   magnitude (4096×4096 vs 256×77 at res=16) and is irrelevant to the
   overlap loss — the loss reads cross-attention only. Letting self-attn be
   fused-no-grad cuts the marginal cost of graph retention from "infeasible"
   to "≈1.4–1.8× per UNet forward" (see attention/README.md memory-budget
   section).
2. **A context manager, not a global swap.** Wrapping the gradient processor
   in `with GradientAttentionContext(unet) as ctx: ...` registers it on entry
   and `restore_processors(unet)` on exit, with `finally` cleanup on exception.
   This means the regular SDXLAttnProcessor is intact whenever the rest of
   the codebase touches the UNet — no spooky action at a distance.
3. **A separate processor, not a fork-and-modify.** We could have edited
   `SDXLAttnProcessor` to take a `retain_graph` flag. We did not, because
   D3 (which depends on the diagnostic processor's `.detach()` behavior) and
   AD-PoE (which depends on the gradient processor's graph retention) have
   conflicting requirements; bundling them risks subtle correctness bugs
   later. The sister-processor pattern keeps each path's invariants explicit
   and auditable.

If you are extending this — the right pattern for any future "attention with
gradient" work in this codebase is "new sister processor + new context
manager", not "add a flag to the existing one".

## 4. Active range $t \in [0.6T, 0.9T]$

AD-PoE applies its inner loop only on a subset of timesteps. The default
active range is $t \in [0.6T, 0.9T]$ — early-to-mid in the noise schedule,
where $T$ is the total step count.

Why early-to-mid:

- **Layout forms early in DDIM-style sampling.** By $t \approx 0.6T$ (mid-late
  noise) the decoded structure is already largely committed: blob positions,
  rough subject placement, broad colors. Pushing attention apart after this
  point does not move the layout; it just perturbs textures.
- **Earlier than $0.9T$ the prior dominates.** At $t \approx T$ the latent is
  pure noise and the UNet's output is dominated by the unconditional score;
  conditioning has almost no leverage. Inner-loop steps here are wasted
  compute — they fight for influence the model isn't yet receptive to.
- **The window is short on purpose.** Only a handful of active timesteps,
  not the whole schedule. AD-PoE is a *correction at the layout-formation
  bottleneck*, not a full alternative sampling scheme. Lengthening the
  window adds wall-clock cost without proportional effect (and risks
  destabilizing the rest of the trajectory by repeated $x_t$ perturbation).

The range is a hyperparameter; the value $[0.6T, 0.9T]$ is the default in
[methods/m3_run_adpoe.py](../../prototypes/spatial_interaction_sdxl/methods/m3_run_adpoe.py)
and reflects the well-known "layout forms in the first ~40% of denoising"
heuristic from the diffusion-control literature (Cross-attention-control,
Plug-and-Play, A&E). If the pilot data calls for a different window, this
is the place to retune — but report it as an ablation and keep the headline
at the default.

## 5. Inner steps = 2 (not 1, not 5)

At each active timestep, AD-PoE runs $K$ inner gradient steps on $x_t$ before
the standard PoE denoise. The default is $K = 2$.

- **$K = 1$**: One gradient step is often too few to materially separate
  attention masses, especially at the larger noise scales in the active
  window. Empirically (in the early Phase-5 prototyping, before this doc was
  written), single-step overlap reductions were ~10–15% — small enough that
  the joint-correctness improvement was within seed-to-seed noise.
- **$K = 5$**: Five steps cost roughly $5\times$ the per-active-timestep
  budget for marginal additional separation; the loss flattens around step
  3–4 at our default learning rate.
- **$K = 2$** is the sweet spot in the cost–effect curve: substantial overlap
  reduction (~25–35% per active step), wall-clock overhead ~2–3× vs vanilla
  PoE (concentrated at the few active timesteps), and stable convergence
  behavior.

This is one of the choices most likely to be revisited if the pilot reveals a
different optimum. The exposed CLI flag (`--inner-steps`) makes that easy.

## 6. The skip-if-overlap-small gate

The AD-PoE sampler has a per-timestep gate: if the overlap on this step is
already below a threshold, skip the inner loop and take a vanilla PoE step.

Two reasons for the gate:

1. **If the disease is not present, do not apply the medicine.** On G1/G2
   pairs the attention masses already sit on different regions; pushing them
   apart further is at best wasted compute and at worst destructive (we could
   *create* spatial overcompensation). The gate restricts the intervention
   to the cases it is designed for.
2. **It is the cleanest way to give the regime split a deployment-time
   correlate.** A practitioner running AD-PoE on a mixed batch of pairs gets
   "the method noops on easy pairs and engages on hard ones", which matches
   the regime split predicted in [`00_overview.md`](00_overview.md) §2.

The threshold is per-pair-calibrated — the loss values at $t = 0.9T$ on the
first denoising pass set the scale, and the gate fires when subsequent
overlaps drop below a fraction of that initial value (see
[methods/m3_run_adpoe.py](../../prototypes/spatial_interaction_sdxl/methods/m3_run_adpoe.py)
for the exact formulation). Calibration per-pair rather than globally avoids
imposing a one-size-fits-all threshold across pairs whose absolute overlap
ranges differ.

## 7. M2+M3 combined — what "combined" actually means

The combined method ([methods/m23_combined.py](../../prototypes/spatial_interaction_sdxl/methods/m23_combined.py))
is *not* M2 then M3 in series on disjoint timesteps. It is:

1. Use $\hat{e}_J$ for the joint conditioning (so any internal computation
   that needs a joint embedding gets the synthesized one).
2. Run AD-PoE's inner loop using attention maps captured under the
   $\hat{e}_J$-conditioned forwards.

The point is that M2 and M3 act on different *substrates* (embedding vs.
attention) but compose multiplicatively, not additively, when applied
together. Computing attention overlap under the synthesizer's joint embedding
gives the inner loop a more informative gradient direction (because the
underlying conditioning is closer to the joint conditional in M2's sense),
which in turn gives a sharper spatial separation. The expected per-pair
result is "M2+M3 better than the max of M2 and M3 alone on G6, comparable to
M3 alone on G4 (where M2 is small), comparable to M2 alone on G2 (where M3 is
small), and unchanged on G5 (where neither helps)" — i.e. the regime split
in [`00_overview.md`](00_overview.md) §2 plays out cleanly in the combined
method too.

If combined ≪ max(M2, M3) per-pair, that is evidence the two methods *interact
destructively* — an unexpected outcome that would itself need explanation.

## 8. What is *not* in this design

- **No joint training.** Out of scope by construction (see
  [`02_history_and_motivation.md`](02_history_and_motivation.md) §5).
- **No mask or box supervision.** Adding spatial supervision would defeat the
  marginal-only premise; we use only what is computable from text + the UNet
  itself.
- **No model fine-tuning.** Both methods are inference-time only. This is
  what makes them "PoE corrections" rather than "a different model".
- **No cross-model variants (SD3, PixArt).** The gradient-attention utility is
  specific to SDXL's UNet attention layout. Porting is feasible but out of
  scope for the pilot.

For the explicit limits the paper will state, see
[`05_caveats_and_limits.md`](05_caveats_and_limits.md).
