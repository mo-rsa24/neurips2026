## Summary

There is a good idea here, but it should be framed as an **approximate two-step correction strategy**, not as a guaranteed derivation from PoE.

The intuition is:

> PoE is missing an interaction signal. Instead of hoping score addition finds it automatically, first infer an approximate interaction/compatibility state, then use that state to guide or correct PoE.

In plain language:

> Before denoising continues, ask: “What kind of joint situation am I in?”
> Is this a clean cat-dog composition, an A-dominant case, a B-dominant case, or a hybrid-risk case?
> Then use that answer to steer PoE.

## Recommendation as an idea to attempt

Try a **two-stage interaction-guided PoE**:

1. **Infer an interaction state**
   [
   h_t \approx \text{compatibility / basin / failure-risk state}
   ]
   from signals such as score disagreement, semantic basin assignment, classifier ratio, or a distilled mono teacher.

2. **Use it to correct PoE**
   [
   s_t^{\mathrm{corr}}(x_t)
   ========================

   s_t^{\mathrm{PoE}}(x_t)+g_t(x_t,h_t).
   ]

This gives a concrete research direction:

> **Infer the missing interaction first; use it as a correction field second.**

## Best versions to test

The most promising variants are:

1. **Basin-selection correction**
   First classify the trajectory as clean joint, A-dominant, B-dominant, or hybrid-risk. Then apply a correction based on that state.

2. **Classifier-ratio guidance**
   Estimate a surrogate interaction ratio
   [
   \hat R_t(x_t)
   ]
   and guide with
   [
   \nabla_{x_t}\log \hat R_t(x_t).
   ]

3. **Distilled interaction predictor**
   Use mono offline to learn
   [
   \hat g_\phi(x_t,t,c_1,c_2)\approx \Delta_t(x_t),
   ]
   then add (\hat g_\phi) to PoE at test time.

## What not to claim

Do **not** claim that (R_t) or (h_t) can be exactly recovered from singleton marginals alone. That is not supported.

The safer claim is:

> We cannot identify the true interaction term in general, but we can learn or estimate a useful surrogate that may steer PoE away from dominance, omission, and hybrid modes.

## Final concise formulation

> **Model the missing PoE interaction as a latent compatibility state. Estimate that state approximately during sampling, then use it to add a correction to PoE. This does not solve the identifiability problem exactly, but it gives a practical path toward interaction-aware, joint-free composition.**
