## idea1.md extension: correction-field routes

This idea extends **idea1.md** by making the implementation choice explicit.

In **idea1.md**, the central proposal is:

> Infer or approximate the missing interaction signal first, then use it to guide PoE.

This note asks a narrower question:

> Should the correction field be computed during inference, or should it be learned beforehand?

Both routes fit the same interaction-field framework.

---

## Core formulation

PoE uses the base composed score

[
s_t^{\mathrm{PoE}}(x_t)
=======================

s_{1,t}(x_t)+s_{2,t}(x_t)-s_{0,t}(x_t).
]

The corrected sampler adds an estimated interaction field:

[
s_t^{\mathrm{corr}}(x_t)
========================

s_t^{\mathrm{PoE}}(x_t)+\hat g_t(x_t).
]

The question is how to obtain (\hat g_t).

---

## Route 1: inference-time correction

In this route, (\hat g_t) is computed directly during sampling.

It may come from:

* a heuristic conflict score,
* Tweedie correction,
* corrective sampling,
* a verifier,
* an existing classifier,
* a joint prompt,
* or another external signal.

This route requires **no new training**.

The advantage is that it is fast to test and can be plug-and-play.

The limitation is that it may be weaker or less principled. If it uses the joint prompt, then it is no longer a pure joint-free PoE method.

Plain-language version:

> While sampling, watch for signs that PoE is going wrong and add a correction immediately.

---

## Route 2: learned correction field

In this route, (\hat g_t) is trained before inference.

Use mono as an offline teacher and define the residual target

[
\Delta_t(x_t)
=============

s_{12,t}(x_t)-s_t^{\mathrm{PoE}}(x_t).
]

Then train a lightweight predictor

[
\hat g_\phi(x_t,t,c_1,c_2)
\approx
\Delta_t(x_t).
]

At test time, sample using

[
s_t^{\mathrm{corr}}(x_t)
========================

s_t^{\mathrm{PoE}}(x_t)+\hat g_\phi(x_t,t,c_1,c_2).
]

Mono is needed during training, but not during inference.

Plain-language version:

> Learn from mono how PoE should be corrected, then use that learned correction later without the joint prompt.

---

## Ground-truth requirement

This does **not** require a perfect ground-truth image.

For learned correction, we only need a **teacher/reference signal**.

In this project, the natural teacher is mono, and the natural target is the residual field:

[
\Delta_t = s_{12,t}-s_t^{\mathrm{PoE}}.
]

So the target is not “the perfect cat-and-dog image.”
The target is “the direction mono would add that PoE is missing.”

---

## Main distinction

[
\text{Correction}
=================

\begin{cases}
\text{Inference-time heuristic} & \text{no training, weaker or joint-dependent} \
\text{Learned residual predictor} & \text{requires teacher, joint-free at test time}
\end{cases}
]

---

## Recommendation

The best long-term route is the **learned correction field**.

Use mono offline to teach a residual predictor:

[
\hat g_\phi(x_t,t,c_1,c_2)
\approx
s_{12,t}(x_t)-s_t^{\mathrm{PoE}}(x_t).
]

Then use this predictor to correct PoE at inference without requiring the joint prompt.

This preserves PoE’s main advantage: **joint-free composition at test time**.

---

## Concise statement

> Building on **idea1.md**, there are two ways to obtain the missing interaction correction. One can compute a heuristic correction during inference, or learn a residual correction from mono as a teacher. The learned route is cleaner for our goal: mono supplies the correction target during training, while PoE remains joint-free at test time.
