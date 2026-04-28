# Theory — From the Joint Posterior to $g_{12,t}$ and the M1/M2/M3 Split

This file derives the omitted-interaction field $g_{12,t}$ from first principles,
shows how it sits in score / $\varepsilon$-form, and decomposes it into three
sources (M1, M2, M3) defined operationally — each tied to a specific channel we
either can or cannot intervene on.

The audience is a reviewer or advisor who wants every step shown.

## 1. The exact posterior factorization

Let $c_1, c_2$ be two text conditions (e.g. "a photo of a cat", "a photo of a
dog"). For a clean image $x$, Bayes gives

$$
p(x \mid c_1, c_2) \;=\; \frac{p(c_1, c_2 \mid x)\, p(x)}{p(c_1, c_2)}.
$$

Multiply and divide by $p(c_1 \mid x)\, p(c_2 \mid x)$:

$$
p(x \mid c_1, c_2)
\;=\; \frac{p(c_1 \mid x)\, p(c_2 \mid x)\, p(x)}{p(c_1, c_2)}
\;\cdot\; \underbrace{\frac{p(c_1, c_2 \mid x)}{p(c_1 \mid x)\, p(c_2 \mid x)}}_{R(x)}.
$$

Now substitute $p(c_i \mid x) = p(x \mid c_i)\, p(c_i) / p(x)$ for $i = 1, 2$:

$$
p(x \mid c_1, c_2)
\;=\; \frac{p(x \mid c_1)\, p(x \mid c_2)}{p(x)}
\;\cdot\; \frac{p(c_1)\, p(c_2)}{p(c_1, c_2)} \cdot R(x).
$$

The middle factor depends only on $c_1, c_2$, not $x$, so it is absorbed into
the normalizer. We get the form most often quoted in the PoE-diffusion
literature:

$$
\boxed{\;p(x \mid c_1, c_2) \;\propto\; \frac{p(x \mid c_1)\, p(x \mid c_2)}{p(x)} \cdot R(x), \qquad R(x) \;=\; \frac{p(c_1, c_2 \mid x)}{p(c_1 \mid x)\, p(c_2 \mid x)}.\;}
$$

The first factor on the right is the *Product-of-Experts* approximation. The
second factor $R(x)$ is exactly $1$ iff the two text conditions are
conditionally independent given $x$. **PoE is exact iff $R(x) \equiv 1$.** When
$R(x) \neq 1$, PoE under-counts (or over-counts) regions of latent space where
the two concepts co-occur in a way that is not factorizable.

Note that $R(x)$ is a property of the *joint distribution of $(c_1, c_2)$
conditional on $x$* — that is, of the captioning model implicit in the data,
not of the image distribution alone. This matters for §4.

## 2. Score-form identity

Diffusion models do not work with $p(x)$ directly. They work with the noise
prediction $\varepsilon_\theta(x_t, t, c)$ at noised states $x_t$. The
score-noise identity (e.g. Song & Ermon 2020, Kingma et al. 2021) is

$$
\nabla_{x_t} \log p_t(x_t \mid c) \;=\; -\frac{1}{\sigma_t}\, \varepsilon_\theta(x_t, t, c),
$$

where $\sigma_t$ is the noise schedule's standard deviation at $t$. Apply
$\nabla_{x_t} \log$ to both sides of the boxed factorization at the diffused
density $p_t$ and use linearity of the gradient:

$$
\nabla_{x_t} \log p_t(x_t \mid c_1, c_2)
= \nabla_{x_t} \log p_t(x_t \mid c_1)
+ \nabla_{x_t} \log p_t(x_t \mid c_2)
- \nabla_{x_t} \log p_t(x_t)
+ \nabla_{x_t} \log R_t(x_t).
$$

Multiplying through by $-\sigma_t$:

$$
\varepsilon_\theta(x_t, t, c_J)
= \varepsilon_\theta(x_t, t, c_1)
+ \varepsilon_\theta(x_t, t, c_2)
- \varepsilon_\theta(x_t, t, \emptyset)
\;\;-\;\sigma_t \nabla_{x_t} \log R_t(x_t),
$$

where $c_J$ denotes the joint conditioning (in our setup, the prompt
"$c_1$ and $c_2$") and $\emptyset$ the empty / unconditional. Define the PoE
sum and the omitted field:

$$
\varepsilon_t^{\text{PoE}}(x_t) \;:=\; \varepsilon_\theta(x_t, t, c_1) + \varepsilon_\theta(x_t, t, c_2) - \varepsilon_\theta(x_t, t, \emptyset),
$$

$$
g_{12,t}(x_t) \;:=\; \varepsilon_\theta(x_t, t, c_J) - \varepsilon_t^{\text{PoE}}(x_t)
\;\;=\;\; -\sigma_t \nabla_{x_t} \log R_t(x_t).
$$

This is the operational definition we use throughout. The two operational
primitives ($\varepsilon_t^{\text{PoE}}$ and $\varepsilon_\theta(x_t, t, e_J)$)
are computed by `poe_eps` and `guided_eps` in
[prototypes/oracle_gap_sdxl/metrics.py](../../prototypes/oracle_gap_sdxl/metrics.py).

**Reading.** $g_{12,t}$ is a *vector field* in latent space, time-indexed. Where
it is large, PoE deviates from the joint-conditioned model. Where it is zero,
PoE is exact (at the score level). The whole project hangs on measuring,
decomposing, and partially re-introducing this field.

## 3. The M1 / M2 / M3 decomposition

So far $g_{12,t}$ is one number — the gap between the joint and the PoE forward
of *this particular UNet*, conditioned on *this particular text encoder's
embeddings*. We split it into three contributions, each tied to a distinct
*channel*:

$$
g_{12,t}(x_t) \;\approx\; g_{M2}(x_t) \;+\; g_{M3\text{-spatial}}(x_t) \;+\; g_{M1\text{-residual}}(x_t).
$$

### 3.1 M1 — data-level interaction $R(x)$

This is the genuine joint-conditional dependence: the part of $R(x)$ that
reflects how often $(c_1, c_2)$ co-occur as descriptions of the same image,
*beyond* what the marginals $p(c_i \mid x)$ already say. Formally, M1 is the
component of $g_{12,t}$ that any model $\varepsilon_\theta$ would have to learn
from joint $(x, c_1, c_2)$ data — it cannot in general be reconstructed from
$p(x \mid c_1)$ and $p(x \mid c_2)$ alone, because two different joint
distributions can share the same singleton conditionals.

This is the **identifiability bound**. We make no claim of recovering $g_{M1}$
under marginal-only access. See [`05_caveats_and_limits.md`](05_caveats_and_limits.md) §1
for the precise statement.

### 3.2 M2 — text-encoder embedding gap

The UNet does not see $c_1, c_2$ directly. It sees text-encoder outputs. Define
the *joint embedding* $e_J = E(\text{"} c_1 \text{ and } c_2 \text{"})$ and the
singleton embeddings $e_A, e_B, e_\emptyset$. In SDXL these are concatenated
sequence outputs from two text encoders plus a pooled projection from
OpenCLIP-G; we treat both jointly. (D1 in
[`03_diagnostics_rationale.md`](03_diagnostics_rationale.md) measures three
operationalizations of the embedding-space geometry.)

If $e_J$ lives entirely in the affine span of $\{e_A, e_B, e_\emptyset\}$, then
*any* function of $e_J$ that the UNet computes is in principle expressible as a
function of the singleton embeddings — including $\varepsilon_\theta(x_t, t, e_J)$.
In practice $e_J$ does **not** lie in that span (D1 measures
$\rho = \|d_J^\perp\| / \|d_J\|$ and finds it non-trivial and group-stratified).
The orthogonal component carries information that PoE has no way to reach
because PoE's forward passes use only $e_A, e_B, e_\emptyset$.

So we define M2 as the part of $g_{12,t}$ that is recoverable by *replacing
the joint embedding* with one synthesized from the singletons:

$$
\hat{e}_J \;=\; f_\phi(e_A, e_B, e_\emptyset),
\qquad
g_{M2}(x_t) \;:=\; \varepsilon_\theta(x_t, t, \hat{e}_J) - \varepsilon_t^{\text{PoE}}(x_t).
$$

The synthesizer $f_\phi$ is learned on text alone — there is no image-side
supervision (see [embeddings/README.md](../../prototypes/spatial_interaction_sdxl/embeddings/README.md)).
If $f_\phi$ recovers the joint embedding well enough, $g_{M2}$ approaches
$g_{12,t}$ to whatever extent the UNet's response to embeddings is the dominant
gap. D2 (score recovery) measures how much of $g_{12,t}$ this captures.

**Why M2 is not forbidden by the M1 bound.** M2 acts at the embedding level,
not the image-conditional level. Two image distributions $p(x \mid c_1)$,
$p(x \mid c_2)$ that share image marginals but differ in true joint structure
will *also* differ in their text-encoder joint embeddings — because the text
encoder is trained on the joint caption distribution, not on independent
captions. The M1 bound speaks about image marginals; M2 lives upstream of that.
This is a feature of the bound's framing, made explicit in
[`05_caveats_and_limits.md`](05_caveats_and_limits.md) §1.

### 3.3 M3-spatial — UNet score nonlinearity, projected onto attention

What remains after M2 is mostly the UNet's own nonlinearity: even if we hand it
$\hat{e}_J \approx e_J$, it processes that conditioning through ~70 attention
layers, and the joint forward differs from the PoE sum because the UNet is not
a linear function of $e$. M3 in full is large and unstructured.

We do not try to recover all of M3. We project onto a structured surrogate: the
gradient of a *branch-wise cross-attention overlap loss*. The hypothesis is
that the dominant failure mode in same-region competing-subject pairs (G4, G6)
is *spatial allocation* — both subjects' attention masses concentrate on the
same canvas region, fighting for the same pixels. If so, then the spatial
component of M3 should be approximately the gradient of an overlap loss with
respect to $x_t$. Define

$$
\mathcal{L}_{\text{att}}(x_t) \;=\; \text{overlap}(M_A(x_t), M_B(x_t)),
$$

where $M_A, M_B$ are the per-branch aggregated cross-attention maps for
prompt-A and prompt-B subject tokens (see
[attention/overlap_loss.py](../../prototypes/spatial_interaction_sdxl/attention/overlap_loss.py)),
and define

$$
g_{M3\text{-spatial}}(x_t) \;:=\; \big\langle\, g_{12,t}(x_t) - g_{M2}(x_t),\; \widehat{\nabla_{x_t} \mathcal{L}_{\text{att}}(x_t)}\, \big\rangle \cdot \widehat{\nabla_{x_t} \mathcal{L}_{\text{att}}(x_t)},
$$

i.e. the projection of the post-M2 residual onto the *unit* gradient direction
of the attention-overlap loss. D4 reports the variance fraction
$\alpha_{\text{spatial}}$ this captures (see
[diagnostics/d4_decomposition.py](../../prototypes/spatial_interaction_sdxl/diagnostics/d4_decomposition.py)).

The *sampler* corresponding to this projection (AD-PoE, the M3 method) does the
opposite: it follows $-\nabla_{x_t} \mathcal{L}_{\text{att}}$ at active timesteps
to push the attention masses apart. The projection direction and the descent
direction are the same — D4 measures whether $g_{12,t}$ has structure along it.

### 3.4 Residual

Whatever is left:

$$
g_{\text{resid}}(x_t) \;:=\; g_{12,t}(x_t) - g_{M2}(x_t) - g_{M3\text{-spatial}}(x_t).
$$

We conjecture (and partially test, via Phase 8) that this residual is dominated
by M1 — the genuine joint-conditional dependence we cannot reach. It is also
dominated by parts of M3 outside the spatial subspace (e.g. feature-level
fusion, identity collapse), but those are out of scope for this work.

## 4. Why this decomposition is the right one

The split is *not* canonical — there is no theorem that says the gap into
$\varepsilon_\theta(x_t, t, e_J) - \varepsilon_t^{\text{PoE}}$ has exactly three
parts. The split reflects a single design principle: **each term corresponds to
a channel we either can or cannot intervene on, under the marginal-only
constraint we set ourselves.**

- **M1** is the part that requires joint $(x, c_1, c_2)$ training data. We do
  not have it; we will not pretend to recover it.
- **M2** is recoverable from text alone. The text encoder was trained on
  natural-language joint captions. Whatever joint-distribution information is
  visible in language is recoverable through it without ever looking at images.
- **M3-spatial** is recoverable from a single forward pass of the UNet plus
  autograd through cross-attention. No additional training, no additional data.

So the decomposition is "the channels we are willing to use". A different
project willing to retrain on joint data would absorb M1 into the model. A
different project willing to provide masks would absorb the spatial component
of M3 by direct supervision. Our constraint — marginal-only + inference-time —
*is* the decomposition.

## 5. Hypotheses (recap)

The five hypotheses operationalized by D1–D4 and the methods are restated here
so the math has somewhere to land. Their detailed rationale is in
[`03_diagnostics_rationale.md`](03_diagnostics_rationale.md).

- **H1** — M2 exists. $\rho = \|d_J^\perp\| / \|d_J\|$ is non-trivial and
  group-stratified across the canonical taxonomy (small for G1/G2, larger for
  G4/G5/G6).
- **H2** — M2 is partially recoverable. A learned $f_\phi$ recovers a
  measurable, capacity-saturating fraction of $g_{12,t}$ in score space.
- **H3** — M3-spatial signal exists. Branch-wise cross-attention overlap
  predicts joint-correctness failure on G4 and G6, but not on G5.
- **H4** — AD-PoE works on spatial conflict. Inner-loop attention-disjointness
  reduces overlap and improves joint correctness on G4 reliably, G6 partially,
  G5 negligibly.
- **H5** — G6 boundary. After M2+M3, residual G6 failures correlate with prior
  insufficiency at the shared $x_T$: there is no two-subject mode reachable
  from this initial noise, so no marginal-only intervention can succeed.

H5 is the principled limit. We do not try to defeat it; we measure it and
publish it.

## 6. What this section did not say

- It did not say PoE is the right baseline (it is the *most-used* baseline; the
  factorization above shows what it omits).
- It did not say the M1/M2/M3 split exhausts $g_{12,t}$ (it does not — the
  residual is real and may itself decompose further; we just do not claim
  channels for it under our constraints).
- It did not say $\hat{e}_J = e_J$ is achievable (it almost certainly is not,
  because the joint embedding $e_J$ also carries information learned from
  multimodal contrastive training that text-only training cannot reach; see
  [`05_caveats_and_limits.md`](05_caveats_and_limits.md) §3 on regression-to-the-mean).

For the conversation that produced this decomposition — the third-prompt
failure, the embedding-gap discovery, the alternatives we rejected — see
[`02_history_and_motivation.md`](02_history_and_motivation.md).
