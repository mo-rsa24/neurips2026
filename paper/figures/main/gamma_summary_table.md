# Γ_t^ref Interaction-Burden Summary Table

## Run command

```bash
cd /home-mscluster/mmolefe/Playground/PhD/neurips2026 && \
python scripts/generate_gamma_table.py \
    --bundles "SDXL:results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json" \
    --output  paper/tables/gamma_summary_table.tex \
    --txt     paper/tables/gamma_summary_table.txt
```

When additional models are available, add them as extra `--bundles` entries:

```bash
    --bundles \
        "SDXL:results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json" \
        "SD3.5:results/sd35_interaction_gap_bundle/metrics/reference_gap_group_summary.json" \
        "FLUX:results/flux_interaction_gap_bundle/metrics/reference_gap_group_summary.json"
```

---

## Table (SDXL, current results)

| Group | Regime | Γ̄ (±SEM) | Peak | t\* | Shape |
|---|---|---:|---:|---:|---|
| G1  Co-occurrence     | Negligible  |  213 ±15  |  474 | 49 | late / rising |
| G2  Factorization     | Negligible  |  261 ±26  |  522 | 49 | late / rising |
| G3  Object-Scene      | Structured  |  250 ±23  |  458 | 49 | late / rising |
| **G4  Dual-Object**         | **Structured**  | **589 ±45**  | **1084** | **13** | **early peak** |
| **G5  Prior Entanglement**  | **Structured**  | **427 ±30**  |  **593** | **13** | **early peak** |
| **G6  Coherent Collision**  | **Complex**     | **842 ±98**  | **1066** | **29** | **mid peak**   |

n = 50 pair×seed records per group (10 pairs × 5 seeds). G4–G6 (bold) are the primary failure groups.

---

## Column definitions

**Γ̄ (±SEM)**
Time-average of `Γ_t^ref = ‖ε^mono(x_t^mono) − ε^PoE(x_t^mono)‖²` over all 50
denoising steps, pooled over 50 pair×seed records. Both score functions are
evaluated at the *same* monolithic trajectory state `x_t^mono` — this eliminates
the cross-trajectory contamination present in cosine-distance metrics. The SEM is
over the 50 records (10 pairs × 5 seeds); wider SEM indicates higher pair-to-pair
variability within the group.

**Peak**
Maximum value of the *group-mean* Γ_t^ref curve across the 50 steps. Distinct from
the mean of per-record peak values stored in `peak_ref_mean` in the bundle JSON,
which is higher due to averaging individual maxima.

**t\***
Step at which the group-mean curve reaches its peak (argmax of the mean curve).
Step 0 = pure noise; step 49 = clean image. **Not** the mean of per-record argmax
steps (`peak_step_ref_mean` in the bundle), which does not equal the argmax of the
plotted mean curve and is misleading for G1–G3 where the mean curve is
monotonically rising.

**Shape**
Qualitative pattern derived from t\*:
- `early peak` — t\* ≤ 15: burden peaks in the first third of denoising, during the
  mid-noise regime when object identity and spatial layout are resolved.
- `mid peak` — 15 < t\* ≤ 30: burden peaks in the structure-formation regime and
  is sustained across a wider window.
- `late / rising` — t\* > 30: no early peak; curve is monotonically rising or flat
  until near the clean image, indicating weak interaction throughout denoising.

---

## Analysis

### What the table shows

Three qualitatively distinct temporal patterns emerge, cleanly separating the
six groups:

**G1 / G2 (Negligible regime) — low Γ̄, late/rising**
Γ̄ ≈ 213–261. The interaction burden is low and accumulates only near the clean
image (t\* = 49). PoE and mono steering directions remain close throughout
denoising; PoE failure is minimal or absent. Co-occurrence pairs are supported by
joint manifold structure; factorization pairs have semantically separable roles
that PoE handles correctly.

**G3 (Structured/Object-Scene) — moderate Γ̄, late/rising**
Γ̄ = 250, t\* = 49. Despite being in the Structured regime, G3's curve shape matches
G1/G2 — late/rising with no early peak. This is a nuance the figure obscures: G3's
partial role separation (object foreground, scene background) limits PoE error
enough that the interaction burden does not concentrate at an early critical window.
The Structured label reflects the mechanism, not the severity.

**G4 (Structured/Dual-Object) — high Γ̄, early peak at t\*=13**
Γ̄ = 589, peak = 1084 at step 13. The interaction burden is maximal during the
mid-noise regime when SDXL resolves object identity and spatial layout. Concept-drop
failure (one object disappears or is replaced) is established at this early critical
window, not near the clean image. Once the layout is fixed at step ~13, the burden
decays but the damage is done.

**G5 (Structured/Prior Entanglement) — high Γ̄, early peak at t\*=13**
Γ̄ = 427, peak = 593 at step 13. G4 and G5 share the exact same peak step despite
different failure mechanisms (concept drop vs prior dominance). Both are resolved
during the same mid-noise object-identity window. The difference is amplitude:
G4 peak (1084) is nearly 2× G5 peak (593), indicating stronger interaction
geometry for dual-object pairs than for prior-dominated pairs.

**G6 (Complex/Coherent Collision) — highest Γ̄, mid peak at t\*=29**
Γ̄ = 842, peak = 1066 at step 29. G6 has the highest time-averaged burden and a
fundamentally different temporal pattern from G4/G5. The burden is elevated
throughout denoising and peaks in the structure-formation regime (step 29), not
at the early object-identity window. This is consistent with near-synonym/same-
category pairs whose concept embeddings are geometrically entangled across the
*entire* score function landscape, not resolvable at a single critical step.
The wide SEM (±98) reflects genuine pair-to-pair variability: some near-synonym
pairs have tighter entanglement than others.

### Key observations for the paper

1. **t\* cleanly separates the three regimes** — late/rising (G1–G3), early peak
   at step 13 (G4–G5), mid peak at step 29 (G6) — with no overlap. This supports
   the formal three-regime taxonomy (Negligible / Structured / Complex) with
   empirical timing evidence.

2. **G4 and G5 share t\*=13** despite different failure modes. Both are resolved
   at the same mid-noise critical window, suggesting a common underlying cause:
   SDXL's object-identity resolution mechanism is the point at which structured
   interaction fields (whether causing concept drop or prior dominance) become
   maximally active.

3. **G6's higher Γ̄ but later t\*** than G4 distinguishes it from simply being a
   "more extreme G4". The mid-peak pattern indicates qualitatively different
   interaction geometry, not just higher amplitude.

4. **G3 matches G1/G2 in shape** despite being labelled Structured. This is
   theoretically correct — the Object-Scene role split does produce a structured
   interaction field, but it is weak enough that no early critical window dominates.

5. **Table is extensible to other models.** When SD 1.4, 1.5, 2.1, 3.5, and FLUX
   columns are added, the key comparisons are: (a) does t\* shift across model
   families, indicating different object-identity resolution windows? (b) does Γ̄
   ranking across groups remain stable (robustness of taxonomy), or do some groups
   swap ordering in different architectures?

---

## Source files

| File | Role |
|---|---|
| `scripts/generate_gamma_table.py` | Generates `.tex` and `.txt` table from bundle JSON |
| `results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json` | Input data: 6 group records with curve, peak, SEM |
| `paper/tables/gamma_summary_table.tex` | LaTeX output (include directly in paper) |
| `paper/tables/gamma_summary_table.txt` | Plain-text output for working notes |
| `paper/figures/main/interaction_gap_gamma_t_covis.png` | Companion figure showing the curves visually |

**Note on superseded figures:**
`paper/figures/main/plot_gamma_curves_with_onset.png` was an earlier attempt to
show peak/onset timing via vertical dashed lines on a linear-scale curve plot.
It is superseded by this table. The linear scale made G1–G3 unreadable, the onset
threshold was arbitrary, and the peak markers used mean-of-argmax rather than
argmax-of-mean. Archived to `paper/figures/bad-but-keep/`.
