# Multiseed trajectory figures — kept but not for paper

## multiseed_combined_terminal_overlays_raw_latent_mds_NOISY.png
Raw latent MDS (joint across seeds) + terminal image overlays.

**Why not used:** Cross-seed latent offset (~230 units) dominates the 2D
projection; within-seed condition separation (~100 units) is buried in
cross-seed drift.  Paths have no consistent direction across seeds.
Reviewers would ask why the trajectories are chaotic.

**What it was trying to show:** All 4 conditions start at shared x_T and
diverge differently during denoising — a latent dynamics claim.

**Why this can't be easily fixed:** The claim is about structured early
divergence in 65K-dim latent space.  No 2D projection of the full latent
cleanly recovers this because spatial/background variance dominates semantic
variance.  CLIP projections address semantic content but ignore dynamics.
Per-seed MDS + Procrustes fixes the cross-seed noise but the within-seed
MDS is still dominated by low-level structure.

**Better evidence for this claim:** Γ_t^ref curves (Figure 1) already show
the structured divergence quantitatively and cleanly.  The trajectory figure
is redundant given Γ_t^ref.
