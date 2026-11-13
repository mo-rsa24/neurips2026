# Figure Pipeline

`plans/06_figure_metric_recommendations.md` is the authority for figure role, metric priority, and main-text versus appendix status. This file is the operational runbook. Its job is to tell you, at any phase of the project, what data you should already have, what script to run next, what that script produces, how it fits into the paper narrative, and what caveats apply.

## Paper Scope

- Main-paper backbone: SDXL only.
- Current evidence tier: **6 groups × 3 pairs × 3 seeds = 54 pair-seed records (local pilot)**. The previous 5-seed × 10-pair × 6-group cluster pilot is preserved at git tag `cluster-pilot-5seeds-baseline` and remains the target final-run scope.
- Canonical taxonomy source: `scripts/taxonomy_manifest.py`.
- Main thesis: semantic prompting and PoE share the same Bayes base term; semantic prompting differs by implicitly supplying the interaction field that raw PoE omits.
- Main-text order: theory first, diagnosis first, pilot first.
- Reachability (`p*`) is appendix-only.
- Broad correction-method comparisons are out of scope for the main text.

## One-Minute Decision Guide

Use this to decide where to jump in.

### If you already have `$NEURIPS_ROOT/experiments/pilot_6x3x3` (local) or `/datasets/mmolefe/neurips2026/pilot_5seeds` (cluster)

Start at `Phase B`.

This is the most likely path for your current state.

### If you do not yet have pilot generation outputs

Start at `Phase A`. Local runs use `scripts/run_pilot_local.sh` and the trimmed manifest `manifests/sdxl_paper_roster_pilot_6x3x3.json`. Cluster runs use the SLURM scripts and the full roster at git tag `cluster-pilot-5seeds-baseline`.

### If you already have pilot outputs and only want the paper figures

Run:

1. `Phase B` validation
2. `Phase C` qualitative figures
3. `Phase D` semantic probes
4. `Phase E` SDXL-native metrics bundle
5. `Phase F` main-text quantitative figures

### If you only want appendix reachability figures

Run `Phase G` after `Phase B`.

## Canonical Representative Pairs

Use the manifest representatives exactly:

- G1 `a butterfly` × `a flower meadow`
- G2 `a dog` × `oil painting style`
- G3 `a picnic table` × `a snowstorm`
- G4 `a typewriter` × `a cactus`
- G5 `fluffy` × `a stone`
- G6 `a cat` × `a dog`

## MDS Caveat

`trajectory_3x2_sdxl.png` is a shared-noise path-geometry figure. It shows divergence of denoising paths under shared initialization. It is not a semantic embedding and should not be used as a semantic-equivalence argument.

## Environment

Local (6×3×3, current default):

```bash
export NEURIPS_ROOT="/home/molef/PhD/neurips2026"
export PILOT_DIR="$NEURIPS_ROOT/experiments/pilot_6x3x3"
export SDXL_BUNDLE="$NEURIPS_ROOT/results/sdxl_pilot_bundle"
export FIGURES_DIR="$NEURIPS_ROOT/paper/figures"
export REPORT_DIR="$NEURIPS_ROOT/results/report_bundle_sdxl"
export ORACLE_ROOT="$NEURIPS_ROOT/experiments/prototypes/oracle_gap_sdxl"
export ROSTER_MANIFEST="$NEURIPS_ROOT/manifests/sdxl_paper_roster_pilot_6x3x3.json"
export CONDA_ENV="jaxstack"

mkdir -p "$SDXL_BUNDLE" "$FIGURES_DIR" "$REPORT_DIR"
cd "$NEURIPS_ROOT"
```

Cluster (5-seed × 10-pair, preserved at git tag `cluster-pilot-5seeds-baseline`):

```bash
export NEURIPS_ROOT="/home-mscluster/mmolefe/Playground/PhD/neurips2026"
export PILOT_DIR="/datasets/mmolefe/neurips2026/pilot_5seeds"
export ROSTER_MANIFEST="$NEURIPS_ROOT/manifests/sdxl_paper_roster.json"
```

## What Each Script Does

This section is the map from repo scripts to paper roles.

### Generation scripts

- `scripts/run_taxonomy_with_sdipc.py`
  - Core generator.
  - Produces the pilot data itself: solo `A`, solo `B`, monolithic `A∧B`, `PoE`, and optional `pstar_sdipc`.
  - Writes decoded images, trajectory flats, and `grid_assets.json`.
  - This is the fundamental data-creation script.

- `slurm_scripts/run_pilot.sh`
  - Cluster wrapper for G1-G5.
  - Uses the frozen roster manifest.
  - Intended for the paper pilot generation.
  - Launches `scripts/run_taxonomy_with_sdipc.py` on 3 nodes and 6 workers total.

- `slurm_scripts/run_pilot_g6.sh`
  - Canonical G6 cluster wrapper.
  - Uses the hard-collision G6 paper roster, with `a_cat__x__a_dog` as the representative pair.
  - Paper-facing role: generate the destructive same-slot collision cases that are intentionally separated from the more compositionally compatible animal-neighbor pairs.
  - Use this when you need the full paper G6 split on one node with two workers.

- `scripts/repair_sdipc_pass.py`
  - Repairs missing `pstar_sdipc` outputs after a partial run.
  - Only use it when the base four conditions are present but `pstar_sdipc` is missing.

- `slurm_scripts/repair_sdipc.sh`
  - Two-GPU Slurm wrapper for `scripts/repair_sdipc_pass.py`.
  - Operational repair job, not a main narrative script.

### Qualitative figure scripts

- `scripts/render_taxonomy_paper_figure.py`
  - Renders the shared-noise trajectory overview, decoded endpoint panels, and seed sheets.
  - Main narrative role: reader orientation and qualitative path geometry.

### Semantic evaluation scripts

- `scripts/eval_joint_probes.py`
  - Primary output-level semantic evaluator.
  - **Unified 5-probe set** applied identically to G1/G3/G4/G5/G6: `a_present`, `b_present`,
    `both_present`, `distinct_entities`, `one_dominant` (negative). G2 uses `content_preserved`
    + `factor_applied` and is reported separately.
  - `joint_correctness_score = mean(effective_score over 5 probes)` — no tiers, no gates.
    Group-comparable because all groups face the same instrument.
  - Main paper semantic metric.

- `scripts/eval_blip_vqa.py`
  - Secondary semantic evaluator.
  - Produces marginal concept-presence scores.
  - Supportive only.

- New plot routes (via `scripts/plot_gap_analysis.py`):
  - `--plot joint_probes_corrected` → `plot_joint_probe_corrected_groupwise.png`
    Grouped bar: unified joint correctness per group × condition. G1/G3–G6 are now
    group-comparable on the same 5-probe basis.
  - `--plot probe_breakdown` → `plot_probe_breakdown_groupwise.png`
    Per-probe subplot: shows each of the 5 probes independently for mono vs PoE across
    groups. Diagnostic transparency figure. G2 excluded.
  - `--plot rep_pair_probes` → `plot_representative_pair_probes.png`
    3×2 grid of representative pairs (one per group). Each panel: probe bar chart for the
    exact representative pair and seed shown in the paper's qualitative figure (seed=2),
    with decoded mono and PoE images below.

- `scripts/render_group_probe_endpoint_hybrid.py`
  - Combines representative decoded endpoints with probe summaries.
  - Pair-specific by default; only becomes groupwise when `--metric-scope group` is passed explicitly.
  - Good bridge figure for appendix / debug / illustrative use, but not the main semantic figure.

### Quantitative bundle and plot scripts

- `scripts/build_sdxl_pilot_gap_metrics.py`
  - Main-paper quantitative entry point.
  - Reads existing SDXL pilot assets and builds the metrics bundle without rerunning SD3.5.

- `scripts/plot_gap_analysis.py`
  - Main plotting CLI.
  - Reads the SDXL-native bundle and renders both legacy numbered plots and the new named paper plots.

- `scripts/build_gap_report_bundle.py`
  - Packages the paper-facing figure exports and summary tables.

### Optional mechanistic / appendix scripts

- `prototypes/oracle_gap_sdxl/run_diagnostics.py`
  - Runs representative oracle-vs-PoE diagnostics in `single` mode.
  - Aggregates grouped oracle summaries in `--mode groupwise`.
  - Promote grouped oracle figures to main text only if coverage is broad enough.

- `scripts/plot_endpoint_semantic_map.py`
  - Optional CLIP endpoint semantic map.
  - Useful as a semantic-basin companion.
  - Not on the critical path.

## Expected Pilot Layout

```text
$PILOT_DIR/
  seed_42/
    group1_cooccurrence/
      a_butterfly__x__a_flower_meadow/
        solo_a.png
        solo_b.png
        monolithic.png
        poe.png
        pstar_sdipc.png                  # appendix-only reachability asset
        grid_assets.json
        trajectory_flat_prompt_a.npy
        trajectory_flat_prompt_b.npy
        trajectory_flat_monolithic.npy
        trajectory_flat_poe.npy
        trajectory_flat_pstar_sdipc.npy
  seed_1/
  seed_2/
  seed_3/
  seed_4/
  logs/
```

## Phase A: Create the Pilot Data

Use this phase only if the pilot root is missing or incomplete.

### A0. Generate the local 6x3x3 pilot (current default)

Single launcher covers all six groups against the trimmed manifest:

```bash
export PILOT_DIR="$NEURIPS_ROOT/experiments/pilot_6x3x3"
export ROSTER_MANIFEST="$NEURIPS_ROOT/manifests/sdxl_paper_roster_pilot_6x3x3.json"
export CONDA_ENV="jaxstack"

bash scripts/run_pilot_local.sh
```

Two-GPU local variant:

```bash
NUM_WORKERS=2 GPU_IDS="0 1" bash scripts/run_pilot_local.sh
```

What it does:

- reads the 18 pairs (6 groups x 3) from `manifests/sdxl_paper_roster_pilot_6x3x3.json`
- runs seeds `42 1 2` (override with `SEEDS="..."`)
- writes directly into `$PILOT_DIR` with the same per-pair layout as the cluster pilot
- logs to `$PILOT_DIR/logs/local_worker_*.log`

Narrative role:

- this is the local-machine pilot corpus used by every later figure under the 6x3x3 scope; the broader 5-seed x 10-pair scope remains available at git tag `cluster-pilot-5seeds-baseline` for cluster runs.

### A1. Generate G1-G5 with the cluster wrappers

These Slurm launchers are paper-facing and roster-driven for G1-G5.

Submit on the three intended nodes:

```bash
export PILOT_DIR="/datasets/mmolefe/neurips2026/pilot_5seeds"
export CONDA_ENV="jaxstack"
export ROSTER_MANIFEST="$NEURIPS_ROOT/manifests/sdxl_paper_roster.json"

NODE_INDEX=0 sbatch slurm_scripts/run_pilot.sh
NODE_INDEX=1 sbatch slurm_scripts/run_pilot.sh
NODE_INDEX=2 sbatch slurm_scripts/run_pilot.sh
```

What it does:

- shards the G1-G5 roster over 6 workers total
- writes directly into `$PILOT_DIR`
- creates all five conditions when SD-IPC succeeds in-line
- logs to `$PILOT_DIR/logs/worker_*.log`

Narrative role:

- this is the shared-noise pilot corpus used by every later figure except the separate oracle prototype

### A2. Generate canonical hard-collision G6

The canonical paper G6 is the hard-collision roster defined in `scripts/taxonomy_manifest.py` and mirrored in `slurm_scripts/run_pilot_g6.sh`. Its representative pair is `a_cat__x__a_dog`, not the older compatible-collision animal-neighbor examples.

Preferred Slurm route:

```bash
export PILOT_DIR="/datasets/mmolefe/neurips2026/pilot_5seeds"
export CONDA_ENV="jaxstack"

sbatch slurm_scripts/run_pilot_g6.sh
```

What it does:

- launches the canonical 10-pair G6 hard-collision roster on one node
- splits work across two workers / two GPUs
- writes directly into `$PILOT_DIR`
- logs to `$PILOT_DIR/logs/g6_worker_0.log` and `$PILOT_DIR/logs/g6_worker_1.log`

Direct single-node command:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
python "$NEURIPS_ROOT/scripts/run_taxonomy_with_sdipc.py" \
  --output-dir "$PILOT_DIR" \
  --groups group6_coherent_collision \
  --seeds 42 1 2 3 4 \
  --grid-seed 42 \
  --num-inference-steps 50 \
  --guidance-scale 7.5
```

If you want a two-GPU manual shard on one node:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

CUDA_VISIBLE_DEVICES=0 USE_TF=0 PYTHONUNBUFFERED=1 \
python "$NEURIPS_ROOT/scripts/run_taxonomy_with_sdipc.py" \
  --output-dir "$PILOT_DIR" \
  --groups group6_coherent_collision \
  --seeds 42 1 2 3 4 \
  --grid-seed 42 \
  --num-inference-steps 50 \
  --guidance-scale 7.5 \
  --num-workers 2 \
  --worker-index 0 \
  --keep-clip-on-gpu \
  > "$PILOT_DIR/logs/g6_worker_0.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 USE_TF=0 PYTHONUNBUFFERED=1 \
python "$NEURIPS_ROOT/scripts/run_taxonomy_with_sdipc.py" \
  --output-dir "$PILOT_DIR" \
  --groups group6_coherent_collision \
  --seeds 42 1 2 3 4 \
  --grid-seed 42 \
  --num-inference-steps 50 \
  --guidance-scale 7.5 \
  --num-workers 2 \
  --worker-index 1 \
  --keep-clip-on-gpu \
  > "$PILOT_DIR/logs/g6_worker_1.log" 2>&1 &

wait
```

Narrative role:

- same as G1-G5, but this is the strongest-interaction group and should remain canonically aligned with `scripts/taxonomy_manifest.py`
- these pairs are meant to stress destructive same-slot identity conflict, not merely semantically compatible nearby-animal composition

### A3. Repair missing `pstar_sdipc`

Only do this if the base conditions already exist and some `pstar_sdipc` files are missing.

Single-node Slurm route:

```bash
sbatch slurm_scripts/repair_sdipc.sh
```

What it does:

- scans the pilot tree
- repairs pairs that have `poe.png` but are missing `pstar_sdipc.png`
- writes logs under `$PILOT_DIR/logs/repair_sdipc_worker_*.log`

Caveat:

- this is an operational recovery step, not the preferred first-pass generation path

## Phase B: Validate the Pilot Root

Run this phase whenever you already have `$PILOT_DIR` and want to know what to do next.

### B1. Check that the root exists

```bash
test -d "$PILOT_DIR" && echo "pilot root exists"
```

### B2. Check seed directories

```bash
find "$PILOT_DIR" -maxdepth 1 -type d -name 'seed_*' | sort
```

Expected:

- `seed_42`
- `seed_1`
- `seed_2`
- `seed_3`
- `seed_4`

### B3. Check qualitative assets

```bash
find "$PILOT_DIR" -name 'grid_assets.json' | wc -l
find "$PILOT_DIR" -name 'trajectory_flat_poe.npy' | wc -l
find "$PILOT_DIR" -name 'poe.png' | wc -l
```

Interpretation:

- if these counts look complete, proceed to `Phase C`
- if `poe.png` exists but `pstar_sdipc.png` is sparse, run `Phase A3`
- if the pair tree is incomplete or missing whole groups, go back to `Phase A`

### B4. Decide what to do next

Use this logic:

- Pilot root complete, no figure exports yet: go to `Phase C`
- Pilot root complete, no probes yet: go to `Phase D`
- Pilot root complete and probes exist, no quantitative bundle: go to `Phase E`
- SDXL bundle already exists: go to `Phase F`

### B5. Recommended next step for your current situation

If you already have results in `$NEURIPS_ROOT/experiments/pilot_6x3x3` (local) or `/datasets/mmolefe/neurips2026/pilot_5seeds` (cluster), the next thing to do is:

1. run the validation commands in `B2` and `B3`
2. if the pilot root is complete, jump straight to `Phase C`
3. then do `Phase D`
4. then do `Phase E`
5. then do `Phase F`

## Phase C: Qualitative Main-Text Figures

These figures are direct readers' orientation assets. They come from `$PILOT_DIR` itself.

### C1. Trajectory overview

```bash
python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode figure1 \
  --out "$FIGURES_DIR/trajectory_3x2_sdxl.png"
```

Paper role:

- main-text qualitative opener
- shared-noise path geometry only

### C2. Representative endpoints

```bash
python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode figure1_endpoints \
  --out "$FIGURES_DIR/representative_endpoints_3x2.png"
```

Paper role:

- decoded-image companion to the trajectory overview

### C3. Seed sheet

```bash
python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --mode figure_seed_sheet \
  --seeds 42 1 2 3 4 \
  --seed-condition poe \
  --out "$FIGURES_DIR/representative_seed_sheet_poe.png"
```

Paper role:

- qualitative pilot robustness support

## Phase D: Semantic Probes

This phase adds the output-level evidence. Joint probes are primary. BLIP-VQA is secondary.

### D1. Generate probe JSONs

At minimum, do this for seed 42, because that is the representative seed used throughout the qualitative stack.

```bash
python scripts/eval_joint_probes.py --data-dir "$PILOT_DIR/seed_42"
python scripts/eval_blip_vqa.py --data-dir "$PILOT_DIR/seed_42"
```

Outputs:

- `$PILOT_DIR/seed_42/joint_probe_scores.json`
- `$PILOT_DIR/seed_42/blip_vqa_scores.json`

### D2. Render the representative probe explainer comparison

```bash
python scripts/render_probe_explainer_panel.py \
  --data-dir "$PILOT_DIR" \
  --metrics-dir "$PILOT_DIR/seed_42" \
  --pair a_typewriter__x__a_cactus \
  --seed 42 \
  --conditions monolithic poe \
  --out "$FIGURES_DIR/joint_probe_explainer_mono_vs_poe.png"
```

Notes:

- This is a representative-pair figure only. It is not a groupwise summary.
- Default paper pair: `a_typewriter__x__a_cactus`.
- Fallback pair if the G4 representative fails semantic sanity review: `a_cat__x__a_dog`.
- The script prints a representative-gate report to stdout. If `automatic_gate_pass` is `false`, do not silently promote that pair into the paper; either justify it as a legibility-first explainer or rerun the command with a better representative pair.
- On the current `seed_42` pilot metrics, both `a_typewriter__x__a_cactus` and `a_cat__x__a_dog` fail the automatic gate even though they remain visually interpretable. If you want a gate-passing G4 explainer on the current pilot, choose another G4 pair such as `a_bathtub__x__a_streetlamp`, `a_birdcage__x__a_watering_can`, or `a_briefcase__x__a_ceramic_bowl`.
- Caption it as a pair-type-aware joint-probe explainer, not as a BLIP-only diagnostic.

### D3. Render groupwise semantic summaries

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_probes

python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_balance

python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot blip_vqa
```

Paper-facing semantic order:

1. `joint_probe_grouped_bar.png`
2. `plot_joint_balance_grouped_bar.png`
3. `blip_vqa_grouped_bar.png`

Interpretation rules:

- `joint_probe_grouped_bar.png` is the primary groupwise semantic figure.
- `plot_joint_balance_grouped_bar.png` decomposes semantic failure into joint coverage and dominance.
- `blip_vqa_grouped_bar.png` is marginal cue presence only; it is not joint correctness.

### D4. Optional pair-specific hybrid figures

These remain useful as supporting or appendix material, but they are not the paper's main semantic figures.

```bash
python scripts/render_group_probe_endpoint_hybrid.py \
  --data-dir "$PILOT_DIR" \
  --metrics-dir "$PILOT_DIR/seed_42" \
  --metric joint_probe \
  --pairs \
    a_butterfly__x__a_flower_meadow \
    a_dog__x__oil_painting_style \
    a_picnic_table__x__a_snowstorm \
    a_typewriter__x__a_cactus \
    fluffy__x__a_stone \
    a_cat__x__a_dog \
  --out "$FIGURES_DIR/joint_probe_endpoint_hybrid_3x2.png"

python scripts/render_group_probe_endpoint_hybrid.py \
  --data-dir "$PILOT_DIR" \
  --metrics-dir "$PILOT_DIR/seed_42" \
  --metric blip_vqa \
  --pairs \
    a_butterfly__x__a_flower_meadow \
    a_dog__x__oil_painting_style \
    a_picnic_table__x__a_snowstorm \
    a_typewriter__x__a_cactus \
    fluffy__x__a_stone \
    a_cat__x__a_dog \
  --out "$FIGURES_DIR/blip_vqa_endpoint_hybrid_3x2.png"
```

Caveats:

- These hybrid figures are pair-specific by default.
- If `--metric-scope group` is used, the bars summarize the full taxonomy group while the images remain illustrative representatives; say that explicitly in the caption.
- BLIP-VQA on single examples can produce false positives for broad scene cues or weak object evidence. Do not treat a pair-specific BLIP hybrid as strong evidence by itself.

## Phase E: Build the SDXL-Native Quantitative Bundle

This is the main-paper quantitative entry point. It uses the existing SDXL pilot assets directly and does not depend on the SD3.5 route.

```bash
python scripts/build_sdxl_pilot_gap_metrics.py \
  --pilot-dir "$PILOT_DIR" \
  --output-dir "$SDXL_BUNDLE" \
  --copy-probes
```

Core outputs:

- `$SDXL_BUNDLE/metrics/per_seed_distances.json`
- `$SDXL_BUNDLE/metrics/trajectory_distances.json`
- `$SDXL_BUNDLE/metrics/within_and_distances.json`
- `$SDXL_BUNDLE/metrics/run_config.json`
- `$SDXL_BUNDLE/metrics/joint_probe_scores.json` when probes exist
- `$SDXL_BUNDLE/metrics/blip_vqa_scores.json` when probes exist

Narrative role:

- this bundle is the canonical input to the main-text quantitative paper figures

## Phase E2: Semantic Basin Metrics (image-space, no re-generation needed)

This phase replaces the failed latent-MSE distributional figures (plots 06, 20, 21) with
image-space semantic metrics grounded in the interaction-field theory.
Run after Phase E and before Phase F.

### Why plots 06, 20, 21 are demoted

The within-PoE latent MSE noise floor exceeds the mono-PoE gap for every group (SNR < 1).
PoE's own stochastic collapse inflates the noise floor in exactly the groups where the
interaction term is largest, so normalizing does not rescue the signal. Plot 11 correctly
diagnoses this and is kept as a methodology-motivation figure with the caption:
"The latent MSE gap is dominated by stochastic variation (ratio < 1 for all groups),
confirming that semantic gap characterization requires image-space evaluation."

### E2.1 Fix the joint probe scores

The prior `joint_probe_scores.json` used `object_object` probes for all groups.
Re-run with the correct pair-type-aware probe sets:

```bash
python scripts/eval_joint_probes.py --data-dir "$PILOT_DIR/seed_42"
```

Verify output contains `factorized` probe records for G2 and `collision` records for G6.

### E2.2 Run CLIP semantic gap evaluation with embedding export

```bash
python scripts/eval_clip_semantic_gap.py \
  --data-dir "$PILOT_DIR" \
  --output "$SDXL_BUNDLE/metrics/clip_semantic_gap.json" \
  --save-embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --save-embeddings-index "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --device cuda
```

Outputs:
- `clip_semantic_gap.json` — per-pair/seed CLIP gap and solo coverage records (300 gap records expected)
- `clip_embeddings.npy` — raw CLIP embeddings, shape (N, 768)
- `clip_embeddings_index.json` — row-to-(pair, seed, condition) mapping

### E2.3 Compute variance asymmetry ratio

```bash
python scripts/eval_semantic_variance.py \
  --input      "$SDXL_BUNDLE/metrics/clip_semantic_gap.json" \
  --embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --index      "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --output     "$SDXL_BUNDLE/metrics/semantic_variance.json"
```

Output: `semantic_variance.json` — per-pair scalar `variance_ratio` (Var(PoE coverage)/Var(mono coverage))
and full-space `trace_cov_ratio` (tr(Cov_PoE)/tr(Cov_mono) in 768-dim CLIP space).
`ambiguous_pair=true` when both methods are legitimately multi-modal (ratio near 1, both variances high).
Interpretation: ratio >> 1 means PoE is metastable. Theoretically scales with |g_{12,t}|.
G1 pairs should have ratio near 1. G6 pairs should have the largest values.

### E2.4 Compute basin cluster entropy

```bash
python scripts/eval_basin_entropy.py \
  --embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --index      "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --output     "$SDXL_BUNDLE/metrics/basin_entropy.json" \
  --mode local
```

Output: `basin_entropy.json` — per-pair `entropy_mono`, `entropy_poe`, `entropy_delta`, `cluster_overlap`.
Interpretation: `entropy_delta > 0` means PoE assigns different semantic clusters across seeds.
High within-PoE entropy is the mechanistic signature of a trajectory near a basin boundary
induced by the omitted interaction term — not noise.

### E2.5 Render semantic basin figure

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot variance_basin
```

Output: `plot_variance_basin_groupwise.png` — variance asymmetry and entropy delta per group.

### E2.6 Render CLIP semantic gap figure

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot clip_semantic_gap
```

Output: `plot_clip_semantic_gap_groupwise.png`

### E2.7 Render corrected joint probe figure

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_probes_corrected
```

Output: `plot_joint_probe_corrected_groupwise.png`

## Phase F: Main-Text Quantitative Figures

These are the paper-critical regime figures.

### F1. Direct gap curves

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot direct_gap_curves
```

Why it matters:

- this is the clearest dynamic figure for when and how the semantic-vs-PoE gap departs from the within-anchor baseline

### F2. Temporal summary

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot temporal_gap_summary
```

Outputs:

- `plot_temporal_gap_summary_heatmap.png`
- `temporal_gap_summary.json`

### F3. Regime summary

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot regime_summary
```

Outputs:

- `plot_regime_summary_heatmap.png`
- `regime_summary.json`

### F4. Supporting main-text quantitative figures

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 06 \
  --taxonomy-view groupwise

python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 11 \
  --taxonomy-view groupwise

python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 20 \
  --taxonomy-view groupwise

python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 21 \
  --taxonomy-view groupwise
```

Main-text quantitative priority:

1. `plot_direct_gap_curves_groupwise.png`
2. `plot_11_within_and_noise_floor_groupwise.png`
3. `joint_probe_grouped_bar.png`
4. `plot_joint_balance_grouped_bar.png`
5. `blip_vqa_grouped_bar.png`
6. `plot_20_ecdf_groupwise.png`
7. `plot_21_jeffreys_heatmap_groupwise.png`
8. `plot_regime_summary_heatmap.png`

Supporting but still main-path:

- `plot_06_stacked_bar_groupwise.png`
- `plot_temporal_gap_summary_heatmap.png`
- `temporal_gap_summary.json`
- `regime_summary.json`

## Phase G: Appendix Reachability Figures

Run this only after the main-text figures exist.

### G1. Appendix qualitative reachability

```bash
python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode figure2 \
  --out "$FIGURES_DIR/trajectory_3x2_sdxl_sdipc.png"

python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode custom \
  --conditions prompt_a prompt_b monolithic poe pstar_sdipc \
  --out "$FIGURES_DIR/representative_endpoints_3x2_sdipc.png"
```

### G2. Appendix quantitative reachability

```bash
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 15 \
  --taxonomy-view groupwise

python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 17 \
  --taxonomy-view groupwise
```

Caveat:

- these figures are appendix-only and should not lead the paper argument

## Phase H: Oracle Diagnostics

Oracle-vs-PoE diagnostics support the mechanistic claim that the omitted interaction term is sometimes negligible and sometimes not.

### H1. Representative oracle evidence

Use the existing oracle prototype outputs under:

```bash
echo "$ORACLE_ROOT"
```

These remain the minimum required oracle evidence.

### H2. Optional grouped oracle aggregation

```bash
python -m prototypes.oracle_gap_sdxl.run_diagnostics \
  --mode groupwise \
  --data-dir "$ORACLE_ROOT" \
  --output-dir "$SDXL_BUNDLE/metrics"
```

Outputs:

- `oracle_gap_groupwise_summary.json`
- `plot_oracle_gap_groupwise.png`

Promotion rule:

- promote this figure only when grouped outputs cover all six groups with enough pair summaries to be representative; otherwise keep oracle evidence representative-only

## Phase H2: Spatial-Interaction Methods (M2/M3 prototype)

This phase covers the `prototypes/spatial_interaction_sdxl/` work. It implements an M1/M2/M3 decomposition of the omitted interaction field and proposes two partial corrections targeted at the spatial co-occurrence component (G6 cat × dog focus). Everything is appendix-tier in current paper scope.

See [plans/08_spatial_interaction_project_plan.md](plans/08_spatial_interaction_project_plan.md) for the full design.

### H2.1 Diagnostics phase (no synthesizer required)

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d1_orthogonality \
  --output-run-name d1
python -m prototypes.spatial_interaction_sdxl.diagnostics.d3_attention_overlap \
  --output-run-name d3 --pilot-dir "$PILOT_DIR" --resolutions 16 32
```

Outputs:

- `metrics/d1_rho.json` + `metrics/d1_rho_summary.json` (F1 source)
- `metrics/d3_overlap.json` + `metrics/d3_regression.json` (F3 source)

### H2.2 Train the embedding synthesizer (text-only)

```bash
python -m prototypes.spatial_interaction_sdxl.embeddings.train \
  --arch residual_mlp --num-steps 100000 --batch-size 64 \
  --output-name residual_mlp
```

Outputs `synthesizer/residual_mlp/{best.pt,last.pt,training_log.json}`.

### H2.3 Diagnostics that require the synthesizer

```bash
python -m prototypes.spatial_interaction_sdxl.diagnostics.d2_score_recovery \
  --output-run-name d2 --pilot-dir "$PILOT_DIR" \
  --synthesizer linear:.../linear/best.pt residual_mlp:.../residual_mlp/best.pt gated_attn:.../gated_attn/best.pt
python -m prototypes.spatial_interaction_sdxl.diagnostics.d4_decomposition \
  --output-run-name d4 --pilot-dir "$PILOT_DIR" \
  --synthesizer-path .../residual_mlp/best.pt
```

Outputs:

- `metrics/d2_recovery_per_step.json` + `metrics/d2_recovery_summary.json` (F2 source)
- `metrics/d4_split.json` + `metrics/d4_split_summary.json` (F4 source)

**DECISION GATE:** read F1-F4 against the table in
[plans/08_spatial_interaction_project_plan.md](plans/08_spatial_interaction_project_plan.md#decision-gate)
before any method run.

### H2.4 Method runs (gated on H2.3 outcome)

```bash
python -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode replace  --output-run-name m2_replace
python -m prototypes.spatial_interaction_sdxl.methods.m2_run_repair \
  --mode correction --output-run-name m2_correction
python -m prototypes.spatial_interaction_sdxl.methods.m3_run_adpoe \
  --output-run-name m3
python -m prototypes.spatial_interaction_sdxl.methods.m23_combined \
  --output-run-name m23
```

### H2.5 Score and aggregate

```bash
for label in m2_replace m2_correction m3 m23; do
  python -m prototypes.spatial_interaction_sdxl.eval.score_pilot_outputs \
    --method-run-dir "$SPATIAL_INTERACTION_OUT/$label" \
    --method-label   "$label"
done
python -m prototypes.spatial_interaction_sdxl.eval.aggregate_results \
  --output-dir "$SPATIAL_INTERACTION_OUT/aggregated" \
  --method poe       "$PILOT_DIR/joint_probe_scores.json" \
  --method monolithic "$PILOT_DIR/joint_probe_scores.json" \
  --method m2_replace  "$SPATIAL_INTERACTION_OUT/m2_replace/joint_probe_scores.json" \
  --method m2_correction "$SPATIAL_INTERACTION_OUT/m2_correction/joint_probe_scores.json" \
  --method m3          "$SPATIAL_INTERACTION_OUT/m3/joint_probe_scores.json" \
  --method m23         "$SPATIAL_INTERACTION_OUT/m23/joint_probe_scores.json"
```

### H2.6 Figures F1-F8

```bash
python -m prototypes.spatial_interaction_sdxl.figures.f1_orthogonality \
  --rho-json     "$SPATIAL_INTERACTION_OUT/d1/metrics/d1_rho.json" \
  --summary-json "$SPATIAL_INTERACTION_OUT/d1/metrics/d1_rho_summary.json" \
  --output       "$PAPER_FIGS/f1_orthogonality.png"
python -m prototypes.spatial_interaction_sdxl.figures.f2_score_recovery \
  --summary-json "$SPATIAL_INTERACTION_OUT/d2/metrics/d2_recovery_summary.json" \
  --output       "$PAPER_FIGS/f2_score_recovery.png"
python -m prototypes.spatial_interaction_sdxl.figures.f3_attention_overlap \
  --overlap-json "$SPATIAL_INTERACTION_OUT/d3/metrics/d3_overlap.json" \
  --joint-probe-json "$PILOT_DIR/joint_probe_scores.json" \
  --output       "$PAPER_FIGS/f3_attention_overlap.png"
python -m prototypes.spatial_interaction_sdxl.figures.f4_decomposition \
  --summary-json "$SPATIAL_INTERACTION_OUT/d4/metrics/d4_split_summary.json" \
  --output       "$PAPER_FIGS/f4_decomposition.png"
python -m prototypes.spatial_interaction_sdxl.figures.f5_m2_results \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --output       "$PAPER_FIGS/f5_m2_results.png"
python -m prototypes.spatial_interaction_sdxl.figures.f6_m3_results \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --m3-run-manifest "$SPATIAL_INTERACTION_OUT/m3/run_manifest.json" \
  --output       "$PAPER_FIGS/f6_m3_results.png"
python -m prototypes.spatial_interaction_sdxl.figures.f7_combined \
  --aggregated-json "$SPATIAL_INTERACTION_OUT/aggregated/aggregated_method_scores.json" \
  --m23-run-dir     "$SPATIAL_INTERACTION_OUT/m23" \
  --joint-probe-json "$SPATIAL_INTERACTION_OUT/m23/joint_probe_scores.json" \
  --output       "$PAPER_FIGS/f7_combined.png"
python -m prototypes.spatial_interaction_sdxl.figures.f8_qualitative_grid \
  --m2-run-dir  "$SPATIAL_INTERACTION_OUT/m2_replace" \
  --m3-run-dir  "$SPATIAL_INTERACTION_OUT/m3" \
  --m23-run-dir "$SPATIAL_INTERACTION_OUT/m23" \
  --output      "$PAPER_FIGS/f8_qualitative_grid.png"
```

Promotion rule:

- this phase is appendix-tier; promote to main text only after the canonical scope statement in `plans/00_canonical_scope_and_repo_truth.md` is renegotiated.

## Phase I: Optional Semantic Geometry

This is optional and not on the critical path.

```bash
python scripts/plot_endpoint_semantic_map.py \
  --data-dir "$PILOT_DIR" \
  --output "$FIGURES_DIR/plot_clip_endpoint_map.png"
```

Paper role:

- optional semantic-basin view for decoded endpoints
- endpoint-only, not trajectory-level semantics

## Phase J: Build the Report Bundle

This packages the paper-facing outputs and tables after the figures already exist or can be regenerated from the SDXL bundle.

```bash
python scripts/build_gap_report_bundle.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$REPORT_DIR"
```

## If You Have `$PILOT_DIR` Right Now

This is the concrete sequence to run next from your current state.

```bash
export NEURIPS_ROOT="/home/molef/PhD/neurips2026"
export PILOT_DIR="$NEURIPS_ROOT/experiments/pilot_6x3x3"
export SDXL_BUNDLE="$NEURIPS_ROOT/results/sdxl_pilot_bundle"
export FIGURES_DIR="$NEURIPS_ROOT/paper/figures"
cd "$NEURIPS_ROOT"
```

### 1. Validate the pilot root

```bash
find "$PILOT_DIR" -maxdepth 1 -type d -name 'seed_*' | sort
find "$PILOT_DIR" -name 'grid_assets.json' | wc -l
find "$PILOT_DIR" -name 'trajectory_flat_poe.npy' | wc -l
```

### 2. Make the qualitative figures

```bash
python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode figure1 \
  --out "$FIGURES_DIR/trajectory_3x2_sdxl.png"

python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --seed 42 \
  --mode figure1_endpoints \
  --out "$FIGURES_DIR/representative_endpoints_3x2.png"

python scripts/render_taxonomy_paper_figure.py \
  --data-dir "$PILOT_DIR" \
  --mode figure_seed_sheet \
  --seeds 42 1 2 3 4 \
  --seed-condition poe \
  --out "$FIGURES_DIR/representative_seed_sheet_poe.png"
```

### 3. Build the seed-42 probe metrics

```bash
python scripts/eval_joint_probes.py --data-dir "$PILOT_DIR/seed_42"
python scripts/eval_blip_vqa.py --data-dir "$PILOT_DIR/seed_42"
```

### 4. Render semantic figures

```bash
python scripts/render_probe_explainer_panel.py \
  --data-dir "$PILOT_DIR" \
  --metrics-dir "$PILOT_DIR/seed_42" \
  --pair a_typewriter__x__a_cactus \
  --seed 42 \
  --conditions monolithic poe \
  --out "$FIGURES_DIR/joint_probe_explainer_mono_vs_poe.png"

python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_probes

python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_balance

python scripts/plot_gap_analysis.py \
  --data-dir "$PILOT_DIR/seed_42" \
  --output-dir "$FIGURES_DIR" \
  --plot blip_vqa
```

### 5. Build the SDXL-native bundle

```bash
python scripts/build_sdxl_pilot_gap_metrics.py \
  --pilot-dir "$PILOT_DIR" \
  --output-dir "$SDXL_BUNDLE" \
  --copy-probes
```

### 6. Run Phase E2 semantic basin metrics

```bash
# E2.1 — fix joint probe scores (pair-type-aware)
python scripts/eval_joint_probes.py --data-dir "$PILOT_DIR/seed_42"

# E2.2 — CLIP gap + raw embedding export
python scripts/eval_clip_semantic_gap.py \
  --data-dir "$PILOT_DIR" \
  --output "$SDXL_BUNDLE/metrics/clip_semantic_gap.json" \
  --save-embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --save-embeddings-index "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --device cuda

# E2.3 — variance asymmetry (scalar proxy + full-space trace-of-covariance)
python scripts/eval_semantic_variance.py \
  --input      "$SDXL_BUNDLE/metrics/clip_semantic_gap.json" \
  --embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --index      "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --output     "$SDXL_BUNDLE/metrics/semantic_variance.json"

# E2.4 — basin cluster entropy (local per-pair clustering)
python scripts/eval_basin_entropy.py \
  --embeddings "$SDXL_BUNDLE/metrics/clip_embeddings.npy" \
  --index      "$SDXL_BUNDLE/metrics/clip_embeddings_index.json" \
  --output     "$SDXL_BUNDLE/metrics/basin_entropy.json" \
  --mode local
```

### 7. Render the main-text quantitative figures

```bash
# Semantic basin figure (new — variance asymmetry + entropy delta)
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot variance_basin

# Channel A: CLIP semantic gap
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot clip_semantic_gap

# Channel B: corrected joint probes
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot joint_probes_corrected

# Latent SNR figure (kept as methodology-motivation, not main evidence)
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot 11 \
  --taxonomy-view groupwise

# Regime summary heatmap (extended with variance_ratio and entropy_delta columns)
python scripts/plot_gap_analysis.py \
  --data-dir "$SDXL_BUNDLE" \
  --output-dir "$FIGURES_DIR" \
  --plot regime_summary
```

That sequence is the main paper path. Plots 06, 20, and 21 are demoted (see Final Paper Figure Set).

## Final Paper Figure Set

Main text:

- `trajectory_3x2_sdxl.png`
- `representative_endpoints_3x2.png`
- `representative_seed_sheet_poe.png`
- `joint_probe_explainer_mono_vs_poe.png`
- `plot_11_within_and_noise_floor_groupwise.png`  ← reframed: motivates move to image-space metrics
- `plot_clip_semantic_gap_groupwise.png`           ← Channel A primary (replaces plot_06, plot_20, plot_21)
- `plot_joint_probe_corrected_groupwise.png`       ← Channel B primary (replaces joint_probe_grouped_bar.png)
- `plot_joint_balance_grouped_bar.png`             ← regenerated with corrected probes
- `plot_variance_basin_groupwise.png`              ← new: variance asymmetry + basin entropy
- `blip_vqa_grouped_bar.png`
- `plot_regime_summary_heatmap.png`                ← extended with variance_ratio and entropy_delta columns
- `plot_oracle_gap_groupwise.png`                  ← only if grouped oracle aggregation exists

Demoted from main text (latent MSE signal dominated by noise floor, SNR < 1):

- `plot_direct_gap_curves_groupwise.png`    → appendix or drop
- `plot_20_ecdf_groupwise.png`              → drop from main text
- `plot_21_jeffreys_heatmap_groupwise.png`  → drop from main text
- `plot_06_stacked_bar_groupwise.png`       → appendix or drop

Appendix:

- `joint_probe_endpoint_hybrid_3x2.png`
- `blip_vqa_endpoint_hybrid_3x2.png`
- `trajectory_3x2_sdxl_sdipc.png`
- `representative_endpoints_3x2_sdipc.png`
- `plot_15_pstar_kde_groupwise.png`
- `plot_17_pstar_strip_groupwise.png`
- `plot_clip_endpoint_map.png`

## Validation Checklist

- `plans/06_figure_metric_recommendations.md` remains the authority when this file and the plan diverge.
- The canonical G6 representative pair is `a cat` × `a dog` (contrastive collision — one concept visibly dominates).
- Pair-specific semantic figures say so explicitly in the title or caption.
- Groupwise semantic figures say so explicitly in the title or caption.
- MDS is described as qualitative path geometry, not semantic equivalence.
- The main quantitative route starts with `build_sdxl_pilot_gap_metrics.py` followed by Phase E2.
- `plot_joint_probe_corrected_groupwise.png` appears ahead of BLIP-VQA in paper-facing ordering.
- `joint_probe_scores.json` must be verified to contain pair-type-aware probe sets (factorized for G2, collision for G6).
- `plot_11` is captioned as a methodology-motivation figure, not a main evidence figure.
- Plots 06, 20, 21 are demoted; do not appear in main text.
- Oracle diagnostics have a dedicated phase.
- Reachability assets are visibly confined to appendix-only flow.
- No SD3.5 wording remains in the main-paper execution path.
