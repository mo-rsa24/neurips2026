# Scripts

Test fixtures for exercising the prototype end-to-end. The canonical pilot
generator [`scripts/run_taxonomy_with_sdipc.py`](../../../scripts/run_taxonomy_with_sdipc.py)
is the right tool when the sibling `eccv2026` repo is on the same machine
(it imports `run_taxonomy_qualitative_sdxl` from there). Use it via the
flags in `FIGURE_PIPELINE.md` Phase A — there is no need for a separate
mini generator now that the dependency is available.

For a tiny test fixture (G6, 3 pairs, 1 seed), the canonical command is:

```bash
PYTHONPATH=/home/molefe/PhD/eccv2026/scripts:/home/molefe/PhD/neurips2026 \
HF_HUB_OFFLINE=1 HF_HOME=/home/molefe/PhD/neurips2026/.hf_cache \
python /home/molefe/PhD/neurips2026/scripts/run_taxonomy_with_sdipc.py \
  --output-dir "$PILOT_DIR" \
  --groups group6_coherent_collision \
  --max-per-group 3 \
  --seeds 42 \
  --num-inference-steps 25 \
  --execution-mode base_only \
  --no-sdipc \
  --skip-existing
```

## `synthetic_joint_probes.py` — placeholder probe scores

Some figures (F3, F5, F6, F7, aggregation) read
`joint_probe_scores.json` written by the canonical `scripts/eval_joint_probes.py`.
That evaluator pulls a BLIP-VQA model; if you don't want to run it, this
script writes a *synthetic* file with the same schema, populated with
deterministic random scores stratified so the qualitative ordering
(G1/G2 high → G6 low) shows up in the figures.

```bash
# Pilot baselines (PoE + monolithic + singletons) under $PILOT_DIR
python -m prototypes.spatial_interaction_sdxl.scripts.synthetic_joint_probes \
  --data-dir "$PILOT_DIR" --include-baselines --method-label poe

# Per method:
python -m prototypes.spatial_interaction_sdxl.scripts.synthetic_joint_probes \
  --data-dir "$SPATIAL_INTERACTION_OUT/m2_replace/probe_input" \
  --method-label m2_replace \
  --output "$SPATIAL_INTERACTION_OUT/m2_replace/joint_probe_scores.json"
```

The JSON sets ``"synthetic": true`` at the top level and on every record,
so anything you compute on top is honestly tagged.

**Do not use this for paper claims.** It is a wiring test only.

## End-to-end test sequence on this node

```bash
export PILOT_DIR="$HOME/PhD/neurips2026/experiments/mini_pilot"
export SPATIAL_INTERACTION_OUT="$HOME/PhD/neurips2026/experiments/prototypes/spatial_interaction_sdxl"
export PAPER_FIGS="$HOME/PhD/neurips2026/paper/figures/spatial_interaction"

# 1. Generate pilot fixture
python -m prototypes.spatial_interaction_sdxl.scripts.mini_pilot \
  --out-dir "$PILOT_DIR" --n-pairs-per-group 3 --seeds 42 1 2 \
  --num-inference-steps 25 --skip-existing

# 2. Synthesize probe scores so F3/F5/F6/F7 work
python -m prototypes.spatial_interaction_sdxl.scripts.synthetic_joint_probes \
  --data-dir "$PILOT_DIR" --include-baselines --method-label poe

# 3. Run diagnostics + figures (same commands as the main run sequence,
#    but everything resolves against the mini pilot).
```
