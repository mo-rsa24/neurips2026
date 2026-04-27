# 12 Minimal Joint Probes

## Goal

Build a minimal pair-aware semantic probe layer that goes beyond marginal cue presence.

## Why This Stage Exists

The repo’s main output-level semantic claim is not just that images differ, but that joint correctness must be judged in a pair-aware way.

## What You Should Build

For a small number of pair types, define explicit probe questions such as:

- are both concepts present?
- is one concept dominating the other?
- is there a merged or hybrid failure?

Then roll them into a minimal `joint_correctness_score`.

Start with two regimes:

- one co-occurrence-like case
- one collision-like case

## Minimal Functions/Classes To Write

- `probe_spec_for_pair_type(pair_type)`
- `score_probe_answers(answer_dict)`
- `joint_correctness_score(scored_probes)`
- `render_probe_scorecard(image, probe_scores, out_path)`

## Expected Console Prints

- pair slug
- pair type
- each probe score
- final joint correctness score

## Expected Saved Artifacts

- `rebuild_outputs/12_probes/joint_probe_scores.json`
- `rebuild_outputs/12_probes/scorecard_<pair>.png`

## Visualization Output To Produce Before Moving On

- one scorecard or explainer figure for one pair showing image plus probe outcomes

## What Repo File(s) This Eventually Corresponds To

- [scripts/eval_joint_probes.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/eval_joint_probes.py)
- [scripts/render_probe_explainer_panel.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/render_probe_explainer_panel.py)

## What To Ignore For Now

- full pair-type taxonomy coverage
- polished thresholds
- all production probe variants

## Mastery Checkpoint

You can explain:

- why marginal presence is not enough
- how pair type changes the meaning of “success”
- why G6 needs different semantic logic than G2

## Stop Condition

Do not move on until you can produce one interpretable probe scorecard and one JSON file of probe results.
