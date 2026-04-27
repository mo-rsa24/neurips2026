# 15 Report Bundle And Repo Alignment

## Goal

Align the rebuilt mini-stack with the current repo’s canonical artifact, metric, and figure conventions.

## Why This Stage Exists

By now you have rebuilt the logic in miniature. This stage connects your clean-room understanding back to the actual current repo, including where the production code is broader, messier, or more historical.

## What You Should Build

Write a mapping document for yourself that connects each rebuilt stage to:

- the corresponding current repo file
- the artifact names used in the repo
- what extra complexity the current repo adds
- whether that extra complexity is scientifically necessary or mostly operational

Also define a minimal “report bundle” layout for your rebuilt outputs:

- metrics JSON
- representative figures
- grouped figures
- one run config

## Minimal Functions/Classes To Write

No required new code. If you want, add one tiny packager:

- `build_report_bundle(src_root, out_root)`

## Expected Console Prints

- files copied or summarized
- missing expected artifacts

## Expected Saved Artifacts

- `rebuild_outputs/15_report/report_manifest.json`
- a small organized directory of copied plots and metrics

## Visualization Output To Produce Before Moving On

- one final summary contact sheet or overview markdown table of rebuilt outputs

## What Repo File(s) This Eventually Corresponds To

- [scripts/build_gap_report_bundle.py](/home-mscluster/mmolefe/Playground/PhD/neurips2026/scripts/build_gap_report_bundle.py)
- [results/sdxl_pilot_bundle/metrics/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/results/sdxl_pilot_bundle/metrics)
- [paper/figures/](/home-mscluster/mmolefe/Playground/PhD/neurips2026/paper/figures)

## What To Ignore For Now

- final paper prose
- appendix material
- all historical plot ids

## Mastery Checkpoint

You can explain:

- how your rebuilt stack maps to the current repo
- which parts of the current repo are conceptually essential
- which parts are packaging, compatibility, or scale-up logic

## Stop Condition

Do not move on until you can map your rebuilt outputs back onto the current canonical stack without confusion.
