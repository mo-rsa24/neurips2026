# 00 Readme And Rules

## Goal

Define the operating rules for rebuilding this codebase from scratch so the implementation stays legible and under your control.

## Why This Stage Exists

Large AI-generated codebases become opaque because they mix first-principles logic, library plumbing, filesystem conventions, plotting glue, and historical leftovers too early. This stage prevents that failure by forcing a build discipline before any code is written.

## What You Should Build

Write a short `rebuild_notes.md` or notebook page for yourself that records:

- the canonical target: SDXL, 5-seed pilot, six-group taxonomy
- the current main scientific comparison: `monolithic` versus `poe`
- the rule that each new stage must end with an observable artifact
- the rule that no later-stage abstraction is allowed until the current stage is visually verified

## Minimal Functions/Classes To Write

No code yet. Only a personal build checklist with these headings:

- stage name
- file to write
- expected console print
- expected artifact
- expected visualization
- stop condition

## Expected Console Prints

None.

## Expected Saved Artifacts

- one personal notes file outside the main repo logic if you want it

## Visualization Output To Produce Before Moving On

None. The visualization rule starts at Stage 1.

## What Repo File(s) This Eventually Corresponds To

- [course/README.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/course/README.md)
- [plans/00_canonical_scope_and_repo_truth.md](/home-mscluster/mmolefe/Playground/PhD/neurips2026/plans/00_canonical_scope_and_repo_truth.md)

## What To Ignore For Now

- all large scripts under `scripts/`
- paper figure ordering
- correction methods
- SD-IPC
- Slurm wrappers

## Mastery Checkpoint

You can state, from memory:

- what the canonical destination is
- what the core comparison is
- what the per-stage build discipline is
- why you are not starting from the existing large files

## Stop Condition

Do not move on until you have written down your own stage checklist template and agreed to the rule: one function, one artifact, one visualization, then expand.
