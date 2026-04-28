"""Diagnostic visualizations.

These figures are intended for *debugging* and *sanity-checking* the
diagnostic pipeline before pilot-scale runs. They are not paper figures
(those live one level up in :mod:`prototypes.spatial_interaction_sdxl.figures`).

Most scripts here only consume the JSON outputs already written by
``diagnostics/d1`` ... ``d4`` and method runs; two of them
(``d1_pca``, ``d3_attention_overlay``) load SDXL to capture additional
artifacts that the diagnostics intentionally do not store.
"""
