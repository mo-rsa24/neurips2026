"""Smoke test: every public module imports cleanly."""

from __future__ import annotations


def test_top_level_imports() -> None:
    from prototypes.spatial_interaction_sdxl import config, runtime  # noqa: F401


def test_subpackage_imports() -> None:
    from prototypes.spatial_interaction_sdxl.embeddings import (  # noqa: F401
        dataset,
        infer,
        synthesizer,
    )
    from prototypes.spatial_interaction_sdxl.attention import (  # noqa: F401
        adpoe_sampler,
        gradient_attention,
        overlap_loss,
    )
    from prototypes.spatial_interaction_sdxl.diagnostics import (  # noqa: F401
        d1_orthogonality,
        d2_score_recovery,
        d3_attention_overlap,
        d4_decomposition,
        shared,
    )
    from prototypes.spatial_interaction_sdxl.methods import (  # noqa: F401
        m23_combined,
        m2_run_repair,
        m3_run_adpoe,
    )
    from prototypes.spatial_interaction_sdxl.figures import (  # noqa: F401
        _common,
        f1_orthogonality,
        f2_score_recovery,
        f3_attention_overlap,
        f4_decomposition,
        f5_m2_results,
        f6_m3_results,
        f7_combined,
        f8_qualitative_grid,
    )
