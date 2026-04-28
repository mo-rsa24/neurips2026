"""Attention-Disjointness PoE (M3-spatial) sub-package.

- :mod:`gradient_attention` registers a cross-attention processor that
  retains autograd through cross-attention only (self-attention stays fused
  / no-grad to manage memory).
- :mod:`overlap_loss` defines the disjointness losses
  (``iou_soft``, ``js_divergence``, ``mass_overlap``) and token-group
  selection helpers.
- :mod:`adpoe_sampler` runs the inner-loop AD-PoE sampler.
"""
