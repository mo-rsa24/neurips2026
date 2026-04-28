"""Diagnostics D1 / D2 / D3 / D4 for the spatial-interaction prototype.

D1 (orthogonality), D3 (attention overlap) need only the pilot data and
text/UNet forward passes. D2 (score recovery) and D4 (operational
decomposition) additionally require a trained embedding synthesizer.
"""
