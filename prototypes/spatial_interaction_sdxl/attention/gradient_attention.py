"""Gradient-friendly cross-attention capture.

The existing ``SDXLAttnProcessor`` from :mod:`attention_utils` calls
``.detach()`` before storing attention probabilities so that aggregation can
read them without holding the autograd graph. That is fine for diagnostics
that only inspect attention but it is incompatible with Attend-and-Excite
style x_t optimization, which needs ``∇_{x_t} L_overlap``.

This module provides:

- ``GradientSDXLAttnProcessor`` — an attention processor that *retains* the
  autograd graph through cross-attention only. Self-attention falls through
  to the fused SDPA path (no grad, no extra memory) — we only need cross
  maps for the overlap loss.
- ``GradientAttentionContext`` — a context manager that swaps the UNet's
  attention processors on entry and restores defaults on exit, even on
  exception. Exposes ``collect_attention()`` to return a populated
  ``SDXLAttentionStore`` with **live** attention tensors.

The intended call site is::

    with GradientAttentionContext(unet) as ctx:
        latents = latents.requires_grad_(True)
        ...   # forward pass A
        store_a = ctx.collect_attention()
        ctx.clear_step_store()
        ...   # forward pass B
        store_b = ctx.collect_attention()
    # processors are now restored
    map_a = aggregate_branch_attention(store_a, ...)
    map_b = aggregate_branch_attention(store_b, ...)
    loss = overlap(map_a, map_b)
    grad = torch.autograd.grad(loss, latents)[0]
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F

from attention_utils import SDXLAttentionStore, restore_processors


class GradientSDXLAttnProcessor:
    """Same shape contract as ``SDXLAttnProcessor`` but *does not* detach
    cross-attention probabilities before storing.

    Self-attention still uses fused SDPA so that the tens-of-thousands
    self-attention queries do not blow up memory.
    """

    def __init__(self, attnstore: SDXLAttentionStore, place_in_unet: str):
        self.attnstore = attnstore
        self.place_in_unet = place_in_unet

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kwargs):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        is_cross = encoder_hidden_states is not None

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if encoder_hidden_states is not None and attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)
        key = attn.to_k(ctx)
        value = attn.to_v(ctx)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if getattr(attn, "norm_q", None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, "norm_k", None) is not None:
            key = attn.norm_k(key)

        if is_cross:
            scale = 1.0 / math.sqrt(head_dim)
            # Float32 inside the attention math for numerical stability of grads.
            attn_weight = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
            if attention_mask is not None:
                attn_weight = attn_weight + attention_mask.float()
            attention_probs = torch.softmax(attn_weight, dim=-1)

            # Store live (graph-retaining) attention probs in the format
            # (heads*batch, query_len, key_len) expected by aggregate_cross_attn.
            attn_probs_flat = attention_probs.reshape(
                batch_size * attn.heads,
                attention_probs.shape[2],
                attention_probs.shape[3],
            )
            # Bypass attnstore's call path that increments counters — append
            # directly so we never accidentally call between_steps() in the
            # middle of a multi-pass forward.
            key_name = f"{self.place_in_unet}_cross"
            if attn_probs_flat.shape[1] <= 32 ** 2:
                self.attnstore.step_store[key_name].append(attn_probs_flat)

            hidden_states = torch.matmul(attention_probs.to(query.dtype), value)
        else:
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class GradientAttentionContext:
    """Context manager: register gradient-friendly processors on entry, restore on exit.

    Memory-safety: only cross-attention is materialized; self-attention uses
    fused SDPA. ``collect_attention()`` returns the *step_store* which has
    not been ``between_steps``-flushed, so attention tensors remain in the
    autograd graph until the user calls ``clear_step_store()`` or the
    context exits.
    """

    def __init__(
        self,
        unet,
        layers: Iterable[str] = ("down", "mid", "up"),
    ) -> None:
        self.unet = unet
        self.layers = tuple(layers)
        self.store = SDXLAttentionStore()
        self._original_processors = None
        self._installed = False

    def __enter__(self) -> "GradientAttentionContext":
        if self._installed:
            return self
        self._original_processors = dict(self.unet.attn_processors)
        attn_procs = {}
        n_cross = 0
        for name in self.unet.attn_processors.keys():
            if name.startswith("mid_block"):
                place = "mid"
            elif name.startswith("up_blocks"):
                place = "up"
            elif name.startswith("down_blocks"):
                place = "down"
            else:
                continue
            if place not in self.layers:
                # Keep the original processor so the forward still works.
                attn_procs[name] = self._original_processors.get(name)
                continue
            attn_procs[name] = GradientSDXLAttnProcessor(self.store, place)
            n_cross += 1
        self.unet.set_attn_processor(attn_procs)
        self.store.num_att_layers = n_cross
        self._installed = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            restore_processors(self.unet)
        finally:
            self._installed = False

    def clear_step_store(self) -> None:
        """Reset the step store so a subsequent forward pass starts fresh.

        Use this between branch-A and branch-B forwards in AD-PoE / D4 so
        the two stores are isolated.
        """
        self.store.step_store = SDXLAttentionStore._empty_store()

    def collect_attention(self) -> SDXLAttentionStore:
        """Return a *new* store carrying the most recently captured maps.

        Critically, we do **not** call ``between_steps`` (which moves the
        live tensors into ``attention_store`` but is otherwise a no-op for
        graph retention). The returned object exposes both step_store and
        attention_store; ``aggregate_cross_attn`` checks attention_store
        first so we copy over.
        """
        out = SDXLAttentionStore()
        out.step_store = {k: list(v) for k, v in self.store.step_store.items()}
        out.attention_store = out.step_store
        out.num_att_layers = self.store.num_att_layers
        return out
