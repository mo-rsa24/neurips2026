# Embedding-Space Repair (M2)

Train a small synthesizer `f(e_A, e_B, e_empty) -> e_hat_J` on text-encoder
outputs alone, where the supervisory signal is the joint embedding
`E("a A and a B")`. At inference time the synthesizer replaces the
PoE-conditional pathway, providing the model with a synthetic joint
conditioning that approximates what the joint prompt would have produced.

## Files

- `noun_list_base.py` — base noun list + supercategory buckets.
- `dataset.py` — `TextPairDataset`, `iter_minibatches`, pair-pool builder.
- `synthesizer.py` — `linear`, `residual_mlp` (default), `gated_attn`.
- `train.py` — training entry point.
- `infer.py` — `load_synthesizer`, `synthesize_joint`.

## Training

```bash
python -m prototypes.spatial_interaction_sdxl.embeddings.train \
  --arch residual_mlp \
  --num-steps 100000 \
  --batch-size 64 \
  --output-name residual_mlp
```

Checkpoints land in
`$SPATIAL_INTERACTION_OUT/synthesizer/<output_name>/{best.pt, last.pt, training_log.json}`.

For a fast smoke test that exercises every pathway in ~1 minute:

```bash
python -m prototypes.spatial_interaction_sdxl.embeddings.train --smoke
```

## Loss

```
L = w_cos * (1 - cos(seq_pred, seq_gt)) + w_mse * MSE(seq_pred, seq_gt)
  + w_cos * (1 - cos(pool_pred, pool_gt)) + w_mse * MSE(pool_pred, pool_gt)
```

The cosine term keeps direction; the MSE term keeps scale. Both matter
because SDXL's UNet response is sensitive to magnitudes in the embedding
space.

## Held-out validation

The G6 (Coherent Collision) canonical pairs are held out from training and
used as the validation set. Best checkpoint is selected on
`seq_cos` against the validation joint embeddings.

## What this does and does not learn

- ✅ Learns CLIP's compositional algebra in *its own* embedding space.
- ✅ No image data, no diffusion forward pass, no mono distillation.
- ❌ Does not recover R(x) (the data-level interaction term).
- ❌ Does not solve M3 (UNet score nonlinearity beyond the embedding gap).

If `e_hat_J` recovers a substantial fraction of the joint embedding *and*
that translates to score recovery in D2, M2 is an active mechanism. If it
does not, the missing interaction lives elsewhere and AD-PoE / M3 is the
remaining lever.
