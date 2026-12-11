# Stimulus-Conditioned Training (Phase 08)

## Objective
`objectives/stimulus_prediction.py::StimulusPredictionHead` — a 2-layer MLP
on top of contextualised encoder embeddings predicts the stimulus feature
vector for each patch. `stimulus_loss` computes cosine-distance + MSE only
over patches with an aligned, available stimulus feature
(`assign_mask`); patches without stimulus contribute zero.

This is brain→stimulus distillation, mirroring Meta's stimulus stream
(Phase 01: upstream masks stimulus tokens 100% and predicts stimulus
features from brain context). Our simplified version operates at patch
granularity on the encoder output rather than a separate stimulus token
stream — sufficient for the smallest faithful experiment; a full
stimulus-token-stream variant is Phase 10+ scope.

## Training integration
`configs/training/stimulus_conditioned.yaml` declares extractor, feature
cache, alignment params, and `weight` (stimulus loss vs masked-recon).
`training/pretrain.py` currently runs masked reconstruction only; wiring
the stimulus head into the step loop is blocked on real stimulus features
(see STIMULUS_FEATURES.md).

## Experiment status
Blocked: no registry dataset ships stimulus media. When `zenodo_8161058`
(video) or a BIDS `stimuli/` dataset is preprocessed, run:

```
python -m foundational_train.training.pretrain --config configs/training/stimulus_conditioned.yaml
```

via GitHub Actions per project policy (no heavy local runs).
