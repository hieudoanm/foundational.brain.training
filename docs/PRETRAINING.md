# Pretraining (Phase 07)

## Objective
`objectives/masked_reconstruction.py` — per-window channel×time patch
tokens; 75% of tokens masked (per-window, matching upstream's 75%);
encoder sees visible tokens only; decoder reconstructs masked patches.
Loss = MSE on normalised patch targets (per-patch z-score, matching
upstream target normalisation). Config: `configs/training/masked_reconstruction.yaml`.

## Model
`models/foundation_model.py::FoundationModel.from_preset` — presets
xtiny/tiny/small/base verified against upstream param counts
(1.19M/5.36M/21.3M/85.2M encoder params).

## Loop
`training/pretrain.py` — single-recording window loader (Zarr), OneCycleLR,
grad accumulation, grad clip, AMP on CUDA, checkpoint + run manifest +
jsonl train log every `log_every` steps. Val loss on held-out tail windows
(time-block holdout; documented as pipeline-validation only).

## Reproduce (pipeline validation — NOT a scientific result)
```
python -m foundational_train.training.pretrain \
  --config configs/training/masked_reconstruction.yaml \
  --recording data/ucl_opm_auditory/preprocessed/run-001 \
  --out runs/exp-ucl-001
```
Heavy runs go to GitHub Actions (`.github/workflows/pretrain.yml`) which
fetches UCL, preprocesses, and trains end-to-end on CPU.

## Smoke result (local, 4 steps)
checkpoint_step4.pt + encoder_step4.pt + manifest written; val loss 0.6818.
This validates plumbing only — 200-step CI run is the pipeline-validation
experiment; real pretraining needs multi-study data (Phase 09 docs).
