# Multi-Study Training (Phase 09)

## Data pipeline (`training/data_pipeline.py`)
- `load_recordings` indexes run dirs (meta.json + signals.zarr); study_id
  from meta or explicit config; participant_id resolved from schema JSON →
  meta.json → deterministic path hash.
- `participant_registry` maps participant → recordings (leakage audit).
- `split_by_participant` supports `mode=participant` (default) or
  `mode=study`. **Window-level holdout is deliberately not offered** —
  it leaks participant identity into eval. `leakage_check` reports
  train/val participant overlap.

## Sampling (`training/sampling.py`)
`WeightedWindowSampler` draws (recording, window) with probability ∝
`weight × n_windows` — prevents the largest study dominating; uniform
within a recording. Deterministic under seed.

## Distributed (`training/distributed.py`)
`init_distributed` (env-var triggered, gloo/nccl auto), `shard` round-robin
index split, `all_reduce_mean` for val metrics. CPU/gloo tested locally;
multi-GPU pilot is a GitHub Actions job (`.github/workflows/pretrain.yml`
pattern extends with `torchrun`).

## Data reality check
Public OPM-MEG is ~50 participants total across 5 datasets; only ONE
recording (UCL sub-002, 50×8 s windows ≈ 400 s) is currently preprocessed.
Multi-study pretraining is therefore **pipeline-validated, not
science-validated**: the machinery is tested, but conclusions require
downloading + preprocessing the remaining registry datasets (Mendeley
P3DFXM KY46 ~10 GiB is next).
