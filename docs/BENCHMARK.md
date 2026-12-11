# OPM NeuralBench (Phase 10)

Reproducible benchmark for the OPM foundation model. Code: `evaluation/`.

## Task registry (`evaluation/tasks.py`)
8 domains declared with honest status:

| task | status | reason |
|---|---|---|
| auditory_evoked | blocked_no_labels | UCL has onsets, no stimulus classes |
| somatosensory | blocked_no_data | no labelled trials in registry |
| motor | blocked_unvalidated | zenodo_8161058 video+MEG not validated |
| oscillatory | blocked_no_labels | no ground truth |
| evoked_response | available_unsupervised | stimulus-locked averaging possible |
| movement_kinematics | available_unvalidated | UCL OptiTrack head motion exists |
| spatial_representation | blocked_no_labels | no source labels |
| cross_device_transfer | blocked_unvalidated | OSE OPM/SQUID/EEG pairing not downloaded |

The runner **refuses blocked tasks** — no score is ever fabricated.

## Metrics (`evaluation/metrics.py`)
Classification: accuracy, balanced accuracy, macro-F1, AUROC (rank statistic).
Regression: MAE, RMSE, Pearson r, R². Reconstruction: MSE, Pearson, spectral
rel-L2 (rfft domain). Retrieval: Recall@1/5/10. Statistics: bootstrap CI,
participant-level aggregation, Wilcoxon signed-rank (normal approx).
All numpy-only; no scipy/sklearn dependency.

## Probes (`evaluation/probes.py`)
`train_linear_probe` — frozen-feature linear head (classification or
regression), plus `evaluate_probe`. Full fine-tuning reuses
`training/pretrain.py` machinery; checkpoint backend is wired when the
Phase 12 inference API lands.

## Baselines (`evaluation/baselines.py`)
Classical per-channel stats+band-power implemented and runnable.
Random-init/supervised/SSL-stimulus/Meta-UB entries are declared with
their data requirements; scores appear only when a real checkpoint exists.

## Reproduce
```
.venv/bin/python -m foundational_bench.run_benchmark \
  --recordings data/ucl_opm_auditory/preprocessed/run-001 \
  --backend classical --protocol within_participant \
  --task evoked_response --out eval_runs/<name>
```
Result: `eval_runs/ucl-classical-wp/benchmark_results.json` — see
BASELINE_RESULTS.md.
