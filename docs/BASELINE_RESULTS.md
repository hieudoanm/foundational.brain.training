# Baseline Results (Phase 10)

Only real, logged experiment outputs appear here. Nothing is estimated.

## Run: ucl-classical-wp (2026-12-11)
- Backend: classical PSD/stats features | Protocol: within_participant
- Data: UCL sub-002 run-001, 50 windows → 40 train / 10 val
- Task: evoked_response (unsupervised sanity metric — correlation of each
  val window to the train-set mean; NOT a benchmark task score)

| metric | mean | 95% CI | n |
|---|---|---|---|
| pearson_r | -0.022 | [-0.226, 0.160] | 10 windows |
| mse | 7.876 | [1.357, 19.588] | 10 windows |

Interpretation: ~0 correlation is expected — classical summary features
discard temporal structure, and single-participant windows are highly
self-similar. This validates the pipeline end-to-end; it is not evidence
for or against any model.

## Pending (require real checkpoints / labelled data)
- random_init_transformer, supervised_transformer: need task labels —
  all labelled tasks currently `blocked_*` (see BENCHMARK.md).
- ssl_opm_encoder: needs a trained checkpoint (Phase 07 smoke checkpoint
  is plumbing-only; CI 200-step run produces the first real one).
- ssl_opm_stimulus: blocked on stimulus media (Phase 08).
- meta_ub_meg_encoder: upstream weights not redistributable; adapter not
  built.
