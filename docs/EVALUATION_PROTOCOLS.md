# Evaluation Protocols (Phase 10)

`evaluation/splits.py` implements 5 protocols. Guarantees enforced by
tests: no window pair appears in both train and val; recording-level
protocols share no recording across the boundary.

| protocol | split unit | use |
|---|---|---|
| within_participant | window (per recording) | sanity / learning-curves |
| cross_session | last run per participant | session generalisation (degrades to cross-participant when 1 run/subject — flagged) |
| cross_participant | whole participant | primary generalisation claim |
| cross_study | whole study | cross-study transfer |
| cross_sensor_config | channel-count layout group | sensor-configuration transfer (proxy — real layout hashing is Phase 09+ refinement) |

Window-level holdout across participants is refused by design (leakage).

## Statistics policy
- Inference unit = participant (windows within a participant are
  correlated): `aggregate_by_participant` then bootstrap CI / Wilcoxon.
- `bootstrap_ci` on raw windows is provided but labelled `unit: window` —
  use participant aggregates for claims.
- Multiple comparisons: apply Bonferroni/Holm when reporting families of
  tests; no significance claims without a test (`wilcoxon_paired` provided).
