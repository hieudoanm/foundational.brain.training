# Stimulus ↔ Neural Alignment (Phase 08)

`stimuli/alignment.py` maps stimulus events onto the neural clock.

- `neural_t = stimulus_t + response_delay_s + clock_offset_s`
- `response_delay_s` models neural response latency (per-study parameter,
  default 0.1 s in config); `clock_offset_s` models clock drift between
  stimulus computer and MEG/OPM acquisition.
- Original event timestamps are preserved in `alignment` provenance;
  clipped out-of-range events are flagged, not silently kept.
- `patch_stimulus_assignments` assigns each 0.5 s patch the stimulus
  covering its midpoint. Gaps return -1 (missing stays missing); overlaps
  resolve to latest onset.

Known limitations: assumes a single global delay (no per-trial jitter
model yet); no sub-patch temporal resolution of features; feature_t is
caller-supplied — extraction pipelines must set it correctly for
windowed features (e.g. w2v-BERT frame rate vs patch grid).
