# OPM-MEG Preprocessing

Reproducible pipeline: heterogeneous OPM recordings → common internal
representation (`signals.zarr` + `meta.json`). MNE-Python does the signal
processing; this package adds OPM metadata preservation, QC, provenance
and the intermediate format.

## Layout

```
preprocessing/
  ingest.py        # find_recording / load_raw (fif, RawFIL .bin+json, BIDS-ish dirs)
  metadata.py      # channel/sensor/sidecar extraction -> meta.json fields
  qc.py            # channel_qc, signal_qc, interference_analysis (pure numpy)
  denoise.py       # reference regression + HFC (opt-in, assumption-checked)
  coordinates.py   # dev->head->mri->mni305 bookkeeping, no guessing
  pipeline.py      # run_pipeline(): orchestration + zarr/meta.json writer
  config.py        # PreprocessConfig (+ FilterConfig, DenoiseConfig), YAML load
  __main__.py      # CLI
  configs/ucl_baseline.yaml
```

## Reproduce the UCL run

```bash
.venv/bin/python -m foundational_set \
  data/ucl_opm_auditory/extracted/auditory_OPM_stationary/sub-002/ses-001/meg \
  data/ucl_opm_auditory/preprocessed/run-001 \
  --config foundational-set/foundational_set/configs/ucl_baseline.yaml
```

Result (2026-12-11): 95 ch × 80,976 samples @ 200 Hz, 50 windows of 8 s.
See `data/ucl_opm_auditory/preprocessed/run-001/meta.json`.

## Processing order & rationale

1. **Ingest** — `mne.io.read_raw` auto-detect; RawFIL via `read_raw_fil`.
2. **Metadata + sidecars** — channels.tsv status≠good → `info['bads']`
   (marked, never interpolated); positions/nulls/meg.json/mot preserved.
3. **QC raw** — flat/dead channels, variance outliers (MAD on log-std),
   amplitude distribution, line-noise harmonics (line freq read from
   `meg.json PowerLineFrequency`, not assumed).
4. **Denoise (opt-in)** — `reference_regression` (EOGRegression on
   ref_meg, refs low-passed <5 Hz first) and `hfc`
   (`compute_proj_hfc`, order 1|2). **Off by default**: enable per
   recording only after checking `qc_raw.interference` and the assumption
   notes in `denoise.py`. For UCL run-001 the 50 Hz fundamental is +36.6 dB
   over baseline — regression/HFC are justified candidates, left off here
   to keep the baseline denoise-free.
5. **Filter** — bandpass 0.1–75 Hz (FIR), notch 50 Hz (width 4 Hz);
   configurable, `filter: null`-able per band.
6. **Resample** — to 200 Hz (polyphase, MNE default).
7. **Normalise** — per-channel median/IQR on magnetic channels only
   (mag/grad/ref_meg); stim/EOG etc. untouched; clip ±20.
8. **Segment bookkeeping** — window 8 s / patch 0.5 s recorded in
   `meta.json → windows`; signals stay full-length (chunking is the
   model's job).
9. **Events** — annotations + stim-channel events via `find_events`.
10. **Write** — `signals.zarr` (`data` float32, channels × times, chunked)
    + `meta.json` with full `provenance` (every step, params, timestamp).

## OPM-specific handling

- Variable channel counts: nothing assumes a fixed layout; per-channel
  `measurement_axis` (TAN/RAD/XYZ/VX/…) preserved.
- Dual-axis QuSpin (TAN+RAD pairs) and triaxial sensors both supported —
  grouping by `sensor_id` is downstream's job.
- `nulls.tsv` = field-nulling calibration coefficients → stored under
  `sidecars.nulls`, **not** treated as events.
- Reference sensors (`ref_meg` kind or Flux*/REF* names) flagged
  `reference: true` in channel records.
- Head motion (OptiTrack CSV) indexed, not parsed — see
  `docs/COORDINATE_SYSTEMS.md`.

## QA outputs

`meta.json → qc_raw` (pre-processing) and `qc_processed` (post): per-channel
stats, flat/outlier counts, amplitude quantiles, clipping fraction,
interference harmonic table. For PSD comparisons and geometry plots use
`raw.plot_psd()` / `raw.plot_sensors()` interactively — not baked into the
pipeline.

## Known limitations

- OptiTrack rigid-body trajectories not parsed into time series yet.
- `positions.tsv` frame undeclared for UCL (no coordsystem.json).
- No movement compensation / head-position realignment (SSC) — data is
  used as recorded; motion info preserved for later.
- Window extraction/materialisation deferred to the model-input stage.
