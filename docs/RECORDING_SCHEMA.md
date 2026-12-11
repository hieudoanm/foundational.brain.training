# Recording Schema

Modality-independent internal data contract (`datasets/schema/`). OPM-MEG
first; designed to extend to SQUID-MEG, EEG, iEEG, fMRI, sMRI, fNIRS
without schema changes. No dependency on any model/Transformer code.

Serialized form: JSON via `to_dict()`/`to_json()`/`from_dict()`/`from_json()`.
Project-specific fields live under the versioned namespace
`OpenNeuroModel` v0.1 (`EXT_NAMESPACE`/`EXT_VERSION` in `types.py`).

## Types

| type | role |
|---|---|
| `NeuralRecording` | one run: signals ref + channels + sensors + events + transforms + provenance |
| `RecordingSession` | participant + study + recordings |
| `ParticipantMetadata` | id, age, sex, handedness, `native` passthrough |
| `SensorMetadata` | **physical sensor**: id, type, position, orientation, coord_frame, axes, calibration, reference_group, `geometry_series` (time-varying pose), `native` |
| `ChannelMetadata` | **measurement channel**: name, type, `sensor_id` link, `measurement_axis` (TAN/RAD/XYZ/…), unit, cal, coord_frame, loc, bad, reference, `native` |
| `Position` / `Orientation` | 3D position (x,y,z + unit + frame); 3×3 orientation matrix + frame |
| `SpatialTransform` | from_frame→to_frame 4×4 matrix + source + coord_frame + `native` |
| `GeometrySeries` | optional time-varying geometry samples `{timestamp_s, position?, orientation?}` |
| `Event` | onset_s, duration_s, type, description, sample |
| `Stimulus` | onset_s, duration_s, modality, description, features_ref |
| `PreprocessingHistory` | ordered steps `{name, params, at}` + config |
| `DatasetReference` | dataset_id, source, version, license, `native` |

## Key design decisions

- **Sensors ≠ channels.** One QuSpin dual-axis sensor = one
  `SensorMetadata` (`axes: [RAD, TAN]`) + two `ChannelMetadata` records
  sharing `sensor_id`. Non-sensor channels (stim, eog, …) get
  `sensor_id=None`.
- **Geometry may vary.** Static pose on the sensor; `geometry_series`
  supports timestamped poses (e.g. OptiTrack head motion) when available.
- **Nothing guessed.** Unknown frames are the literal `"unknown"`;
  `COORD_FRAMES = {device, head, mri, mni305, scanner, world, unknown}`.
  `validate()` rejects channels/transforms with frames outside the set.
- **Signals are referenced, not embedded.** `signals = {store: "zarr",
  path, array, dtype, shape}` — keeps the schema model-agnostic and cheap.
- **Native preservation.** Every type has a `native` dict carrying the
  untouched source fields; `NeuralRecording.native` keeps the preprocessing
  meta key inventory.
- **Validation.** `rec.validate()` returns error strings (duplicate channel
  names, dangling `sensor_id` refs, bad frames, negative event onsets);
  `from_dict` raises on any error.

## Conversion

`datasets/schema/convert.py::from_preprocessing_dir(dir)` builds a
`NeuralRecording` from Phase-03 output (`meta.json` + `signals.zarr`).
Verified on UCL run-001: 95 channels → 49 sensors (dual-axis grouped,
Flux references flagged `reference_group="flux_ref"`), 572 events,
device→head transform preserved, modality `opm_meg`.

BIDS sidecar readers live in `datasets/schema/bids.py` — see
`docs/BIDS_COMPATIBILITY.md`.
