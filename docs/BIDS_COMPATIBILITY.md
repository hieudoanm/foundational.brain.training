# BIDS Compatibility

The schema follows BIDS conventions where they exist and never invents
official BIDS fields. Project-specific OPM metadata goes under the
versioned extension namespace **`OpenNeuroModel` v0.1**.

## Mapping

| BIDS | schema |
|---|---|
| `channels.tsv` (name/type/units/status/cal/loc) | `ChannelMetadata` via `bids.channels_from_tsv` |
| `events.tsv` (onset/duration/trial_type) | `Event` (+`Stimulus` when modality/stim_file present) via `bids.events_from_tsv` |
| `participants.json` | `ParticipantMetadata` via `bids.participant_from_json` |
| `coordsystem.json` Transformations | `SpatialTransform` via `bids.transforms_from_coordsystem` |
| `*_meg.json` / `dataset_description.json` | `DatasetReference` + sidecar fields kept in `native` |

## Rules

- **Standard fields stay standard.** `name`, `type`, `units`, `status`,
  `onset`, `duration`, `trial_type`, `participant_id`, `age`, `sex`,
  `handedness` map 1:1 to BIDS meanings.
- **Non-standard columns are preserved, not reinterpreted.** Optional
  producer columns `sensor_id` / `measurement_axis` are picked up when a
  dataset ships them; everything else lands in `ChannelMetadata.native`.
- **Extension namespace.** `NeuralRecording.to_bids_dict()` emits the
  recording with OPM/project extras under `OpenNeuroModel` (with `version`).
  This namespace is project-specific — it is NOT part of the BIDS spec
  and must not be written into files claiming BIDS compliance.
- **Frames.** BIDS `coordsystem.json` frame names outside our
  `COORD_FRAMES` set map to `"unknown"` with the native names kept in
  `SpatialTransform.native` — never silently relabelled.
- **UCL caveat.** The UCL release is BIDS-*ish* (custom `channels.tsv`,
  `positions.tsv`, `nulls.tsv`, RawFIL `.bin`) but has no
  `dataset_description.json`/`coordsystem.json`/`participants.json` — the
  converter therefore sources IDs from the path and marks licence `unknown`.

## Not yet covered

- `scans.tsv` (multi-run sessions), `*_motion.tsv`/`*_headshape.*` (would
  feed `GeometrySeries`), derivatives sidecars (`*_channels.tsv` in
  derivatives/), and writing schema → actual BIDS file tree (currently only
  the dict view exists).
