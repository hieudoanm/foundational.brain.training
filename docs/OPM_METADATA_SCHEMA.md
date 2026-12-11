# OPM Metadata Schema

`meta.json` (written next to `signals.zarr` by `python -m foundational_set`)
is the canonical per-recording metadata record. All fields are JSON;
numpy types are converted. Unknown values are `null`, never guessed.

## Top level

| field | meaning |
|---|---|
| `n_channels`, `channel_names`, `channel_types` | output channels kept in `signals.zarr` |
| `dropped_channels` | channels excluded, with reason in `provenance` |
| `sfreq` → `output_sfreq` | native and output sampling rates (Hz) |
| `n_times`, `duration_s` | samples and duration |
| `meas_date`, `format` | recording date / MNE format tag |
| `bads` | MNE bad channels (incl. sidecar `status != good`) |
| `ids` | `participant_id`, `session_id`, `study_id`, `run_id` parsed from path (BIDS-style `sub-/ses-/task-/run-`) |
| `windows` | `window_s`, `patch_s`, `samples_per_window`, `samples_per_patch`, `n_windows`, `n_times` |
| `events` | `annotations` (onset/duration/description), `stim_events` (sample, time_s, event_id), `n_stim_events` |
| `channels` | per-channel records (below) |
| `dev_head_t` | device→head transform `{from,to,trans[4x4],coord_frame}` or `null` |
| `dig_points` | head-digitisation points `{kind, coord_frame, ident, r}` |
| `sidecars` | parsed TSV/JSON sidecars + `extra_files` pointers |
| `qc_raw`, `qc_processed` | QC reports (below) |
| `provenance` | ordered list of `{step, params, at}` for every operation |
| `config` | the `PreprocessConfig` actually used |

## Per-channel record (`channels[]`)

| field | meaning |
|---|---|
| `name`, `sensor_id`, `measurement_axis` | channel name; sensor id and axis suffix split from name (`G2-A6-TAN` → `G2-A6`/`TAN`) |
| `type`, `kind`, `unit`, `unit_name`, `cal` | MNE channel type (mag/grad/ref_meg/stim/…), FIFF kind, unit code + name, calibration gain |
| `coord_frame` | always `"head"` — MNE `loc` is head-frame |
| `loc` | 12 floats or `null`: position(3) + coil orientation(9); `null` if non-finite |
| `coil_type`, `bad`, `reference` | coil type id, bad flag, reference-sensor flag |

Measurement axes are **not** assumed equivalent: TAN/RAD/XYZ/VX/VY/VZ/B1
are preserved verbatim for downstream grouping.

## Sidecars

- `channels` — `channels.tsv` rows (name/type/units/status)
- `positions` — `positions.tsv` rows (Px..Pz mm, Ox..Oz)
- `nulls` — `nulls.tsv` rows: **OPM field-nulling coefficients**
  (B0, By, Bz, Cy, Cz), i.e. sensor calibration, not events
- `meg` — `*_meg.json` fields (SamplingFrequency, PowerLineFrequency, …)
- `extra_files` — pointers to `mot/*_eul_world.csv` (OptiTrack head
  motion), `anat/*.nii`, etc., with sizes. Parsed lazily, not loaded.

## QC blocks

- `qc_raw.channels` — per-channel `{std, ptp, max_abs, flag}` where flag ∈
  `ok | flat | variance_outlier`; plus `n_flat`, `n_outliers`, `median_std`
- `qc_raw.signal` / `qc_processed.signal` — `{median_abs, p99_abs,
  max_abs, frac_abs_gt_20, frac_zero, duration_s}`
- `qc_raw.interference` — per-harmonic `{freq_hz, peak_psd, baseline_psd,
  ratio_db}` for line freq and harmonics
