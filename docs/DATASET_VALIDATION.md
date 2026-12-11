# OPM-MEG Dataset Validation

Status as of 2026-12-11: **`ucl_opm_auditory` validated** (see below);
the other four remain `not_validated`. This document defines the
procedure; results get recorded here (or in `datasets/manifests/`) after
each run.

## What validation checks

`datasets validate <dir>` (`datasets/validators/inspect.py`) walks a
downloaded dataset directory and, for every probable recording file,
opens it read-only via `mne.io.read_raw` and reports:

- **File integrity / readability** — reader errors are captured per file
- **Sampling frequency, duration, channel count**
- **Channel names and types** (mag/grad/ref_meg/eeg/ecog/seeg/emg/… via
  `mne.pick_types`)
- **Sensor metadata** — fraction of channels with finite `loc[:3]`
  (position) and `loc[3:12]` (coil orientation); `dev_head_t` presence;
  dig count
- **Events** — annotation descriptions and event IDs via
  `mne.find_events`
- **Coordinate systems** — inferred `loc` frame (device vs head via
  `dev_head_t`)
- **Missing metadata** — surfaced as absent/zero fields in the report

Archives (`.zip` etc.) are counted but flagged `n_archives_unextracted` —
extract first. `.bin`/`.mat`/`.pdf` count as recordings only with a
sibling sidecar (`*_meg.json`, `channels.tsv`).

## Commands

```bash
# inspect a downloaded dataset
.venv/bin/python -m foundational_fetch.cli validate data/ucl_opm_auditory \
    --id ucl_opm_auditory --out datasets/manifests/ucl_opm_auditory.validation.json

# resolve remote files without downloading
.venv/bin/python -m foundational_fetch.cli resolve zenodo_11126593

# download (dry-run first; --yes required above 5 GiB)
.venv/bin/python -m foundational_fetch.cli fetch mendeley_p3dfxmky46 --dry-run
.venv/bin/python -m foundational_fetch.cli fetch mendeley_p3dfxmky46 --yes
```

## Per-dataset validation checklist (run after download)

| Dataset | Must confirm |
|---|---|
| `ucl_opm_auditory` | sfreq (expect 6000 Hz), channel count/types, triaxial vs radial layout, `loc` completeness, dev_head_t/MRI frame, event annotations for aef task |
| `ose_nictitaku209` | internal format readability (VBMEG/MATLAB?), OPM channel count, whether processed zips are MNE-readable, empty-room file role |
| `mendeley_p3dfxmky46` | `ds_*_meg.bin` readability (BTi/4D? FieldLine?), channels.tsv↔info consistency, sfreq, coordsystem.json frame, EMG/kinematics sidecars |
| `zenodo_8161058` | archive structure, OPM format, video/keypoint linkage, geometry presence |
| `zenodo_11126593` | internal format (MATLAB .mat? custom binary?), 192-channel layout, MRI↔sensor registration, event timing |

## Validated: ucl_opm_auditory (2026-12-11)

Downloaded via `datasets fetch` (md5+sha256 verified), extracted, and
inspected — report at `datasets/manifests/ucl_opm_auditory.validation.json`.

Confirmed:
- **Format**: RawFIL, readable by `mne.io.read_raw_fil` — the tutorial path works
- **Recording**: 1 run, 404.9 s, 6000 Hz, 2,429,280 samples
- **Channels**: 95 = 86 `mag` (QuSpin dual-axis TAN/RAD pairs, ~43 sensors)
  + 8 `ref_meg` (FluxX/Y/Z references) + 1 `stim`
- **Geometry**: all 86 mag channels have finite position AND full coil
  orientation in `loc`; `dev_head_t` present → head-frame transform exists
- **No annotations/events embedded**; task timing lives in external files
  (`nulls.tsv`, paradigm description)
- **Head motion**: OptiTrack Euler angles in `mot/` (sitting-still run)
- **MRI**: `anat/002.nii` + FreeSurfer derivatives
- **Participants**: exactly 1 (sub-002) — the archive is a single-subject
  release, not a cohort

Surprises vs registry assumptions:
- Channel count is 95, not "unknown large": 86 usable mag + references
- Dual-axis (TAN+RAD) layout, not triaxial XYZ — orientation lives in
  `loc`, axis identity in the channel-name suffix
- `find_events` errors on this file (2 events shorter than
  `shortest_event`) — validator records it under `events_error`, not fatal

## Known gaps the validator does not yet cover

- Non-MNE-readable formats (custom binary, VBMEG) report as unreadable —
  that itself is the finding; a format-specific reader is phase-03 work.
- No cross-check of channels.tsv vs info channel names (BIDS datasets) —
  TODO when the first BIDS dataset lands.
- Licence re-check is manual (see DATASET_LICENSING.md).
