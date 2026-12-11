# OPM-MEG Dataset Catalogue

Registry: `datasets/registry/datasets.yaml` (schema-checked by
`datasets/registry/loader.py`). All entries verified against source APIs on
2026-12-11; unverified fields are the literal `unknown`.

## Summary table

| id | Title | Participants | Size | Licence | Format | Readiness |
|---|---|---|---|---|---|---|
| `ucl_opm_auditory` | UCL OPM Auditory | **1** (sub-002) | 0.73 GiB | **unknown** | RawFIL `.bin` + TSV sidecars | **Validated** — readable, geometry complete; licence unclear |
| `ose_nictitaku209` | OSE (OPM+SQUID+EEG) | 5 (4 with OPM) | ~15 GiB raw / 0.4 GiB processed | CC BY 4.0 | `.zip` (zip64), MATLAB/VBMEG ecosystem | **Ready after format check** — multimodal, but internal format unverified |
| `zenodo_8161058` | Video telemetry wearable MEG | ~5–8 | 6.8 GiB | CC BY 4.0 | `.zip` | Pending — naturalistic, single archive |
| `mendeley_p3dfxmky46` | Wearable MEG stepping | 3 | ~10 GiB listing | CC BY 4.0 | BIDS derivatives (`.bin`+tsv+json) | **Most pipeline-ready** — BIDS layout, MRI, events; only 3 subjects |
| `zenodo_11126593` | Neurodevelopmental beta OPM-MEG | 53 (27 ch + 26 ad) | ~23 GiB | CC BY 4.0 | `.zip` (Windows), MATLAB loaders | Largest cohort; format unverified |

## Per-dataset notes

### ucl_opm_auditory — UCL OPM Auditory
- Seymour et al., *NeuroImage* 247:118834 (2022). OSF file `tp324`, also via
  `mne.datasets.ucl_opm_auditory.data_path()` (MNE verifies md5 itself).
- **Validated 2026-12-11**: single subject, one 404.9 s run at 6 kHz;
  86 mag channels = QuSpin dual-axis TAN/RAD pairs (~43 sensors) + 8 Flux
  reference magnetometers + 1 stim; full coil orientations + `dev_head_t`
  present; OptiTrack head-motion CSVs; `anat/002.nii` + FreeSurfer
  derivatives. See `datasets/manifests/ucl_opm_auditory.validation.json`.
- **Licence not stated anywhere found** — OSF node has no licence field.
  Treat as research-use pending clarification.

### ose_nictitaku209 — OSE dataset (ATR/NICT)
- OPM-MEG + SQUID-MEG + EEG + T1 for the same 5 males; tasks: motor,
  auditory (0.1 s tones, ISI ~1.7 s), somatosensory, resting-state;
  empty-room OPM recording; preprocessed OPM data (~430 MB) also offered.
- Per-subject raw zips 2.2–3.3 GB + `all.zip` 15.1 GB; **no checksums
  published** — integrity via zip test + size.
- Reference Manual v2.1 PDF documents formats. s095 lacks OPM data.
- Unique value: paired OPM/SQUID/EEG — enables cross-device validation.

### mendeley_p3dfxmky46 — Wearable MEG stepping (Spedden et al. 2025)
- BIDS-derivative layout (`ds_sub-OP*` prefix): `*_meg.bin` +
  `channels.tsv` + `events.tsv` + `*_meg.json`; `.nii` MRI, `.gii`
  surfaces, `.mat`; tasks `stepping`, `noise`; 3 participants.
- Per-file sha256 via Mendeley public API; versioned (v4, 2025-04-14).
- bioRxiv 10.1101/2025.02.11.637004. Structural MRI in OPM sensor
  coordinate space — good for geometry validation.

### zenodo_8161058 — Video telemetry wearable MEG (O'Neill et al. 2025)
- *Imaging Neuroscience* 3:imag_a_00495. Single `video_meg_1.10.zip`
  (6.8 GiB, md5 known): OPM-MEG + Openpose keypoints + video.
- 5 male dancers (Hokey Cokey, 158 s × 20) + 3 male motor-paradigm
  participants; naturalistic movement — stresses time-varying geometry.

### zenodo_11126593 — Neurodevelopmental beta OPM-MEG (Rier et al. 2024)
- *eLife* 13:RP94561. Largest cohort: 27 children (2–13 y) + 26 adults;
  bespoke 192-channel OPM-MEG; somatosensory task; defaced T1w per
  participant (template-warped, not native MRI).
- `Adults.zip` + `Children.zip` ~23 GiB + MNI152/AAL atlases; MATLAB
  loaders at github.com/LukasRier/RierRhodes_2024_Neurodevelopmental_OPMMEG.
- Internal format unverified — likely the highest-friction dataset.

## Readiness verdict

**Genuinely ready for model training (pending validation run):**
1. `mendeley_p3dfxmky46` — BIDS layout is directly ingestible; smallest
   engineering risk. Only 3 subjects, so it validates the pipeline more
   than it trains a model.
2. `ucl_opm_auditory` — smallest download, MNE-native reader; licence is
   the blocker, not technology.
3. `ose_nictitaku209` — best scientific value (paired modalities +
   empty-room + processed OPM); needs format verification first.

**Not yet ready:** `zenodo_8161058` and `zenodo_11126593` — formats
unverified; run `python -m foundational_fetch.cli validate` after download before any training.

**Corpus-level caveat:** even combined, public OPM-MEG is ~50 subjects /
low hundreds of hours — far below Meta's 1.6k h MEG slice. Plan for
SQUID-MEG co-pretraining or accept a small-model regime (see
`docs/REPLICATION_GAP_ANALYSIS.md`).
