# OPM-MEG Compatibility Analysis

Can Meta's MEG recipe run on optically pumped magnetometer (OPM-MEG)
recordings, and what breaks? Based on the audited code
(`neuralset/extractors/{neuro,channels}.py`,
`neuraltrain/pretrain/{model,tokenizer,device_pos_embedding,projections}.py`,
`universal_brain/configs/meg.yaml`) and the MNE OPM tutorial
(`mne.datasets.ucl_opm_auditory`, Seymour et al. 2021 / Tierney et al.).

## What transfers unchanged

| Component | Status for OPM | Notes |
|---|---|---|
| `MegExtractor` signal path | Works | `MneRaw` reads any MNE Raw; OPM loads via `read_raw_fil` (UCL `.bin`), `read_raw_fieldline`, `read_raw_quspin`, or BIDS `*_meg.opm.json`. `picks=[mag,grad]` keeps OPM channels (typed `mag`); excludes `ref_meg` flux references automatically |
| Resample 200 Hz | Works | OPM typically sampled 1–6 kHz (UCL: 6 kHz); FIR resample to 200 Hz fine |
| Filter 0.1–75 Hz + notch 50/60 | Works, with caveat | OPM is DC-sensitive → huge slow drift; 0.1 Hz highpass removes it but FIR length grows; verify `on_filter_too_long` behavior on short OPM recordings |
| RobustScaler + clamp ±20 + float16 cache | Works | Per-channel robust scaling is device-agnostic; OPM amplitude scale differs but scaler normalizes |
| `channel_order="per_recording"` | Works, and is *required* | OPM sensor counts/layouts vary per subject and session (50–200 channels, wearables re-placed) — exactly what per-recording ordering + padding + `num_sampled_patches=64` handles |
| Time patchifier + `TimeInSeconds` | Works | Patch = 0.5 s regardless of channel count |
| `ConvStackPatchCnn` input proj | Works | Operates on the 100-sample patch vector; channel-count agnostic |
| RandomMask 75% exact + VQ codes + log_std | Works | Masking is over valid tokens only; variable channel counts handled by validity masks |
| TitanTransformer encoder/decoder | Works | Set-based attention, no fixed channel axis |
| `unknown_position` / `unknown_recordings` | Partial safety net | Recordings with no usable geometry get a learned "unknown" position code instead of crashing |

## What is different or risky for OPM

### 1. Sensor geometry (`MegChannelPositions`) — biggest gap

The position extractor builds `[position(3), direction(3), coil_class(2)]`
per channel from MNE `loc` + `dev_head_t`:

- **`loc` completeness**: raises `ValueError` if any *picked* channel has
  a valid position but non-finite `loc[3:12]` (coil orientation). OPM
  exports vary: some provide full orientation per axis, some only a radial
  direction, triaxial systems give 3 axis-channels per physical sensor.
  Channel naming conventions differ (`G2-17-TAN` style in UCL, vendor
  specific elsewhere). Needs per-dataset audit + possibly a custom
  position extractor.
- **`dev_head_t` / coord_frame="mni"**: meg.yaml maps device→head→MNI305.
  OPM recordings often lack `dev_head_t` or individual MRI. Without it,
  `unknown_recordings=true` gives all channels the learned unknown code —
  the model loses ALL spatial information for that recording (no relative
  geometry either). Options: `coord_frame="head"` or `"device"` when
  digitization exists; template/fsaverage alignment when only sensor
  positions relative to helmet exist; accept unknown-code degradation.
- **`coil_class` is binary (mag/grad)**: all OPM channels → `mag`. Radial
  vs tangential sensitive axes, vendor (FieldLine/QuSpin/Kernel), and
  triaxial-vs-radial distinctions are invisible unless
  `coil_class_source="coil_type"` maps OPM FIFF coil types — `_MAG_COILS`
  catches `*MAG*` names but OPM coil type codes vary by reader. No OPM
  coil classes exist in `COIL_CLASSES=("mag","grad")`.
- **Triaxial OPM**: one physical sensor → 3 channels (e.g. `_x/_y/_z`).
  They share position but have different orientations → `direction`
  feature separates them. Model treats them as 3 independent channels —
  defensible, but doubles token count per sensor and the "64 channels"
  budget now means ~21 physical sensors.

### 2. Noise characteristics — no OPM denoising in the recipe

- OPM-MEG suffers large environmental interference (urban EM noise) and
  drift; standard practice is **HFC (homogeneous field correction)** or
  reference-sensor regression (UCL tutorial: `ref_meg` regression +
  `mne.preprocessing` HFC). Meta's pipeline has **no such step** —
  `MneRaw`/`MegExtractor` only does filter+scale. SQUID systems have
  hardware gradiometers + SSS/maxshield; OPM has nothing equivalent.
  Reconstruction targets will be dominated by noise unless we add HFC —
  but that deviates from "faithful replication". Decision point (see gap
  analysis).
- `apply_sss="maxshield"`, `compensation_grade=3` are Elekta/CTF-specific;
  harmless no-ops for OPM but should be disabled/verified per dataset.

### 3. Time-varying geometry — unsupported

OPM sensors move with the head (and wearable rigs move relative to room).
`MegChannelPositions` produces **one static geometry per recording**,
expanded across the window. If head position is tracked (e.g. HEDscan,
continuous HFC, or movement compensation), Meta's schema can't express
it — `dim_positions` are per-channel-per-recording, not per-time. For
mostly-still paradigms this is acceptable; motor/ambulation OPM datasets
would need a schema extension.

### 4. Data volume — the real constraint

Meta's MEG slice is ~1.6k h of SQUID across dozens of studies. Public
OPM-MEG corpora are far smaller (UCL auditory ~ tens of hours; a handful
of datasets: OSL, Trinity, Washington, FieldLine demos). Pretraining a
useful OPM model from OPM data alone is data-starved; the faithful path
is either (a) pretrain on SQUID MEG + fine-tune/adapt to OPM, or
(b) accept a small OPM-only model and lean on the architecture's
channel-count/position flexibility. This is a project-scope decision,
not a code problem.

### 5. Events/stimuli and splits

UCL auditory has stimulus events → stimulus-conditioned pretraining is
possible later (phase 08). No NeuralBench OPM tasks exist → our own eval
protocol needed (phase 06+). Preprocessing-derived splits must be designed
per dataset (participant-level).

### 6. Licensing/access

OPM datasets are few and heterogeneous: UCL auditory (MNE dataset
registry, CC-licensed per dataset page), OSL/other institutional
releases vary. Must be resolved in Prompt 02 (dataset inventory).

## Verdict

The **architecture and training recipe are fully OPM-compatible** — the
channel-agnostic tokenization (per-channel patches, position embeddings,
validity masking, ≤64-channel subsampling) was designed for exactly this
variability. The gaps are: (a) geometry extraction for OPM `loc`/coordinate
conventions, (b) OPM-appropriate denoising (HFC) absent from the recipe,
(c) tiny data volume requiring either SQUID→OPM transfer or a small-model
acceptance, (d) no OPM evaluation tasks.
