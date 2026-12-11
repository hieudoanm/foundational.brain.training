# Stimulus Features (Phase 08)

## Schema
`stimuli/schema.py::StimulusFeature` — every feature vector carries:
stimulus_id, extractor name+version, dim, start/end/feature_t timestamps,
modality, features_ref (path to cached .npz), study/participant/trial ids,
clock domain, and an `alignment` provenance dict.

## Reference extractors (`stimuli/extractors.py`)
Pinned to Meta Universal Brain upstream references (Phase 01 audit):

| extractor | upstream model | dim | modality | licence |
|---|---|---|---|---|
| `llama-3.2-3b-text` | meta-llama/Llama-3.2-3B | 3072 | text | Llama 3.2 Community |
| `wav2vec2-bert-2.0` | facebook/w2v-bert-2.0 | 1024 | audio | Apache-2.0 |
| `dinov2-large` | facebook/dinov2-large | 1024 | image/video | Apache-2.0 |

All three are **lazy stubs**: `status: not_installed`. Features are cached
to `data/features/<extractor>/<hash>.npz` via `load_or_extract` so
extraction runs once per (stimulus, extractor, dim) — never per epoch.
`register_custom_extractor` allows project-local encoders.

## Current data status — IMPORTANT
None of the 5 registry datasets currently provides stimulus **media**
(clips/audio/text/images) alongside neural data. UCL auditory has 572
stimulus-onset events but no stimulus content. **No stimulus features have
been extracted and none are fabricated** — the Phase 08 experiment is
blocked on either (a) downloading a stimulus-bearing dataset
(`zenodo_8161058`, 7.25 GB, has video) or (b) a BIDS dataset with
`stimuli/` media. Machinery + tests are ready; see STIMULUS_TRAINING.md.
