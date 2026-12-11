# Meta Universal Brain — Architecture Map

Module-by-module map of the upstream implementation, with file paths in
`facebookresearch/neuroai` (`neuraltrain-repo/neuraltrain/pretrain/` unless
noted) and `facebookresearch/universal-brain` (`universal_brain/`). Audited
at neuroai `4f53b9f`, universal-brain `8bb91c7`.

## Big picture

```
neuralset Study ──events──▶ Segmenter (8 s windows) ──▶ extractors cache
   (per-device feature tensors, float16)                │
                                                       ▼
                                        PretrainedModule (Lightning)
                                          ├─ TokenizerModule × modalities
                                          │    patchify → input_proj
                                          │    → + pos/time/sensor embeds
                                          ├─ MaskingStrategy (CombinedMask)
                                          ├─ encoder (TitanTransformer, visible only)
                                          ├─ decoder (4-layer, half width)
                                          └─ per-modality losses
```

Named tensors carry dims `(batch, hidden, *extra, time)`; the channel axis is
an "extra" dim (`meg_space`/`space`), time last. Positions live in
`NamedTensor.dim_positions`, not in the tensor.

## Config assembly (`universal_brain/launch.py::build_config`)

Merges `configs/defaults.yaml` + `model_sizes.yaml` + per-device yaml
(`meg.yaml` …) + optional `configs/stim.yaml`. Device sections contribute:
`trigger_query`, `mask` (per-device RandomMask), `tokenizer`, `segment`
(duration/stride overrides), `subset_weights`, `decoder_depth`, `patches`,
`highgamma`. `share_positional_embeddings` injects the shared time/space
pos-embed specs into every tokenizer's patchifiers. Stim tokenizers get
`frequency` overridden to `stim_frequency` (default 20 Hz).

## Tokenizer (`pretrain/tokenizer.py`)

`Tokenizer` (pydantic config) → `TokenizerModule`:

- `extractor`: neuralset extractor producing `(B, C, T)` features + cached
  channel header (ch_locs, coil_types, dev_head_t)
- `patchifiers`: dict keyed by output-dim name (`space`, `time`). Each is a
  `Patchifier` (`patching.py`): `NonOverlapping` (window = patch_size or
  whole dim when `num_patches: all`), `NonOverlappingSpatial`, `FsaveragePatches`,
  `FsLRPatches`, `SourceDetectorPairs` (fMRI/fNIRS only). Each patchifier has
  its own `pos_embed` and optional `position_extractor` (runs per recording
  on the channel header, e.g. `MegChannelPositions`).
- `num_sampled_patches`: train-time random subsample of valid spatial patches
  (64 for MEG space); `encode()` disables subsampling.
- `input_proj`: `ConvStackPatchCnn` (MEG/EEG/iEEG) — see below; linear for
  fMRI/fNIRS.
- `output_proj`: `Mlp` head producing reconstruction logits/values.
- `quantizer`: `ResidualQuantizer` (`quantization.py`) — EMA k-means codebooks,
  `kmeans_init`, `freeze_after_steps=1000`, DDP-synced.
- `target_normalization`: per-patch z-score of targets.
- `regressed_target_stats: [log_std]`: auxiliary MSE on log patch std,
  standardized by batch variance, weight 1.0.
- `loss`: per-modality (`CodeCrossEntropyLoss` for VQ devices,
  `MSELoss` for fMRI/stimulus); `loss_weight` scales into total.
- `feature_encoder` / `unembed`: hooks for stimulus-feature tokenizers.

### `ConvStackPatchCnn` (`projections.py`)

The NeuroCLUS patch encoder: patch samples → Conv1d stack
`channels=[128]×4`, `kernels=[9,7,3,3]`, `strides=[5,4,2,2]`,
`paddings=[4,3,1,1]`, each block `Conv1d → GroupNorm(gcd(8,C)) → GELU`,
then flatten + linear to token width. For MEG a token is one channel ×
0.5 s = 100 samples → token width 768 (base).

## Position embeddings (`pos_embedding.py`, `device_pos_embedding.py`)

- `TimeInSeconds`: sinusoidal, `base=640`, `max_frequency=10 Hz`,
  `token_time="center"` — token embedded at the mean timestamp of its
  samples. Same clock for brain and stimulus tokens (20 Hz stim tokens get
  the same time embedding).
- `ChannelPositionEmbeddings`: fixed Fourier features of 3D positions,
  `coordinate_scale=5.0` (units of 20 cm), log-spaced freqs 1→32,
  `unknown_position=true` (learned code for all-zero/unknown).
- `MegSensorEmbeddings` (`encoding="xyz"`, the released setting):
  - position xyz → `ChannelPositionEmbeddings` (shared with other devices'
    space embedding, positions in MNI305 meters)
  - `[direction(3), coil_class(2)]` → learned linear → hidden
  - invalid channels get zero embedding
- Alternatives in code: `encoding="fourier"` (position+direction jointly
  Fourier-embedded), `"mlp"` (BrainOmni sensor encoder), `"name"`
  (hashed channel-name embedding table, `n_name_buckets=4096`).
- `ChannelFeatureEmbeddings` (iEEG): position + region/type embedding ids.

### `MegChannelPositions` (`neuralset/extractors/channels.py:512`)

Per-recording channel features, 8 columns: `[position(3), direction(3),
coil_class one-hot(2)]`, read from the extractor's cached channel header:

- `position`: `loc[:3]` mapped device→head via `dev_head_t` → MNI305
  (`coord_frame="mni"`, meters, `normalize=None` in meg.yaml; requires
  `dev_head_t`, else all-zero "unknown" rows under `unknown_recordings=true`)
- `direction`: `ex=loc[3:6]` for planar gradiometers, `ez=loc[9:12]`
  otherwise — separates the 3 channels of a Neuromag triplet
- `coil_class`: one-hot `(mag, grad)`; `coil_class_source="coil_type"`
  re-derives from FIFF coil type (`*MAG*` → mag) so CTF/KIT axial
  gradiometers typed `"mag"` count as grads
- raises on valid channels with non-finite `loc[3:12]` orientation or types
  outside {mag, grad}

## MEG extractor (`neuralset/extractors/neuro.py::MneRaw`, `MegExtractor`)

`frequency=200`, `picks=[mag,grad]` (magnetometers + gradiometers; excludes
ref_meg, eeg, stim, hbo/hbr), `filter=[0.1,75]` FIR, `notch=[50,60]`,
`scaler=RobustScaler` (median/IQR per channel, cached in header),
`store_dtype=float16`, `clamp=±20`, `channel_order="per_recording"`
(variable channel count per recording; padded to batch max with
`INVALID_VALUE`), `allow_missing=true`, `drop_bads=false`,
`apply_sss="maxshield"`/`compensation_grade=3` (Elekta/CTF compensation —
no-op for OPM), `offset=0`, `baseline=None`.

`channel_order="per_recording"` means channel axis order follows each
recording's own channel order — the model must handle arbitrary channel
counts and rely on position embeddings for identity.

## Encoder (`_titan.py`, config `encoder`)

`TitanTransformer` = TorchTitan Llama3 block stack, non-causal:
RMSNorm → GQA attention (varlen over packed visible tokens) → SwiGLU MLP,
final RMSNorm. `pos_embed="none"` (positions already added per token).
Sizes in `model_sizes.yaml` (dim/depth/heads: xtiny 128/6/2, tiny 192/12/3,
small 384/12/6, base 768/12/12, large 1024/24/16, huge 1280/32/16).

`PretrainedModel` (`model.py`) adds:
- `modality_embedding`: learned per-modality token added to every token
- `n_register_tokens=4`: register tokens appended to every sequence
  (Darcet et al. 2024)
- `modality_dropout=0`

## Decoder (`model.py`, config `decoder`)

Separate `TitanTransformer`, depth 4, `decoder_dim = encoder_dim/2`
(64/96/192/384/512 per size), shared across neuro modalities; with
`--stim-decoder separate`, stimulus tokenizers get their own 1-layer decoder
(`stim.yaml: decoder.depth: 1`). Masked tokens are removed before the
encoder; the decoder receives all positions with learned per-modality mask
tokens (`mask_tokens` ParameterDict) and reconstructs masked targets only.
Without a decoder (release configs have `decoder: None`), masked tokens are
replaced in-place by mask tokens and a single forward runs.

## Masking (`masking.py`)

`MaskingStrategy` → `MaskingPlan` (keep/mask per position, always ANDed
with token validity so padding is never a target). Strategies:
`RandomMask` (`mask_ratio`, `exact_ratio` — exactly 75% of valid tokens),
`ModalityMask` (mask everything valid — used for stimulus streams),
`SpatialBlockMask`, `DimensionMask`, `ForecastingMask`, `CombinedMask`
(per-modality masks in one pass), `MultiMask` (sample one strategy per step).

`launch.py:332-335`: `CombinedMask` of one `RandomMask(0.75, exact)` per
device modality + `ModalityMask` per stimulus tokenizer → brain patches
masked at 75%, stimulus stream always fully masked.

## Losses (`losses.py`, `quantization.py`, `tokenizer.py`)

- `CodeCrossEntropyLoss(normalize=true, label_smoothing=0.1)`: CE over
  `levels × codebook` logits vs residual-VQ codes, averaged over levels,
  divided by `ln(codebook_size)` (chance-level normalization)
- `log_std` regression: MSE of predicted vs true per-patch log-std,
  error divided by batch variance, weight 1.0 (`regressed_target_stats`)
- iEEG additionally regresses the z-scored patch (MSE, weight 1)
- fMRI/stimulus: `MSELoss` on normalized targets
- Per-modality loss weighted by share of examples with ≥1 masked token;
  `monitor: val/neuro_loss` (stimulus loss overfits first — excluded from
  early-stopping metric)

## Stimulus pipeline (`configs/stim.yaml`, `neuralset/presets/presets.yaml`, `neuralset/extractors/meta.py`)

- `text_llama32_3b`: `HuggingFaceText`, `meta-llama/Llama-3.2-3B` (gated),
  features at layer 2/3 depth, token aggregation sum, 1024-word causal
  context windows, resampled to 20 Hz
- `audio_w2vbert_20hz`: `Wav2VecBert`, `facebook/w2v-bert-2.0`, layer 2/3,
  30 s context windows (20% overlap), native 50 Hz → 20 Hz; `event_types:
  [Audio, Video]` (soundtrack of videos)
- `image_dinov2_large`: `HuggingFaceImage`, `facebook/dinov2-large`,
  layer 2/3, patch tokens mean-aggregated, `event_types: [Image, Video]`,
  20 Hz
- `fused` layout: `AggregatedExtractor(extractor_aggregation=cat)` →
  3072+1024+1024 = 5120-d stream, zeros for absent modalities;
  `separate` layout: three tokenizers/modalities
- Stim tokenizer: time-only `NonOverlapping(num_patches=all)` patchifier,
  `target_normalization`, `MSELoss`, `OnlinePearsonCorr` metric; always
  fully masked via `ModalityMask`; `StimulusDropout` callback keeps each
  stimulus's targets with prob `min(1, 33/r)` (r = presentations per study)
- Paper: "read at 2/3 of its depth" — confirmed `layers: 0.6667` in presets

## Training loop (`pl_module.py`, `main.py`, `dataloader.py`, `sampling.py`, `segmenter.py`)

- `ConcatStudies` joins per-device study configs; `trigger_query` ORs
  device triggers (`PretrainSpan` events)
- `Segmenter`: non-overlapping 8 s windows (stride = duration), per-device
  overrides (fNIRS 30 s), `DeviceSegmenter` for mixed durations
- `GroupSampler`: two-level — pool shares ∝ hours^0.25 (`subset_weights`
  in device yaml), within pool ∝ sqrt(hours) via `sampling.exponent=0.5`;
  `train_samples=3,072,000` windows/epoch
- Lightning + exca: AdamW → `LightningOptimizer`; OneCycleLR default,
  WarmupStableDecay in `grids/wsd.yaml` (released large run: warmup 9k,
  peak 1.5e-4, stable→360k, decay ∝ 1−√t to 0 at 396k)
- bf16-mixed, `compile_model`, grad clip 1.0, seed 33, DDP
  `find_unused_parameters_true`, early stop patience 5 on `val/neuro_loss`

## Downstream eval (`encoder.py`, neuralbench)

`load_encoder`/`wrap_encoder` → `PretrainedEncoder` (NeuralBench external
model API): `encode()` reads ALL channels (no subsampling), full context;
sub-batches of ≤`NO_GRAD_BATCH_PATCHES` patches without grads; accepts
`channel_positions` (+ `channel_regions`/`channel_types` for iEEG
`ChannelFeatureEmbeddings`). Release configs are encoder-only
(`decoder: None`); `reconstruction_only()` strips tokenizer heads for
release safetensors.

## Data/leakage (`universal_brain/neuralbench_holdout.py`, `transforms.py`)

`MarkTestStimuli` runs each NeuralBench task's own split steps on a copy of
events → marks test stimuli/subjects → `PretrainSpans` cuts pretraining
windows outside `TestWindows`; `MarkSiblingTest` + hardcoded
same-participant maps (`SHARED_PARTICIPANTS`, `_HCP_MEG↔_HCP_FMRI`,
`_NOD_TO_HAD`, `_HAMMER_TO_KALINOVA`, …) hold out sibling-device recordings
of test participants; `DropSharedSubjects` removes fully-leaking studies.
95/132 task-device pairs fully excluded; 37 partial (test/val only).
