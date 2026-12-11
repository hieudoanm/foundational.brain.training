# Meta Universal Brain — Replication Notes

Audit of upstream source, compiled for Prompt 01. Companion docs:
`META_ARCHITECTURE.md` (module layout), `META_TRAINING_OBJECTIVES.md`
(objectives in detail), `OPM_COMPATIBILITY_ANALYSIS.md`,
`REPLICATION_GAP_ANALYSIS.md` (what to reuse vs build).

## Sources audited

| Repo | Role | Ref |
|---|---|---|
| `facebookresearch/universal-brain` | Thin launcher + configs; resolves `neuraltrain==0.5.0` | `main`, cloned to `/tmp/ub/universal_brain` |
| `facebookresearch/neuroai` | Monorepo with `neuraltrain-repo` (pretrain + model code), `neuralset-repo`, `neuralbench-repo`, `neuralfetch-repo`, `neuralreport-repo` | commit `4f53b9f` (2026-12-11), cloned to `/tmp/neuroai` |
| `facebook/universal-brain-{xtiny,tiny,small,base}` (HF) | Released checkpoints | `config.json` fetched and inspected |
| Paper | `paper/universal_brain_model.pdf` (in `universal-brain` repo) | pdftotext |

`universal-brain` is not where the model lives. `universal_brain/launch.py`
builds an `exca` config dict by merging `defaults.yaml`, `model_sizes.yaml`,
per-device YAMLs (`meg.yaml`, `eeg.yaml`, `ieeg.yaml`, `fmri.yaml`, `fnirs.yaml`),
and optional `stim.yaml`, then hands off to `neuraltrain.pretrain`. All
substantive code is in `neuraltrain-repo/neuraltrain/`.
- Local clones used for this audit: `~/git/github.com/facebookresearch/neuroai`
  (`4f53b9f`) and `~/git/github.com/facebookresearch/universal-brain` (`8bb91c7`).
- The paper PDF + grobid-parsed markdown/TEI also live in `docs/`
  (`pdf/`, `md/`, `tei/`).

## What the released checkpoints actually are

Fetched `config.json` of `facebook/universal-brain-base` (global_step 90,000,
epoch 29 — released v0.1 checkpoints trained on a subset of the corpus, not
the full 396k-step run in the paper):

- `encoder`: `TitanTransformer`, heads 12, depth 12, non-causal, `pos_embed: none`
- `encoder_dim`: 768; **`decoder: None`, `decoder_dim: None`** — releases are
  encoder-only; the reconstruction decoder is stripped for release
- `register_tokens`: 4, `modality_embedding: true`, `modality_dropout: 0`
- Parameter counts in checkpoint metadata: total 130.4M = encoder 85.0M +
  tokenizer modules (meg 0.42M, eeg 0.42M, ieeg 0.70M, **fmri 43.8M** —
  fMRI's spatial patchifier/input proj dominates, fnirs 0.11M)
- Tokenizers present: `eeg, meg, ieeg, fmri, fnirs` — **no stimulus
  tokenizer in the released config** (stimulus-conditioned runs are a launch
  option, not the released v0.1)

## Model sizes (`universal-brain/configs/model_sizes.yaml`)

| size | encoder_dim | depth | heads | head_dim | decoder_dim | decoder depth | ~params |
|---|---|---|---|---|---|---|---|
| xtiny | 128 | 6 | 2 | 64 | 64 | 4 | ~1M |
| tiny | 192 | 12 | 3 | 64 | 96 | 4 | ~5M |
| small | 384 | 12 | 6 | 64 | 192 | 4 | ~21M |
| base | 768 | 12 | 12 | 64 | 384 | 4 | ~85M (released) |
| large | 1024 | 24 | 16 | 64 | 512 | 4 | ~302M |
| huge | 1280 | 32 | 16 | 80 | 640 | 4 | ~? (config supports, not released) |

Decoder is always `encoder_dim / 2`, depth 4, same head count family. Per-size
learning rate differs (tiny 8e-4, base 2e-4); default `defaults.yaml` lr is
1e-4.

## Training defaults (`universal-brain/configs/defaults.yaml`)

- Masking: `CombinedMask` of per-modality `RandomMask(mask_ratio=0.75,
  exact_ratio=true)` — released config confirms one 0.75 RandomMask per
  device (eeg, meg, ieeg, fmri, fnirs), each applied independently.
- Position embeddings (shared across tokenizers via
  `launch.share_positional_embeddings`):
  - time: `TimeInSeconds`, `base=640.0`, `max_frequency=10.0 Hz`,
    `token_time=center` (token embedded at mean sample time)
  - space: `ChannelPositionEmbeddings`, `n_spatial_dims=3`,
    `coordinate_scale=5.0`, `unknown_position=true`
- Optimizer: AdamW `lr=1e-4, weight_decay=0.02`,
  `OneCycleLR` `pct_start=0.1`, `div_factor=20` (per-size max_lr in
  `model_sizes.yaml`). bf16-mixed precision, `compile_model`, gradient clip
  1.0, seed 33, DDP `find_unused_parameters_true`, `n_epochs=30` default,
  early-stopping patience 5 on `val/neuro_loss` (brain losses only —
  stimulus loss excluded, it overfits first).
- Data: segmenter `duration=8s, stride=8s`; `num_workers=8`;
  `sampling.exponent=0.5`; `train_samples=3,072,000` windows/epoch,
  `val_samples=30,720`.
- Paper says warmup-stable-decay; `configs/grids/wsd.yaml` overrides the
  scheduler to `WarmupStableDecay`. Flagship `large` run: linear warmup
  9k steps to peak `1.5e-4`, constant until step 360k, decay to 0 over the
  last 36k ∝ `(1 − √t)`; 396k steps, batch 1024 windows.

## MEG config specifics (`universal-brain/configs/meg.yaml` + released `config.json`)

Extractor (`MegExtractor`, wraps `MneRaw`):
`frequency=200 Hz`, `picks=[mag, grad]`, `filter=[0.1, 75]` (FIR),
`notch_filter=[50, 60]`, `scaler=RobustScaler` (cached in header),
`store_dtype=float16`, `clamp=20.0`, `channel_order=per_recording`,
`allow_missing=true`, `apply_sss=maxshield`, `compensation_grade=3`,
`drop_bads=false`, `offset=0`, `baseline=None`, `batch_transform=None`.

Space patchifier: `NonOverlapping`, `dim=1` (channel axis — **each channel is
one spatial unit**), `num_patches=all`, `num_sampled_patches=64` (train-time
subsample of ≤64 valid channels per window; `encode()` uses all).

Time patchifier: `NonOverlapping`, `dim=-1`, `patch_size=100` → 0.5 s patches
at 200 Hz → 16 time tokens per 8 s window.

Space pos-embed: `MegSensorEmbeddings` — `encoding=xyz`,
`n_spatial_dims=3`, `coordinate_scale=5.0`, `min_frequency=1.0`,
`max_frequency=32.0`, `unknown_position=true`, `n_direction_features=3`,
`n_coil_classes=2`, `n_name_buckets=4096`. Positions come from
`MegChannelPositions` with `coord_frame="mni"`, `unknown_recordings=true`
(per-recording channel positions; falls back to a learned "unknown" code
when no `dev_head_t`/MRI).

Input projection: `ConvStackPatchCnn` — the NeuroCLUS patch encoder
(`projections.py`): 4× `Conv1d → GroupNorm(gcd(8,C)) → GELU` with
`channels=[128]×4`, `kernel_sizes=[9,7,3,3]`, `strides=[5,4,2,2]`,
`paddings=[4,3,1,1]`, then flatten + linear to token width. A MEG token is
one channel × 0.5 s = 100 samples → 768 (base). (EEG/MEG/iEEG use this CNN;
fMRI/fNIRS use per-region/linear projections.)

Target side: `target_normalization=true` (z-score per patch);
`regressed_target_stats=[log_std]` weight 1.0;
`quantizer`: `ResidualQuantizer` `num_quantizers=4, codebook_size=512,
decay=0.99, kmeans_init=true, threshold_ema_dead_code=2.0,
freeze_after_steps=1000`;
`loss`: `CodeCrossEntropyLoss`, `normalize=true`, `label_smoothing=0.1`;
metric `OnlinePearsonCorr` on val/test.

Feature spec: `meg` continuous, nominal `in_dim=306`, shape `[306, 1600]`
(306 = max Neuromag channels, 1600 = 8 s @ 200 Hz); channel axis is dynamic
via `channel_order=per_recording`.

Dataset pools (`meg.yaml`): `base` (studies with stimuli) weight 5.07 and
`extended` weight 5.53 — these are `train_hours ** 0.25` shares; combined
with `sampling.exponent=0.5` this implements the paper's two-level
fourth-root-then-square-root sampling.

## Paper numbers (for reference, `paper/universal_brain_model.pdf`)

- Pretraining corpus: 113.1k hours, 35k+ individuals, 6 devices
  (EEG 29%, MEG 15%, iEEG 30%, fMRI 17%, fNIRS 9% sampling shares after
  fourth-root-of-hours pooling; MEG itself only ~1.6k h of SQUID data)
- Window 8 s (16 s fMRI/fNIRS); ≤64 spatial units/window; ≤1024 tokens/window
- 75% of brain patches masked per device, jointly in one encoder pass
- 4-layer decoder (half width), stimulus tokens (when present) fully masked
- Stimulus features: Llama-3.2-3B text (3072-d), w2v-BERT 2.0 audio (1024-d),
  DINOv2-L image/video (1024-d); `stim.yaml` layouts `fused` (cat → 5120-d)
  or `separate`; one token per 50 ms (20 Hz); zeros for absent modalities
- Reconstruction: discrete codes of residual VQ (4 levels × 512 codes;
  iEEG 2048), k-means init on z-scored patches, EMA updates first 1000 steps
  then frozen; fMRI/stimulus MSE; iEEG both MSE + codes; log-std regressed
  as auxiliary target
- Optim: AdamW, batch 1024 windows, 396k steps, warmup-stable-decay
- Leakage control: 95 of 132 scored task-device pairs fully excluded from
  pretraining; 37 partially (participant/stimulus-level splits via
  `MarkTestStimuli`/`MarkSiblingTest`/`PretrainSpans` in
  `universal_brain/neuralbench_holdout.py` — same-participant mappings
  across studies hardcoded, e.g. HCP-MEG↔HCP-fMRI, NOD↔HAD-MEEG)

## Licensing / access notes

- Code MIT; released weights CC BY-NC 4.0 (non-commercial).
- `facebook/universal-brain-base` config is fully inspectable (done above);
  `Llama-3.2-3B` stimulus extractor is gated (only needed for stim runs).
- Released checkpoints = the **four smallest sizes trained 90k steps with
  OneCycleLR on the datasets cleared for release** (paper §A.4/A.5);
  encoder-only (`decoder: None` in release `config.json`). The flagship
  308M `large` (396k steps, WSD, full corpus) is not released.
- Stimulus features are read at **2/3 model depth** (`layers: 0.6667` in
  `neuralset/presets/presets.yaml`), resampled to 20 Hz; `StimulusDropout`
  keeps each stimulus's targets with prob `min(1, 33/r)`, r = presentations
  per study. Stimulus tokens are masked via `ModalityMask` added in
  `launch.py` (`CombinedMask` = per-device `RandomMask(0.75, exact)` +
  `ModalityMask` per stim tokenizer).
- neuralbench==0.5.0 provides the 74-task/132-pair evaluation harness with
  adaptations `frozen_mean_linear`, `frozen_no-agg_attentive` (attentive
  probe), `lplora-r8`, `lpft_no-agg_attentive` (AP-FT).
