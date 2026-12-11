# Replication Gap Analysis — OPM-first Universal Brain

What we reuse verbatim, what we adapt, what we must write. Scope: an
OPM-first replication of Meta's masked-autoencoder brain model, per the
phased plan in `prompts/`.

## Reuse as-is (pip-installable upstream)

| Component | Source | Why |
|---|---|---|
| `neuraltrain` pretrain framework | `neuraltrain[pretrain]==0.5.0` (or neuroai monorepo) | `PretrainedModel`, `Tokenizer`, patchifiers, masking, quantizer, losses, Lightning module — the entire training engine |
| `neuralset` | `neuralset==0.5.0` | Study/Events/extractor framework, `MneRaw`/`MegExtractor`, `MegChannelPositions`, `ChannelPositions`, `AggregatedExtractor`, stimulus extractor presets |
| `neuralbench` | `neuralbench==0.5.0` | Evaluation harness + adaptation strategies (attentive probe, LoRA, AP-FT); MEG sub-benchmark reusable for SQUID MEG eval |
| `universal-brain` configs | repo `configs/*.yaml` | `defaults.yaml`, `meg.yaml`, `model_sizes.yaml` are the recipe — copy and specialize |
| `PretrainedEncoder` | `neuraltrain/pretrain/encoder.py` | Downstream feature-extraction API for probes/fine-tuning |

**Recommendation**: build on the released `0.5.0` packages rather than the
monorepo HEAD — the released versions are what the checkpoints/configs
target, and the monorepo has moved on (e.g. `ChannelFeatureEmbeddings`,
new extractors). Pin versions; vendor nothing yet.

## Adapt (config-level, no code changes expected)

| Item | Change |
|---|---|
| Device yaml | New `opm.yaml` modeled on `meg.yaml`: same extractor params (200 Hz, 0.1–75, notch 50/60, RobustScaler, clamp 20, float16), `channel_order=per_recording`, `allow_missing`, `num_sampled_patches=64`, `patch_size=100`, `TimeInSeconds`, `MegSensorEmbeddings(encoding="xyz")`, `ConvStackPatchCnn`, VQ 4×512, `CodeCrossEntropyLoss` |
| Position extractor | `MegChannelPositions` with `coord_frame`/`normalize` chosen per dataset availability (`"mni"` if dev_head_t+MRI, `"head"`/`"device"` otherwise, `unknown_recordings=true` always). Possibly `coil_class_source="coil_type"` |
| Studies | New neuralset `Study` classes/adapters for OPM datasets (UCL auditory via `mne.datasets.ucl_opm_auditory`, BIDS OPM datasets). neuralfetch has no OPM studies → write thin study configs |
| Sampling | `subset_weights`/`exponent` retuned for OPM pool sizes (tiny corpus → exponent closer to uniform or single pool) |
| Model size | Start `tiny` (5M) or `small` (21M); `base` 85M is likely too big for OPM-only data |
| Schedule | OneCycleLR defaults fine for short runs; WSD only if replicating the flagship recipe at scale |

## Implement (new code required)

1. **OPM dataset adapters** — neuralset studies/events for each OPM
   corpus; per-dataset channel-name → loc/orientation conventions;
   triaxial-axis handling decision (keep 3 channels vs merge to 1).
2. **OPM position extractor (maybe)** — only if `MegChannelPositions`
   can't handle a dataset's `loc` layout (e.g. missing orientations,
   device-frame-only geometry, or per-time geometry). Start by trying the
   existing extractor; extend only where it raises.
3. **HFC / reference regression (decision needed)** — faithful replication
   says skip it; OPM signal quality says include it. If included, implement
   as an `MneRaw` batch_transform or preprocessing step and **record it as
   a deliberate deviation** in experiment docs. Cheapest faithful-first
   option: run without HFC, measure reconstruction quality, then ablate.
4. **OPM eval protocol** — no NeuralBench OPM tasks. Minimal: leave-one-
   subject-out linear/attentive probes on the UCL auditory task (auditory
   decoding), plus reconstruction diagnostics (the built-in
   `ReconstructionMonitor`: overlay/PSD/Pearson/topomap).
5. **Training config + launch glue** — an `opm.yaml` + a small launch
   script (or direct exca config) mirroring `universal_brain.launch`'s
   merge logic for a single device; can skip `launch.py` entirely and
   write the merged config by hand for one device.

## Smallest faithful replication experiment (proposed Phase 02–04 scope)

**"OPM-tiny": single-device masked autoencoder on UCL OPM auditory.**

- Data: `ucl_opm_auditory` (sub-002 shown in tutorial; full dataset per
  MNE registry), 8 s windows stride 8 s, all valid channels (≤64 sampled)
- Tokenizer: `MegExtractor` settings verbatim; `MegChannelPositions`
  `coord_frame` per available geometry (fallback `unknown_recordings`);
  `MegSensorEmbeddings xyz`; `TimeInSeconds`; time patch 100; space patch
  = per-channel; `ConvStackPatchCnn`; VQ 4×512 EMA freeze@1000;
  log_std weight 1; `CodeCrossEntropyLoss` normalize+smooth 0.1
- Model: `tiny` encoder (192d/12L/3H) + 4-layer half-width decoder,
  4 register tokens, modality embedding
- Masking: RandomMask 0.75 exact (no stimulus initially — brain-only;
  stimulus stream is phase 08)
- Optim: AdamW 1e-4-ish (tiny max_lr 8e-4 per model_sizes), OneCycleLR,
  bf16, seed 33, batch 1024 windows (or smaller — dataset is small)
- Eval: val `neuro_loss` + `OnlinePearsonCorr`; reconstruction monitor;
  downstream probe on the auditory task

This exercises every component of the recipe on real OPM data at minimal
cost, and its failures localize the gaps above.

## Risks / open questions

- **Data volume**: OPM-only pretraining may be too small to learn
  anything beyond dataset-specific structure. Mitigation: the architecture
  accepts mixed devices — could pretrain on SQUID MEG studies (neuralfetch
  has them) + OPM, letting OPM borrow EEG/MEG representations (paper shows
  MEG benefits most from joint pretraining). Decide after dataset inventory.
- **Geometry poverty**: if most OPM datasets lack usable positions, the
  position embedding contributes little; the `unknown_position` code path
  keeps training stable but spatial generalization suffers.
- **Version drift**: `universal-brain` pins `neuraltrain==0.5.0`; the
  neuroai monorepo HEAD has extra features (ChannelFeatureEmbeddings,
  device_patching for fMRI). Use released 0.5.0 packages; cherry-pick
  nothing unless needed.
- **Licensing**: released weights are CC BY-NC; OPM datasets have
  per-dataset terms — resolve in Prompt 02 before downloading at scale.
- **HFC deviation**: any OPM denoising we add makes results non-comparable
  to Meta's SQUID pipeline; document as experimental variable.
