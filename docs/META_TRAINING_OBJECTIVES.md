# Meta Universal Brain — Training Objectives

What the model is trained to predict, exactly as implemented. Sources:
`neuraltrain/pretrain/{model,tokenizer,masking,quantization,losses}.py`,
`universal_brain/configs/{defaults,meg,stim}.yaml`, paper §A.4 + Table S5.

## Window construction

- 8 s windows, stride 8 s (non-overlapping), within recording stretches
  outside held-out NeuralBench windows; 16 s for fMRI/fNIRS
- ≤64 spatial units per window (MEG: channels; `num_sampled_patches=64`,
  random subset per window during training, fixed-seed subset in validation,
  all channels in `encode()`)
- ≤1024 tokens/window (64 channels × 16 time patches for MEG)
- Brain patch = 1 channel × 0.5 s = 100 samples @ 200 Hz
- Stimulus stream = 20 Hz tokens (one per 50 ms) over the same window,
  on the same `TimeInSeconds` clock

## Masking

`CombinedMask` per training step:

| Modality | Mask | Ratio |
|---|---|---|
| each brain device (meg, eeg, …) | `RandomMask(exact_ratio=true)` | exactly 75% of that window's valid tokens |
| each stimulus tokenizer | `ModalityMask` | 100% of valid tokens (always fully masked) |

"Exactly 75%" is per window per device (paper: "exactly 75% of each
window's brain tokens"). Masks are independent across modalities/devices
but applied in one encoder pass. Padded/invalid positions are never masked
or predicted. With a decoder, masked tokens are removed from the encoder
input entirely: the encoder sees only the visible 25% of brain tokens
(stimulus tokens are also masked, so they never reach the encoder either);
the decoder reconstructs both masked brain targets and the full stimulus
stream.

## Targets (MEG/EEG/iEEG/fNIRS branch)

1. **Per-patch normalization** (`target_normalization: true`): each patch's
   100 samples z-scored → amplitude removed, shape kept.
2. **Residual VQ** (`ResidualQuantizer`, `quantization.py`):
   - 4 quantizer levels × 512 codes (iEEG: 4 × 2048)
   - EMA k-means codebook updates (`decay=0.99`), k-means init on z-scored
     patches, `threshold_ema_dead_code=2.0`, DDP all-reduce sync,
     `freeze_after_steps=1000` (frozen thereafter)
   - prediction = per-level code classification → `CodeCrossEntropyLoss`:
     CE(logits, codes, label_smoothing=0.1) averaged over the 4 levels,
     divided by `ln(512)` (chance-normalized → loss starts ≈1)
3. **log-std regression**: because z-scoring deletes amplitude, the model
   also predicts `log_std` of each masked patch — MSE whose error is
   divided by the batch variance of that statistic, weight 1.0
   (`regressed_target_stats_weight`)
4. **iEEG only**: additionally MSE on the z-scored patch itself, weight 1
   (MEG/EEG/fNIRS do NOT regress the patch — codes + log_std only)

## Targets (fMRI / stimulus branch)

- fMRI: MSE on z-scored patch + its mean and log-std, weight 2; per-region
  (407 Glasser+subcortical) input/output projections, rank 64
- Stimulus stream: **MSE** on `target_normalization`-normalized features
  (concatenated Llama-3.2-3B + w2v-BERT + DINOv2-L @ 2/3 depth, 20 Hz);
  `OnlinePearsonCorr` logged. Regressing stimulus features from brain
  tokens = cross-modal distillation; the encoder learns to decode stimuli
  from brain activity alone (brain→stim direction; stimulus tokens are
  never encoder inputs since fully masked)

## Loss aggregation (`pl_module.py`, `model.py`)

- Each modality's loss is a weighted mean over its masked tokens;
  modalities weighted by their share of windows containing ≥1 masked
  position → device sampling shares double as loss weights (paper §A.4)
- `monitor: val/neuro_loss` — brain losses only; stimulus loss overfits
  first and is excluded from early stopping / checkpoint selection
- `StimulusDropout` callback: per study, stimulus targets kept with
  probability `min(1, 33/r)` where r = presentations of that stimulus —
  rare stimuli (movie frames) down-weighted vs frequent ones (words)

## What is NOT a target

- Behavioral/clinical labels (paper explicit)
- Unmasked (visible) tokens — reconstruction loss only on masked positions
- Channel identity beyond position/sensor embeddings (no contrastive or
  channel-classification loss)

## Optimization

- AdamW `lr=1e-4, wd=0.02` (per-size max_lr in `model_sizes.yaml`),
  bf16-mixed, grad clip 1.0, seed 33, compile
- Released/scaling runs: OneCycleLR, `pct_start=0.1`, `div_factor=20`,
  `n_epochs=30`, batch 1024 windows, 90k steps
- Flagship run (paper): WarmupStableDecay — linear warmup 9k steps to peak
  1.5e-4, constant to step 360k, decay to 0 over last 36k ∝ (1−√t);
  396k steps total
- Early stopping patience 5 on `val/neuro_loss`
