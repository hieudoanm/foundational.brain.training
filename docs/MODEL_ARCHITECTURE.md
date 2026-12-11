# Model Architecture

Shared brain Transformer (`models/`). Modality-specific tokenisers feed a
single reusable encoder; the reconstruction decoder is separate so
encoder-only checkpoints are the portable artifact.

## Components

```
recording -> [tokenizer: OPMMegTokenizer] -> tokens (B,N,token_dim)
          -> BrainEncoder: input_proj -> TransformerEncoder(pre-norm) -> LayerNorm
          -> contextualised embeddings (B,N,enc_dim)   [THE ARTIFACT]
          -> BrainDecoder: in_proj(enc->dec) + mask_token -> Transformer(dec_dim,depth4)
                          -> head -> recon (B,N,patch_samples)
```

| file | role |
|---|---|
| `configuration.py` | `ModelConfig` + `PRESETS` verified vs upstream `model_sizes.yaml` |
| `encoder.py` | `BrainEncoder` — variable N, `src_key_padding_mask` + `mask` passthrough, freeze/unfreeze |
| `decoder.py` | `BrainDecoder` — enc_dim→dec_dim proj, learned mask token, depth-4 transformer, patch head |
| `foundation_model.py` | `FoundationModel` — wires tokenizer slot + encoder + decoder; `encoder_state_dict()` / `from_encoder_checkpoint()` |
| `checkpoints.py` | `save_checkpoint` / `load_checkpoint` (full model + config) |

## Presets (verified vs upstream `configs/model_sizes.yaml`)

| preset | enc dim/depth/heads | dec dim/depth/heads | enc params (ours) | upstream claim |
|---|---|---|---|---|
| xtiny | 128/6/2 | 64/4/2 | 1.19M | ~1.2M |
| tiny | 192/12/3 | 96/4/3 | 5.36M | ~5M (ViT-Ti) |
| small | 384/12/6 | 192/4/6 | 21.3M | ~21M (ViT-S) |
| base | 768/12/12 | 384/4/12 | 85.2M | ~85M (ViT-B) |
| large | 1024/24/16 | 512/4/16 | — | ~302M total (ViT-L) |

Encoder parameter counts match upstream claims within ~5% (differences:
our input projection + no ConvStackPatchCnn front-end). Decoder runs at
`dec_dim` like upstream. Default start preset: **tiny**.

## Modality interface

A modality = tokenizer `nn.Module` with `forward(batch) -> (tokens,
token_mask)` + vocab metadata (`type_vocab`, `axis_vocab`, …). The encoder
never sees modality-specific structure — only `(B,N,token_dim)` tensors
and a validity mask. Only `OPMMegTokenizer` is operational; no fake
adapters exist.

## Masking contract

`token_mask` (B,N) bool True=valid → `src_key_padding_mask=~token_mask`.
Masked-token positions for the decoder are supplied explicitly as
`masked_positions` (B,N) — the encoder is never given masked signal values
(Phase 07 wires the 75% strategy).

## Checkspoint interface

- `save_checkpoint(model, path)` → `{model, encoder{state_dict,config}, config}`
- `load_checkpoint(path)` → full model
- `model.encoder_state_dict()` → encoder-only artifact (the released-checkpoint analogue)
- `FoundationModel.from_encoder_checkpoint(...)` → fresh model + loaded encoder

## Diagram

```
        ┌──────────────┐   tokens+mask    ┌─────────────────────┐
 window │ OPMMegTok-   │ ───────────────► │ BrainEncoder        │
 signals│ enizer       │                  │  input_proj         │
        └──────────────┘                  │  TransformerEnc(L)  │──► emb (B,N,D)
                                          │  LayerNorm          │        │
                                          └─────────────────────┘        ▼
                                                            ┌─────────────────────┐
                                              mask_tokens ─►│ BrainDecoder        │──► recon patches
                                                            │  in_proj+mask_tok   │
                                                            │  TransformerEnc(4)  │
                                                            │  head -> S samples  │
                                                            └─────────────────────┘
```
