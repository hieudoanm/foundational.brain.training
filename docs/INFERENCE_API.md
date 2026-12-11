# Inference API (Phase 12)

Deps: torch, numpy, zarr only. mne NOT required (input is a
preprocessed run dir: meta.json + signals.zarr).

```python
from foundational_train.inference.api import load_model, load_processor

model = load_model("checkpoints/opm-xtiny.pt",
                   recording_meta=json.load(open("run/meta.json")))
proc = load_processor({"patch_samples": 100, "d_model": 128},
                      recording_meta=meta)
out = model.encode("data/ucl_opm_auditory/preprocessed/run-001",
                   batch_size=8)
```

## API surface
- `load_model(path, device=None, recording_meta=None) -> OPMModel`
- `load_processor(tokenizer_config, recording_meta=None) -> OPMMegTokenizer`
- `model.encode(recording_dir, batch_size=8, meg_only=True)`
- `model.encode_batch(samples, window_ids=None, batch_size=8)`
- `model.get_embeddings(...)` — alias of encode
- `model.get_model_info() -> ModelInfo`

## Outputs (`EmbeddingOutputs`)
| field | shape | meaning |
|---|---|---|
| per_token | (W*N, d_enc) | encoder embedding per channel×patch token, window-major |
| per_window | (W, d_enc) | masked mean over valid tokens per window |
| per_sensor | (W, C, d_enc) | masked mean over each sensor's patch tokens |
| pooled | (d_enc,) or None | mean over all valid tokens (opt-in) |
| token_mask | (W, N) bool | valid-token mask (padding excluded from pools) |

Embeddings are distributed representations — NOT interpretable brain maps.

## Devices
CPU (xtiny/tiny verified), CUDA, MPS via `device=` passthrough.
Frozen encoder: model is `.eval()` + `torch.no_grad()` in encode paths;
fine-tuning uses `training/pretrain.py`, not this API.
