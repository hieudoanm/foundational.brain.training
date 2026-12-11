# OPM-MEG Tokeniser

Geometry-aware spatial-temporal tokeniser (`tokenizers/`). Converts
preprocessed recordings into Transformer-compatible tokens — **tokens
only, no Transformer layers** (Phase 05 scope).

## Token definition

One token per **(channel × temporal patch)**:

```
token[b, c, p] = LayerNorm(
    patch_proj(signals[b, c, p*S:(p+1)*S])     # (S,) -> d_model
  + geometry(pos, orient, missing)            # continuous coords + orient + missing flag
  + type_embed[channel_type[c]]               # learned, broadcast over p
  + axis_embed[measurement_axis[c]]           # learned, broadcast over p
  + modality_embed[modality[b]]               # optional
  + temporal_pos[p]                           # sinusoidal-init learned PE
)
```

Output: `tokens (B, C*P, d_model)` channel-major flatten + `token_mask
(B, C*P)` bool (True = valid). Padded tokens are zeroed.

## Files

| file | contents |
|---|---|
| `opm_meg.py` | `OPMMegTokenizer` (nn.Module), `build_vocab`, `sample_from_meta`, `encode_sample` |
| `spatial.py` | `FourierFeatures` (random Fourier map), `CoordEmbed`, `OrientationEmbed`, `GeometryEmbed` |
| `temporal.py` | `patchify`, `PatchProject`, `TemporalPositionEmbed` |
| `masking.py` | `collate` (variable C/T padding), `time_valid_mask` |
| `viz_tokens.py` | real-data visualisation CLI |

## Key properties (per spec)

- **Configurable patching** — `patch_samples` (default 100 = 0.5 s @ 200 Hz);
  window/patch duration are *not* hardcoded anywhere.
- **Continuous spatial coords** — positions go through random Fourier
  features (γ(x)=√(2/D)·cos(Wx+b), σ=10) → MLP, so location is a continuous
  signal, not a channel index. Sensor *identity* lives only in the
  type/axis embeddings.
- **Sensor ≠ channel** — tokens are per measurement channel (axis);
  `sensor_id` grouping stays in metadata.
- **Variable geometry** — static per-channel `loc` (positions/orientations)
  or per-patch `positions_t`/`orientations_t`/`geom_missing_t` batch keys
  for time-varying geometry; each patch gets the geometry at its time.
- **Missing geometry explicit** — NaN positions → zeroed coords + learned
  `missing` embedding + `geom_missing` flag. Never fabricated.
- **Batching** — `collate` pads variable channel counts and lengths;
  `token_mask` covers both channel absence and trailing partial patches.

## Reference configuration

```python
tok = OPMMegTokenizer(
    patch_samples=100,          # 0.5 s @ 200 Hz
    d_model=128,
    type_vocab=build_vocab(channel_types),
    axis_vocab=build_vocab(measurement_axes),
)
batch = collate([encode_sample(s, tok) for s in samples])
tokens, mask = tok(batch)
```

UCL run-001 window 0 → **1520 tokens** (95 ch × 16 patches) × d=128,
all valid. Figure: `data/ucl_opm_auditory/tokenizer_viz.png`
(regenerate: `python -m foundational_set.viz_tokens <preprocessed_dir>`).

## Tests

`tests/test_tokenizer.py` — 9 tests: token count/shape, patch boundaries,
variable channel counts & sfreq/patch configs, missing geometry explicitness,
time-varying geometry path, padding masks for variable lengths,
backpropagation, `sample_from_meta` bridge.

## Not yet done (by design)

- No Transformer/attention layers — tokens are the deliverable.
- No learned sensor-identity embedding beyond type/axis (location is
  continuous; per-sensor ID embedding deliberately omitted so the model
  generalises across sensor layouts — revisit if needed).
- OptiTrack head-motion → `positions_t` wiring (GeometrySeries exists in
  schema; trajectories not yet parsed).
