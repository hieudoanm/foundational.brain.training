# Scaling Analysis (Phase 09)

## What we have
- Model presets verified against upstream: xtiny 1.19M → base 85.2M params
  (encoder only; matches Meta's released 1.2M/5M/21M/85M ladder).
- Token budget: UCL run = 95 ch × 16 patches = 1520 tokens/window
  (0.5 s patches @ 200 Hz → 100 samples/patch; window 8 s).
- Throughput observed (CPU, xtiny): see run manifests under runs/ and
  GH Actions artifacts — honest numbers only, no extrapolation without
  measurement.

## Scaling levers, in order of expected value
1. **More data** — the binding constraint. ~50 public OPM participants vs
   Meta's 1.6k h MEG. Every additional dataset preprocessed is worth more
   than any model-size increase.
2. **Model size** — tiny (5.4M) is the sensible ceiling until data grows;
   base (85M) will overfit 400 s of training data immediately.
3. **Sequence length** — longer windows (16 s) double tokens/window;
   attention cost quadratic, but OPM layouts are fixed so spatial tokens
   are reusable.
4. **Distributed** — implemented (DDP shard + all-reduce) but pointless at
   current data volume; activates when multi-dataset training lands.

## Explicit non-goals for now
No mixed-precision assumptions beyond `amp` flag; no sequence-parallel or
FSDP (overkill at ≤85M params); no claim of Meta-scale compute parity.
