# Release Checklist (Phase 12 §7)

- [x] Inference package (`inference/`) separated from training deps
- [x] Typed API: load_model / load_processor / encode / encode_batch /
      get_embeddings / get_model_info
- [x] Output shapes documented (per_token/per_window/per_sensor/pooled)
- [x] Checkpoint metadata schema + enforcement (13 required fields)
- [x] UBE adapter (`adapters/universal_brain.py`) — stable interface,
      no training-code imports
- [x] Model card (MODEL_CARD.md)
- [ ] **Release checkpoint** — blocked: needs CI-trained weights +
      resolved UCL licence before any redistribution
- [ ] GitHub repo public + install docs — repo has no remote yet
- [ ] Example notebooks — pending first real checkpoint
- [ ] Licence audit: code (TBD), weights (blocked on UCL licence),
      stimulus encoders (Llama community / Apache-2.0 noted in
      stimuli/extractors.py)

Blocked items are licence/data gated, not engineering gaps.
