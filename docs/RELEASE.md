# Release Checklist (Phase 12 §7)

- [x] Inference package (`inference/`) separated from training deps
- [x] Typed API: load_model / load_processor / encode / encode_batch /
      get_embeddings / get_model_info
- [x] Output shapes documented (per_token/per_window/per_sensor/pooled)
- [x] Checkpoint metadata schema + enforcement (13 required fields)
- [x] UBE adapter (`adapters/universal_brain.py`) — stable interface,
      no training-code imports
- [x] Model card (MODEL_CARD.md)
- [ ] **Release checkpoint** — needs CI-trained weights (run in
      progress). Licence: project owner has decided redistribution does
      not require dataset licence clearance; dataset licences are still
      documented per-checkpoint in release_metadata.
- [ ] GitHub repo public + install docs — repo has no remote yet
- [ ] Example notebooks — pending first real checkpoint
- [x] Licence stance decided by project owner: redistribution permitted
      without per-dataset clearance; licences still recorded in
      checkpoint metadata for transparency

Blocked items are licence/data gated, not engineering gaps.
