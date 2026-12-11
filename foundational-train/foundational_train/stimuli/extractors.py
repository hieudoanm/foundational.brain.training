"""Reference stimulus feature extractors (Phase 08).

Versions pinned to Meta Universal Brain's upstream references (verified in
Phase 01 docs/META_REPLICATION_NOTES.md). Extractors are LAZY: they raise an
informative error until the model + weights are installed — features are
cached to disk so extraction runs once, never per epoch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

#: name -> (upstream model id, pinned version note, output dim, licence note)
REFERENCE_EXTRACTORS: dict[str, dict] = {
    "llama-3.2-3b-text": {
        "model": "meta-llama/Llama-3.2-3B",
        "version": "3.2-3B instruct (upstream reference; verify checkpoint hash before use)",
        "dim": 3072,
        "modality": "text",
        "license": "Llama 3.2 Community License",
        "status": "not_installed",
    },
    "wav2vec2-bert-2.0": {
        "model": "facebook/w2v-bert-2.0",
        "version": "w2v-bert-2.0 (upstream reference)",
        "dim": 1024,
        "modality": "audio",
        "license": "Apache-2.0",
        "status": "not_installed",
    },
    "dinov2-large": {
        "model": "facebook/dinov2-large",
        "version": "dinov2-large (upstream reference)",
        "dim": 1024,
        "modality": "image_video",
        "license": "Apache-2.0",
        "status": "not_installed",
    },
    "dinov2-base": {
        "model": "facebook/dinov2-base",
        "version": "dinov2-base (faster variant for CPU extraction)",
        "dim": 768,
        "modality": "image_video",
        "license": "Apache-2.0",
        "status": "not_installed",
    },
}


def list_extractors() -> dict[str, dict]:
    return {k: dict(v) for k, v in REFERENCE_EXTRACTORS.items()}


def feature_cache_path(cache_dir: str | Path, stimulus_id: str,
                       extractor: str, dim: int) -> Path:
    """Deterministic cache path; features stored as .npz {features, meta}."""
    h = hashlib.sha256(f"{stimulus_id}|{extractor}|{dim}".encode()).hexdigest()[:16]
    return Path(cache_dir) / extractor / f"{h}.npz"


def load_or_extract(cache_dir: str | Path, stimulus_id: str, extractor: str,
                    extractor_fn) -> tuple[np.ndarray, Path]:
    """Return cached features or run ``extractor_fn() -> (T,D) array`` once."""
    spec = REFERENCE_EXTRACTORS.get(extractor)
    if spec is None:
        raise KeyError(f"unknown extractor {extractor!r}; known: {sorted(REFERENCE_EXTRACTORS)}")
    dim = spec["dim"]
    path = feature_cache_path(cache_dir, stimulus_id, extractor, dim)
    if path.exists():
        z = np.load(path)
        return z["features"], path
    out = extractor_fn()
    extra_meta = {}
    if isinstance(out, tuple):
        features, extra_meta = out
    else:
        features = out
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features[None, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"stimulus_id": stimulus_id, "extractor": extractor,
            "extractor_version": spec["version"], "dim": int(features.shape[-1]),
            **extra_meta}
    np.savez_compressed(path, features=features, meta=json.dumps(meta))
    return features, path


def register_custom_extractor(name: str, spec: dict) -> None:
    """Register a project-local extractor (e.g. a small pretrained encoder)
    without touching the reference table."""
    REFERENCE_EXTRACTORS[name] = spec
