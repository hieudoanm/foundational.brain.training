"""Release-grade checkpoint metadata (Phase 12 §3).

Every released checkpoint MUST carry all REQUIRED_FIELDS; ``validate``
raises on missing fields so nothing ships undocumented.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

REQUIRED_FIELDS = [
    "model_family", "model_size", "architecture_version",
    "training_objective", "dataset_manifest", "dataset_licences",
    "training_config", "preprocessing_config", "tokenizer_config",
    "git_commit", "training_duration_s", "seed", "evaluation_results",
]


def build_metadata(*, model_family="opm-foundation", model_size="xtiny",
                   architecture_version="0.1.0",
                   training_objective="masked_reconstruction",
                   dataset_manifest=None, dataset_licences=None,
                   training_config=None, preprocessing_config=None,
                   tokenizer_config=None, git_commit="unknown",
                   training_duration_s=None, seed=0,
                   evaluation_results=None, extras=None) -> dict:
    meta = {
        "model_family": model_family,
        "model_size": model_size,
        "architecture_version": architecture_version,
        "training_objective": training_objective,
        "dataset_manifest": dataset_manifest or {},
        "dataset_licences": dataset_licences or {},
        "training_config": training_config or {},
        "preprocessing_config": preprocessing_config or {},
        "tokenizer_config": tokenizer_config or {},
        "git_commit": git_commit,
        "training_duration_s": training_duration_s,
        "seed": seed,
        "evaluation_results": evaluation_results or {},
        "created_at": time.time(),
    }
    if extras:
        meta.update(extras)
    return meta


def validate_metadata(meta: dict) -> list[str]:
    """Fields must be PRESENT; empty dicts are allowed (e.g. no evals yet)."""
    return [k for k in REQUIRED_FIELDS if k not in meta or meta[k] is None]


def save_release_checkpoint(model, tokenizer, path, metadata: dict) -> Path:
    """Save model+tokenizer+metadata in one .pt for distribution."""
    import torch
    from foundational_train.models.checkpoints import save_checkpoint  # reuse state-dict format
    missing = validate_metadata(metadata)
    if missing:
        raise ValueError(f"checkpoint metadata incomplete: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = torch.load(path, map_location="cpu", weights_only=False) \
        if path.exists() else None
    # write via foundational_train.models.checkpoints format + metadata block
    buf = path.with_suffix(".tmp.pt")
    save_checkpoint(model, str(buf), extra={
        "release_metadata": metadata,
        "tokenizer_config": _tokenizer_config(tokenizer),
    })
    buf.replace(path)
    return path


def _tokenizer_config(tokenizer) -> dict:
    return {
        "patch_samples": getattr(tokenizer, "patch_samples", None),
        "d_model": getattr(tokenizer, "d_model", None),
        "type_vocab": getattr(tokenizer, "type_vocab", None),
        "axis_vocab": getattr(tokenizer, "axis_vocab", None),
        "modality_vocab": getattr(tokenizer, "modality_vocab", None),
    }
