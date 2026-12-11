"""Public inference API (Phase 12 §6).

    model = load_model("ckpt.pt")
    proc = load_processor(tokenizer_config)
    out = model.encode(recording_dir)          # or batch of signal tensors
    emb = model.get_embeddings(recording_dir)
    info = model.get_model_info()

Output semantics (documented in docs/MODEL_CARD.md):
- per_token:    (N_tokens, d_model) — one row per channel×patch token
- per_window:   (n_windows, d_model) — mean over valid tokens per window
- per_sensor:   (n_channels, d_model) — mean over that sensor's patch tokens
- pooled:       (d_model,) — mean over all valid tokens (optional)
Embeddings are NOT interpretable brain maps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from foundational_train.models.foundation_model import FoundationModel
from foundational_train.models.checkpoints import load_checkpoint
from foundational_set.masking import collate
from foundational_set.opm_meg import (
    OPMMegTokenizer, build_vocab, sample_from_meta, encode_sample)
from foundational_train.inference.process import iter_windows, load_run


@dataclass
class ModelInfo:
    family: str
    size: str
    architecture_version: str
    objective: str
    checkpoint: str
    n_params: int
    device: str
    supported_modalities: list[str]
    requires: dict


@dataclass
class EmbeddingOutputs:
    per_token: torch.Tensor          # (N,d) flattened across windows? see note
    per_window: torch.Tensor         # (W,d)
    per_sensor: torch.Tensor         # (W,C,d)
    pooled: torch.Tensor | None      # (d,) or None
    token_mask: torch.Tensor         # (W,N) bool
    windows: list[int]


class OPMModel:
    """Frozen-or-finetunable encoder wrapper."""

    def __init__(self, model: FoundationModel, tokenizer, checkpoint_path: str,
                 device: str = "cpu", metadata: dict | None = None):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.metadata = metadata or {}
        self._meta_channels = None
        self._collate_cache = None

    # ---------------------------------------------------------- factory

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None,
                        recording_meta: dict | None = None) -> "OPMModel":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        meta = ckpt.get("release_metadata", {})
        model = load_checkpoint(str(path))
        # rebuild tokenizer from checkpoint config + recording channel meta
        tok_cfg = ckpt.get("tokenizer_config", {})
        tokenizer = _build_tokenizer(tok_cfg, recording_meta)
        model.tokenizer = tokenizer
        return cls(model, tokenizer, str(path), device, meta)

    # ---------------------------------------------------------- encode

    def _window_samples(self, recording_dir: str | Path, meg_only=True):
        """Adapt iter_windows output to tokenizer sample dicts."""
        meta, _, channels = load_run(recording_dir)
        keep = [i for i, c in enumerate(channels)
                if (not meg_only) or c.get("type") in {"mag", "grad", "ref_meg"}]
        chans = [channels[i] for i in keep]
        for wi, sig, _ in iter_windows(recording_dir, meg_only):
            sample = sample_from_meta(sig, chans, window_idx=wi)
            yield wi, encode_sample(sample, self.tokenizer)

    def encode(self, recording_dir: str | Path, batch_size: int = 8,
               meg_only: bool = True) -> EmbeddingOutputs:
        """Encode all windows of a preprocessed run -> EmbeddingOutputs."""
        samples = []
        window_ids = []
        for wi, s in self._window_samples(recording_dir, meg_only):
            samples.append(s)
            window_ids.append(wi)
        return self.encode_batch(samples, window_ids=window_ids,
                                 batch_size=batch_size)

    @torch.no_grad()
    def encode_batch(self, samples: list[dict], window_ids: list[int] | None = None,
                     batch_size: int = 8) -> EmbeddingOutputs:
        """Encode a list of window samples (from sample_from_meta + signals)."""
        window_ids = window_ids or list(range(len(samples)))
        tok_chunks, mask_chunks, enc_chunks = [], [], []
        C = None
        for i in range(0, len(samples), batch_size):
            chunk = samples[i:i + batch_size]
            C = chunk[0]["signals"].shape[0]
            chunk = [encode_sample(c, self.tokenizer)
                     if isinstance(c.get("channel_types"), list) else c
                     for c in chunk]
            batch = collate(chunk)
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            tokens, tmask = self.tokenizer(batch)
            enc = self.model.encode_tokens(tokens, tmask)
            tok_chunks.append(tokens.cpu())
            mask_chunks.append(tmask.cpu())
            enc_chunks.append(enc.cpu())
        tokens = torch.cat(tok_chunks)      # (W,N,d)
        tmask = torch.cat(mask_chunks)      # (W,N)
        enc = torch.cat(enc_chunks)         # (W,N,d)
        return _pool_outputs(enc, tokens, tmask, window_ids, C,
                             pooled=False)

    def get_embeddings(self, recording_dir: str | Path, **kw) -> EmbeddingOutputs:
        """Alias for encode() — returns all pooling levels."""
        return self.encode(recording_dir, **kw)

    def get_model_info(self) -> ModelInfo:
        meta = self.metadata
        return ModelInfo(
            family=meta.get("model_family", "opm-foundation"),
            size=meta.get("model_size", self.model.config.preset),
            architecture_version=meta.get("architecture_version", "0.1.0"),
            objective=meta.get("training_objective", "unknown"),
            checkpoint=self.checkpoint_path,
            n_params=sum(p.numel() for p in self.model.parameters()),
            device=self.device,
            supported_modalities=["opm_meg"],
            requires={"input": "preprocessed Zarr run (meta.json+signals.zarr)",
                      "deps": ["torch", "numpy", "zarr"]})


def _pool_outputs(enc, tokens, tmask, window_ids, C, pooled=False):
    """enc (W,N,d); token order is sensor-major (C*P per window)."""
    W, N, d = enc.shape
    P = N // C
    enc_r = enc.view(W, C, P, d)
    m = tmask.view(W, C, P)
    # per_sensor: mean over patches per channel
    per_sensor = _masked_mean(enc_r, m.unsqueeze(-1), dim=2).squeeze(2)  # (W,C,d)
    # per_window: mean over all valid tokens
    per_window = _masked_mean(enc_r.reshape(W, N, d),
                              tmask.unsqueeze(-1), dim=1).squeeze(1)  # (W,d)
    pool = per_window.mean(0) if pooled else None
    return EmbeddingOutputs(
        per_token=enc.reshape(W * N, d),
        per_window=per_window,
        per_sensor=per_sensor,
        pooled=pool,
        token_mask=tmask,
        windows=list(window_ids))


def _masked_mean(x, mask, dim):
    m = mask.to(x.dtype)
    denom = m.sum(dim=dim, keepdim=True).clamp(min=1)
    return (x * m).sum(dim=dim, keepdim=True) / denom


def _build_tokenizer(tok_cfg: dict, recording_meta: dict | None):
    """Reconstruct tokenizer from checkpoint config. Channel vocabs are
    rebuilt from the recording's meta.json channel types when available."""
    d_model = tok_cfg.get("d_model") or 128
    patch = tok_cfg.get("patch_samples") or 100
    # prefer vocabs serialized at checkpoint save; fall back to recording meta
    type_vocab = tok_cfg.get("type_vocab")
    axis_vocab = tok_cfg.get("axis_vocab")
    modality_vocab = tok_cfg.get("modality_vocab")
    if type_vocab is None and recording_meta:
        chans = [c for c in recording_meta.get("channels", [])
                 if c.get("type") in {"mag", "grad", "ref_meg"}]
        type_vocab = build_vocab([c.get("type", "unknown") for c in chans])
        axis_vocab = build_vocab(
            [c.get("measurement_axis") or "unknown" for c in chans])
        modality_vocab = build_vocab(["opm_meg"])
    return OPMMegTokenizer(
        patch_samples=patch, d_model=d_model,
        type_vocab=type_vocab or {"unknown": 0},
        axis_vocab=axis_vocab or {"unknown": 0},
        modality_vocab=modality_vocab or {"unknown": 0})


def load_model(path: str | Path, device: str | None = None,
               recording_meta: dict | None = None) -> OPMModel:
    return OPMModel.from_checkpoint(path, device, recording_meta)


def load_processor(tokenizer_config: dict | None = None,
                   recording_meta: dict | None = None) -> OPMMegTokenizer:
    """Standalone processor for users who manage the model themselves."""
    cfg = tokenizer_config or {}
    return _build_tokenizer(cfg, recording_meta)
