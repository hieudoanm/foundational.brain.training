"""OPM-MEG tokeniser: signals -> (sensor x patch) tokens.

One token per (channel, temporal patch). Token = sum of:
  patch projection + spatial(Fourier+MLP) + orientation + sensor-type +
  measurement-axis + temporal-position + optional modality embeddings.

Geometry may be static per channel (positions/orientations (C,...)) or
time-varying per patch (positions_t/orientations_t/geom_missing_t
(B,C,P,...)); missing geometry is an explicit flag + learned embedding,
never fabricated coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .masking import time_valid_mask
from .spatial import GeometryEmbed
from .temporal import PatchProject, TemporalPositionEmbed, patchify


def build_vocab(values: list[str]) -> dict[str, int]:
    """name -> index; index 0 reserved for 'unknown'/padding."""
    vocab = {"unknown": 0}
    for v in sorted(set(values)):
        if v and v != "unknown":
            vocab[v] = len(vocab)
    return vocab


class OPMMegTokenizer(nn.Module):
    def __init__(
        self,
        patch_samples: int = 100,
        d_model: int = 128,
        type_vocab: dict[str, int] | None = None,
        axis_vocab: dict[str, int] | None = None,
        modality_vocab: dict[str, int] | None = None,
        n_random_features: int = 64,
        fourier_sigma: float = 10.0,
        max_patches: int = 4096,
    ):
        super().__init__()
        self.patch_samples = patch_samples
        self.d_model = d_model
        self.type_vocab = type_vocab or {"unknown": 0}
        self.axis_vocab = axis_vocab or {"unknown": 0}
        self.modality_vocab = modality_vocab or {"unknown": 0}

        self.patch_proj = PatchProject(patch_samples, d_model)
        self.geometry = GeometryEmbed(d_model, n_random_features, fourier_sigma)
        self.type_embed = nn.Embedding(len(self.type_vocab), d_model)
        self.axis_embed = nn.Embedding(len(self.axis_vocab), d_model)
        self.modality_embed = nn.Embedding(len(self.modality_vocab), d_model)
        self.temporal_pos = TemporalPositionEmbed(d_model, max_patches)
        self.norm = nn.LayerNorm(d_model)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    # ------------------------------------------------------------- forward

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """batch (from masking.collate, optionally + *_t geometry keys).

        Returns (tokens (B, C*P, d), token_mask (B, C*P) bool — True=valid).
        """
        signals = batch["signals"]
        B, C, T = signals.shape
        patches, _ = patchify(signals, self.patch_samples)  # (B,C,P,S)
        P = patches.shape[2]
        if P > self.temporal_pos.max_patches:
            raise ValueError(f"P={P} exceeds max_patches")

        # --- per-patch signal projection ---
        tok = self.patch_proj(patches)  # (B,C,P,d)

        # --- geometry: per-patch if *_t keys present else static broadcast ---
        if "positions_t" in batch:
            pos, ori, miss = batch["positions_t"], batch["orientations_t"], batch.get("geom_missing_t")
            if miss is None:
                miss = ~torch.isfinite(pos).all(dim=-1)
            geom = self.geometry(pos, ori, miss)  # (B,C,P,d)
        else:
            pos = batch["positions"].unsqueeze(2)          # (B,C,1,3)
            ori = batch["orientations"].unsqueeze(2)      # (B,C,1,9)
            miss = batch["geom_missing"].unsqueeze(2)     # (B,C,1)
            geom = self.geometry(pos.expand(B, C, P, 3),
                                 ori.expand(B, C, P, 9),
                                 miss.expand(B, C, P))
        tok = tok + geom

        # --- categorical embeddings (broadcast over patches) ---
        tok = tok + self.type_embed(batch["channel_types"]).unsqueeze(2)
        tok = tok + self.axis_embed(batch["axes"]).unsqueeze(2)
        tok = tok + self.modality_embed(batch["modality"]).view(B, 1, 1, -1)
        tok = tok + self.temporal_pos(P).view(1, 1, P, -1)

        tok = self.norm(tok)

        # --- flatten (sensor-major, then time) + validity mask ---
        chan_ok = batch["channel_mask"].unsqueeze(2)              # (B,C,1)
        T_p = (T // self.patch_samples) * self.patch_samples      # truncated len
        time_ok = time_valid_mask(batch["n_times"], T)[:, :T_p]   # (B,T_p)
        patch_ok = time_ok.view(B, 1, T_p // self.patch_samples, self.patch_samples).all(-1)
        token_mask = (chan_ok & patch_ok).reshape(B, -1)
        tokens = tok.reshape(B, C * P, -1)
        # zero out padded tokens so they carry no signal downstream
        tokens = tokens * token_mask.unsqueeze(-1).to(tokens.dtype)
        return tokens, token_mask


# ------------------------------------------------------------- data bridge

def sample_from_meta(
    signals: torch.Tensor,          # (C, T) one window
    meta_channels: list[dict],      # preprocessing meta['channels'] entries
    window_s: float | None = None,
    modality: int = 0,
    window_idx: int = -1,
) -> dict:
    """Build a collate-ready sample dict from preprocessing meta channels.

    Positions/orientations come from each channel's ``loc`` (head frame);
    NaN -> missing geometry. ``channel_types``/``axes`` are vocab *names* —
    they must be encoded with the tokenizer's vocabs before collation
    (see ``encode_sample``).
    """
    C = signals.shape[0]
    positions = torch.full((C, 3), float("nan"))
    orientations = torch.zeros(C, 9)
    geom_missing = torch.ones(C, dtype=torch.bool)
    types, axes = [], []
    for i, c in enumerate(meta_channels):
        loc = c.get("loc")
        if loc and len(loc) >= 12:
            positions[i] = torch.tensor(loc[:3], dtype=torch.float)
            orientations[i] = torch.tensor(loc[3:12], dtype=torch.float)
            geom_missing[i] = False
        types.append(c.get("type") or "unknown")
        axes.append(c.get("measurement_axis") or "unknown")
    return {
        "signals": signals.float(),
        "positions": positions,
        "orientations": orientations,
        "geom_missing": geom_missing,
        "channel_types": types,   # names; encode before collate
        "axes": axes,             # names
        "channel_mask": torch.ones(C, dtype=torch.bool),
        "modality": modality,
        "n_times": signals.shape[1],
        "window_idx": window_idx,
    }


def encode_sample(sample: dict, tokenizer: "OPMMegTokenizer") -> dict:
    """Replace type/axis name lists with vocab id tensors."""
    out = dict(sample)
    out["channel_types"] = torch.tensor(
        [tokenizer.type_vocab.get(t, 0) for t in sample["channel_types"]], dtype=torch.long)
    out["axes"] = torch.tensor(
        [tokenizer.axis_vocab.get(a, 0) for a in sample["axes"]], dtype=torch.long)
    return out
