"""Temporal patchification and temporal position embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def patchify(signals: torch.Tensor, patch_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, C, T) -> patches (B, C, P, S) + valid mask (B, C, P).

    Patches fully inside T are valid; a trailing partial patch is dropped
    (recording length must be >= patch_samples).
    """
    B, C, T = signals.shape
    P = T // patch_samples
    if P == 0:
        raise ValueError(f"T={T} shorter than patch_samples={patch_samples}")
    x = signals[:, :, : P * patch_samples]
    patches = x.unfold(-1, patch_samples, patch_samples)  # (B,C,P,S)
    return patches, torch.ones(B, C, P, dtype=torch.bool)


class PatchProject(nn.Module):
    """Linear projection of one patch (S samples) -> d_model."""

    def __init__(self, patch_samples: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(patch_samples, d_model)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        # (B,C,P,S) -> (B,C,P,d)
        return self.proj(patches)


class TemporalPositionEmbed(nn.Module):
    """Learned temporal position embedding over patches, with sinusoidal
    fallback initialisation. ``max_patches`` is a soft cap; longer
    recordings interpolate is NOT done — beyond-cap raises."""

    def __init__(self, d_model: int, max_patches: int = 4096):
        super().__init__()
        self.max_patches = max_patches
        self.embed = nn.Embedding(max_patches, d_model)
        # sinusoidal init (standard transformer PE)
        pos = torch.arange(max_patches).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_patches, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        with torch.no_grad():
            self.embed.weight.copy_(pe)

    def forward(self, n_patches: int) -> torch.Tensor:
        if n_patches > self.max_patches:
            raise ValueError(f"n_patches={n_patches} exceeds max_patches={self.max_patches}")
        return self.embed.weight[:n_patches]  # (P, d)
