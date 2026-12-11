"""Structural MRI "tokenizer" (Phase 11).

Structural MRI is anatomical information, NOT a time series — it must not
be forced into channel×patch signal tokens. This module produces REGION
TOKENS: one token per atlas region / voxel cluster carrying (a) a learned
region/anatomy embedding and (b) geometry from an atlas centroid or
vertex coordinate. Downstream use: anatomical prior fused with neural
embeddings (cross-modal training, docs/CROSS_MODAL_TRAINING.md), or an
independent anatomy encoder whose output conditions the neural encoder.

This is intentionally minimal: real anatomical feature extraction
(FreeSurfer/FastSurfer/destripe outputs) is dataset-dependent and marked
``status: scaffold`` until a dataset with structural MRI is ingested.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .spatial import GeometryEmbed


class AnatomyTokenizer(nn.Module):
    """Region features -> tokens. Input per region: feature vector
    (e.g. volume, thickness, intensity stats) + position + region id."""

    def __init__(self, feature_dim: int, d_model: int = 128,
                 n_regions: int = 68, n_random: int = 64):
        super().__init__()
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.geometry = GeometryEmbed(d_model, n_random)
        self.region_embed = nn.Embedding(n_regions, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, features: torch.Tensor, positions: torch.Tensor,
                orientations: torch.Tensor, region_ids: torch.Tensor,
                geom_missing: torch.Tensor | None = None) -> torch.Tensor:
        """features (B,R,F), positions (B,R,3), orientations (B,R,9),
        region_ids (B,R) long, geom_missing (B,R) bool.
        Returns tokens (B,R,d)."""
        tok = self.feature_proj(features)
        if geom_missing is None:
            geom_missing = ~torch.isfinite(positions).all(dim=-1)
        tok = tok + self.geometry(positions, orientations, geom_missing)
        tok = tok + self.region_embed(region_ids)
        return self.norm(tok)


def validate_anatomy_regions(regions: list[dict]) -> list[str]:
    problems = []
    for i, r in enumerate(regions):
        if r.get("region_id") is None:
            problems.append(f"region{i}: missing region_id")
        if r.get("features") is None and r.get("features_ref") is None:
            problems.append(f"region{i}: missing feature vector")
        if r.get("position") is None and r.get("centroid") is None:
            problems.append(f"region{i}: missing position/centroid")
    return problems
