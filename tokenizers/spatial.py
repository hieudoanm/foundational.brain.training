"""Spatial embeddings: continuous coordinates, orientations, missing geometry.

Positions are embedded with random Fourier features -> MLP so the model sees
continuous coordinates, not channel indices (sensor location is distinguished
from sensor identity, which lives in type/axis embeddings).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """Random Fourier feature map: x (…, in_dim) -> (…, 2*in_dim*n_random).

    gamma(x) = sqrt(2/D) * cos(W x + b), W ~ N(0, sigma^2), b ~ U(0, 2pi).
    """

    def __init__(self, in_dim: int, n_random: int = 64, sigma: float = 10.0):
        super().__init__()
        self.register_buffer("W", torch.randn(in_dim, n_random) * sigma)
        self.register_buffer("b", torch.rand(in_dim, n_random) * 2 * math.pi)
        self.scale = math.sqrt(2.0 / (in_dim * n_random))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., in_dim) -> (..., in_dim*n_random)
        proj = x.unsqueeze(-1) * self.W + self.b  # (..., in_dim, n_random)
        return (self.scale * torch.cos(proj)).flatten(-2)


class CoordEmbed(nn.Module):
    """position(3) [+ optional frame one-hot not needed] -> d_model."""

    def __init__(self, d_model: int, n_random: int = 64, sigma: float = 10.0):
        super().__init__()
        self.fourier = FourierFeatures(3, n_random, sigma)
        self.mlp = nn.Sequential(
            nn.Linear(3 * n_random, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.fourier(pos))


class OrientationEmbed(nn.Module):
    """orientation flattened 3x3=9 -> d_model."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(9, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, orient: torch.Tensor) -> torch.Tensor:
        # accepts (..., 3, 3) or already-flattened (..., 9)
        if orient.dim() >= 2 and orient.shape[-2] == 3 and orient.shape[-1] == 3:
            orient = orient.flatten(-2)
        return self.mlp(orient.reshape(*orient.shape[:-1], 9))


class GeometryEmbed(nn.Module):
    """Combines position + orientation + missing flag -> d_model.

    Missing geometry is explicit: NaN positions are zeroed and a learned
    ``missing`` embedding is added — never replaced by fabricated coords.
    """

    def __init__(self, d_model: int, n_random: int = 64, sigma: float = 10.0):
        super().__init__()
        self.coord = CoordEmbed(d_model, n_random, sigma)
        self.orient = OrientationEmbed(d_model)
        self.missing = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.missing, std=0.02)

    def forward(
        self,
        pos: torch.Tensor,      # (..., 3) may contain NaN
        orient: torch.Tensor,   # (..., 3, 3) or (..., 9)
        missing: torch.Tensor,  # (...,) bool — explicit missing-geometry flag
    ) -> torch.Tensor:
        valid = torch.isfinite(pos).all(dim=-1)
        pos_safe = torch.nan_to_num(pos, nan=0.0)
        orient_safe = torch.nan_to_num(orient.reshape(*orient.shape[:-1], -1), nan=0.0)
        out = self.coord(pos_safe) + self.orient(orient_safe)
        miss = missing | (~valid)
        out = out + miss.unsqueeze(-1).to(out.dtype) * self.missing
        return out
