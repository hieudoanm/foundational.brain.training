"""Reconstruction decoder — kept separate from the reusable encoder.

MAE-style: visible tokens come from the encoder (enc_dim); masked positions
get a learned mask token; a small transformer runs at dec_dim (which may
differ from enc_dim, matching upstream presets) and a linear head maps to
per-patch signal values.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BrainDecoder(nn.Module):
    def __init__(self, enc_dim: int, dec_dim: int, patch_samples: int,
                 depth: int = 4, heads: int = 3, mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dec_dim, nhead=heads, dim_feedforward=int(dec_dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.head = nn.Linear(dec_dim, patch_samples)
        self.norm = nn.LayerNorm(dec_dim)

    def forward(self, encoder_out: torch.Tensor, mask_token_positions: torch.Tensor,
                token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """encoder_out (B,N,enc_dim); mask_token_positions (B,N) bool True=masked.
        Returns reconstruction (B,N,patch_samples)."""
        x = self.in_proj(encoder_out)
        x = torch.where(mask_token_positions.unsqueeze(-1),
                        self.mask_token.expand_as(x), x)
        pad = None if token_mask is None else ~token_mask
        x = self.decoder(x, src_key_padding_mask=pad)
        return self.head(self.norm(x))
