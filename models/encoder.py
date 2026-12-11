"""Shared Transformer encoder.

Takes token embeddings (B, N, token_dim) from any modality tokenizer,
projects to encoder dim, runs a pre-norm Transformer encoder, returns
contextualised embeddings (B, N, dim). Modality-agnostic by construction.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BrainEncoder(nn.Module):
    def __init__(self, token_dim: int, **encoder_kwargs):
        super().__init__()
        d_model = encoder_kwargs["d_model"]
        depth = encoder_kwargs.pop("num_layers", 12)
        self.input_proj = nn.Linear(token_dim, d_model) if token_dim != d_model else nn.Identity()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**encoder_kwargs), num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tokens: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None,
                attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """tokens (B,N,token_dim); padding_mask (B,N) True=PAD -> ignored.
        Returns (B,N,d_model)."""
        x = self.input_proj(tokens)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask,
                         mask=attn_mask)
        return self.norm(x)

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)
