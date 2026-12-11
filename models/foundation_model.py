"""Foundation model: modality tokenizer -> shared encoder -> decoder.

Modality interface = any nn.Module with forward(batch)->(tokens,token_mask)
plus vocab metadata. Only OPMMegTokenizer is wired; future modalities plug
in without touching encoder internals.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .configuration import ModelConfig, get_config
from .decoder import BrainDecoder
from .encoder import BrainEncoder


class FoundationModel(nn.Module):
    def __init__(self, config: ModelConfig, tokenizer: nn.Module | None = None):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        e = config.encoder
        self.encoder = BrainEncoder(config.token_dim, **config.encoder_kwargs())
        d = config.decoder
        self.decoder = BrainDecoder(
            enc_dim=e.dim, dec_dim=d.dim, patch_samples=config.patch_samples,
            depth=d.depth, heads=d.heads, mlp_ratio=d.mlp_ratio, dropout=d.dropout)

    def encode_tokens(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens, src_key_padding_mask=~token_mask)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor,
                masked_positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(recon (B,N,S), encoder_out (B,N,enc_dim))."""
        enc = self.encode_tokens(tokens, token_mask)
        return self.decoder(enc, masked_positions, token_mask), enc

    def encoder_state_dict(self) -> dict:
        return {"encoder": self.encoder.state_dict(),
                "config": {"preset": self.config.preset,
                           "token_dim": self.config.token_dim,
                           "patch_samples": self.config.patch_samples,
                           "encoder": {k: getattr(self.config.encoder, k)
                                       for k in ("dim", "depth", "heads")}}}

    @classmethod
    def from_encoder_checkpoint(cls, ckpt: dict, tokenizer=None) -> "FoundationModel":
        cfg = ckpt["config"]
        config = get_config(cfg["preset"], cfg["token_dim"], cfg["patch_samples"])
        model = cls(config, tokenizer)
        model.encoder.load_state_dict(ckpt["encoder"])
        return model

    @classmethod
    def from_preset(cls, preset: str = "tiny", token_dim: int = 128,
                    patch_samples: int = 100, tokenizer=None) -> "FoundationModel":
        return cls(get_config(preset, token_dim, patch_samples), tokenizer)
