"""Model configuration + presets verified against upstream
universal-brain/configs/model_sizes.yaml (commit audited in Phase 01).

Encoder dims/depth/heads and decoder dims/depth/heads match upstream;
parameter counts are reported, not claimed equal (our tokeniser/patch
geometry differs from upstream's ConvStackPatchCnn).
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class EncoderConfig:
    dim: int = 192
    depth: int = 12
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    norm_first: bool = True


@dataclasses.dataclass
class DecoderConfig:
    dim: int = 96
    depth: int = 4
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0


@dataclasses.dataclass
class ModelConfig:
    preset: str = "tiny"
    token_dim: int = 128          # tokenizer output dim (input proj source)
    patch_samples: int = 100      # samples per temporal patch (decoder head)
    encoder: EncoderConfig = dataclasses.field(default_factory=EncoderConfig)
    decoder: DecoderConfig = dataclasses.field(default_factory=DecoderConfig)
    # upstream reference LRs (AdamW, OneCycle peak) per preset
    lr: float = 8.0e-4

    def encoder_kwargs(self) -> dict:
        e = self.encoder
        return dict(d_model=e.dim, nhead=e.heads, num_layers=e.depth,
                    dim_feedforward=int(e.dim * e.mlp_ratio), dropout=e.dropout,
                    activation="gelu", batch_first=True, norm_first=e.norm_first)


#: Verified against /tmp/ub/universal_brain/configs/model_sizes.yaml
PRESETS: dict[str, dict] = {
    "xtiny": dict(enc=(128, 6, 2), dec=(64, 4, 2), lr=1.2e-3),
    "tiny":  dict(enc=(192, 12, 3), dec=(96, 4, 3), lr=8.0e-4),
    "small": dict(enc=(384, 12, 6), dec=(192, 4, 6), lr=4.0e-4),
    "base":  dict(enc=(768, 12, 12), dec=(384, 4, 12), lr=2.0e-4),
    "large": dict(enc=(1024, 24, 16), dec=(512, 4, 16), lr=1.5e-4),
}


def get_config(preset: str = "tiny", token_dim: int = 128,
               patch_samples: int = 100) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose {sorted(PRESETS)}")
    p = PRESETS[preset]
    (ed, el, eh), (dd, dl, dh) = p["enc"], p["dec"]
    return ModelConfig(
        preset=preset, token_dim=token_dim, patch_samples=patch_samples, lr=p["lr"],
        encoder=EncoderConfig(dim=ed, depth=el, heads=eh),
        decoder=DecoderConfig(dim=dd, depth=dl, heads=dh),
    )
