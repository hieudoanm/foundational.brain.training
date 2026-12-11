"""Checkpoint save/load for FoundationModel."""

from __future__ import annotations

import torch

from .foundation_model import FoundationModel


def save_checkpoint(model: FoundationModel, path: str, extra: dict | None = None) -> None:
    payload = {
        "model": model.state_dict(),
        "encoder": model.encoder_state_dict(),
        "config": {
            "preset": model.config.preset,
            "token_dim": model.config.token_dim,
            "patch_samples": model.config.patch_samples,
            "encoder": {k: getattr(model.config.encoder, k)
                        for k in ("dim", "depth", "heads", "mlp_ratio", "dropout")},
            "decoder": {k: getattr(model.config.decoder, k)
                        for k in ("dim", "depth", "heads", "mlp_ratio", "dropout")},
        },
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, tokenizer=None) -> FoundationModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    from .configuration import ModelConfig, EncoderConfig, DecoderConfig
    c = ckpt["config"]
    config = ModelConfig(
        preset=c["preset"], token_dim=c["token_dim"], patch_samples=c["patch_samples"],
        lr=0.0,
        encoder=EncoderConfig(**{k: c["encoder"][k] for k in ("dim", "depth", "heads", "mlp_ratio", "dropout")}),
        decoder=DecoderConfig(**{k: c["decoder"][k] for k in ("dim", "depth", "heads", "mlp_ratio", "dropout")}),
    )
    model = FoundationModel(config, tokenizer)
    model.load_state_dict(ckpt["model"])
    return model
