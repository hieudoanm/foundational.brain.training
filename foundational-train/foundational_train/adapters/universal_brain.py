"""Universal Brain Extensions adapter (Phase 12 §5).

Exposes a stable, platform-facing interface. The UBE platform calls these
methods; it never imports training code (datasets/, objectives/,
training/). The adapter delegates to foundational_train.inference.api.OPMModel.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class UBEModelCard:
    """What the platform needs to know before loading."""
    name: str
    family: str
    modalities: list[str]
    checkpoint_url_or_path: str
    min_ram_gb: float
    requires_cuda: bool
    input_format: str           # "preprocessed_zarr_run"
    output_formats: list[str]   # per_token/per_window/per_sensor/pooled
    licence: str
    version: str
    notes: str = ""


class UniversalBrainAdapter:
    """Stable interface consumed by Universal Brain Extensions."""

    SUPPORTED_MODALITIES = ["opm_meg"]  # grows as multimodal lands

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        self.checkpoint = str(checkpoint)
        self.device = device
        self._model = None

    def model_card(self) -> UBEModelCard:
        return UBEModelCard(
            name="opm-foundation-xtiny",
            family="opm-foundation",
            modalities=list(self.SUPPORTED_MODALITIES),
            checkpoint_url_or_path=self.checkpoint,
            min_ram_gb=1.0,
            requires_cuda=False,
            input_format="preprocessed_zarr_run",
            output_formats=["per_token", "per_window", "per_sensor"],
            licence="see checkpoint release_metadata / MODEL_CARD.md",
            version="0.1.0",
            notes="Embeddings are not interpretable brain maps.")

    def _ensure(self):
        if self._model is None:
            from foundational_train.inference.api import load_model
            self._model = load_model(self.checkpoint, device=self.device)
        return self._model

    def get_model_info(self):
        return self._ensure().get_model_info()

    def encode(self, recording_dir, **kw):
        return self._ensure().encode(recording_dir, **kw)

    def encode_batch(self, samples, **kw):
        return self._ensure().encode_batch(samples, **kw)

    def get_embeddings(self, recording_dir, **kw):
        return self._ensure().get_embeddings(recording_dir, **kw)

    @staticmethod
    def input_requirements() -> dict:
        return {
            "format": "directory with meta.json + signals.zarr "
                      "(produced by `python -m preprocessing`)",
            "channels": "mag/grad/ref_meg types; positions via channel loc",
            "sampling": "any sfreq; patch_samples fixed at checkpoint",
        }

    @staticmethod
    def device_requirements() -> dict:
        return {"cpu": "supported (xtiny/tiny)", "cuda": "supported",
                "mps": "supported via torch device passthrough"}
