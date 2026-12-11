"""Standalone inference API for the OPM foundation model (Phase 12).

Deps: torch, numpy, zarr. mne optional (only for raw .fif ingest).
Training deps (mne-full pipeline, datasets, objectives) are NOT required.
"""

from .api import OPMModel, ModelInfo, EmbeddingOutputs, load_model, load_processor

__all__ = ["OPMModel", "ModelInfo", "EmbeddingOutputs", "load_model", "load_processor"]
