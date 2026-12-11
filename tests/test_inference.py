"""Phase 12 tests: checkpoint metadata, inference API, adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from foundational_train.inference.checkpoints import (
    REQUIRED_FIELDS, build_metadata, save_release_checkpoint,
    validate_metadata)
from foundational_train.inference.api import OPMModel, load_model, load_processor
from foundational_train.models.foundation_model import FoundationModel
from foundational_set.opm_meg import OPMMegTokenizer, build_vocab
from foundational_train.adapters.universal_brain import UniversalBrainAdapter


def _tiny_model(tmp_path):
    tok = OPMMegTokenizer(patch_samples=50, d_model=32,
                          type_vocab=build_vocab(["mag", "grad", "unknown"]),
                          axis_vocab=build_vocab(["z", "unknown"]),
                          modality_vocab=build_vocab(["opm_meg"]))
    model = FoundationModel.from_preset("xtiny", token_dim=32,
                                        patch_samples=50, tokenizer=tok)
    return model, tok


def test_metadata_validation():
    meta = build_metadata(dataset_manifest={"ucl": "x"}, training_duration_s=0.0)
    missing = validate_metadata(meta)
    assert missing == []
    bad = build_metadata(training_duration_s=0.0)
    bad.pop("seed")
    assert "seed" in validate_metadata(bad)
    assert len(REQUIRED_FIELDS) == 13


def test_release_checkpoint_roundtrip(tmp_path):
    model, tok = _tiny_model(tmp_path)
    meta = build_metadata(model_size="xtiny",
                          dataset_manifest={"ucl_opm_auditory": "local"},
                          dataset_licences={"ucl_opm_auditory": "unknown"},
                          training_config={"steps": 4},
                          preprocessing_config={"notch": [50]},
                          tokenizer_config={"patch_samples": 50},
                          git_commit="test", training_duration_s=1.0,
                          seed=0, evaluation_results={"val_loss": 0.68})
    ckpt = tmp_path / "ckpt.pt"
    save_release_checkpoint(model, tok, ckpt, meta)
    assert ckpt.exists()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload["release_metadata"]["model_size"] == "xtiny"
    assert "tokenizer_config" in payload


def test_release_checkpoint_rejects_incomplete(tmp_path):
    model, tok = _tiny_model(tmp_path)
    with pytest.raises(ValueError):
        save_release_checkpoint(model, tok, tmp_path / "bad.pt",
                                {"model_family": "x"})


def _sample(C=4, T=200):
    g = torch.Generator().manual_seed(0)
    return {
        "signals": torch.randn(C, T, generator=g),
        "positions": torch.randn(C, 3, generator=g) * 0.1,
        "orientations": torch.eye(3).reshape(1, 9).expand(C, 9).clone(),
        "geom_missing": torch.zeros(C, dtype=torch.bool),
        "channel_types": torch.tensor([0, 1, 0, 1]),
        "axes": torch.zeros(C, dtype=torch.long),
        "channel_mask": torch.ones(C, dtype=torch.bool),
        "modality": 0, "n_times": T, "window_idx": 0,
    }


def test_encode_batch_outputs(tmp_path):
    model, tok = _tiny_model(tmp_path)
    # save via foundational_train.models.checkpoints format (no release metadata needed for API)
    from foundational_train.models.checkpoints import save_checkpoint
    ckpt = tmp_path / "m.pt"
    save_checkpoint(model, str(ckpt))
    # tokenizer_config won't exist -> vocabs default; rebuild matching tok
    # by writing a processor-compatible checkpoint is complex; instead test
    # encode_batch directly on the model wrapper object.
    wrapper = OPMModel(model, tok, str(ckpt), device="cpu", metadata={})
    out = wrapper.encode_batch([_sample(), _sample()], batch_size=2)
    W, N = 2, 4 * (200 // 50)
    d = model.config.encoder.dim
    assert out.per_window.shape == (W, d)
    assert out.per_sensor.shape == (W, 4, d)
    assert out.per_token.shape == (W * N, d)
    assert out.token_mask.shape == (W, N)
    info = wrapper.get_model_info()
    assert info.n_params > 0 and info.device == "cpu"


def test_load_processor():
    tok = load_processor({"patch_samples": 50, "d_model": 32},
                         recording_meta={"channels": [
                             {"type": "mag", "measurement_axis": "z"}]})
    assert tok.patch_samples == 50 and tok.d_model == 32


def test_ube_adapter_card():
    ad = UniversalBrainAdapter("/nonexistent/ckpt.pt")
    card = ad.model_card()
    assert card.input_format == "preprocessed_zarr_run"
    assert "opm_meg" in card.modalities
    req = ad.input_requirements()
    assert "meta.json" in req["format"]
