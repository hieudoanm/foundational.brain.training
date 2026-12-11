"""neuralbench/neuroai adapter tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from foundational_bench.neuroai import (
    INVALID_POS_VALUE, NB_CH_TYPES, OPMNeuroBenchModel, load_run_as_raw)
from foundational_train.inference.checkpoints import (
    build_metadata, save_release_checkpoint)
from foundational_train.models.foundation_model import FoundationModel
from foundational_set.opm_meg import OPMMegTokenizer, build_vocab


def _ckpt(tmp_path):
    tok = OPMMegTokenizer(patch_samples=50, d_model=32,
                          type_vocab=build_vocab(["mag", "grad", "unknown"]),
                          axis_vocab=build_vocab(["z", "unknown"]),
                          modality_vocab=build_vocab(["opm_meg"]))
    model = FoundationModel.from_preset("xtiny", token_dim=32,
                                        patch_samples=50, tokenizer=tok)
    meta = build_metadata(model_size="xtiny",
                          dataset_manifest={"test": "local"},
                          dataset_licences={"test": "unknown"},
                          training_config={"steps": 1},
                          tokenizer_config={"patch_samples": 50},
                          git_commit="t", training_duration_s=0.0, seed=0)
    path = tmp_path / "rel.pt"
    save_release_checkpoint(model, tok, path, meta)
    return path


def test_wrapper_contract(tmp_path):
    """forward(x, channel_positions, channel_types) -> (B, P, d)."""
    m = OPMNeuroBenchModel(_ckpt(tmp_path), sfreq=100.0)  # != 200 -> resample
    B, C, T = 2, 6, 1000                                # 10 s @100 Hz
    x = torch.randn(B, C, T)
    pos = torch.randn(B, C, 3) * 0.05
    pos[:, -2:] = INVALID_POS_VALUE                     # padded channels
    ct = torch.full((C,), NB_CH_TYPES.index("mag"))
    with torch.no_grad():
        out = m(x, pos, channel_types=ct)
    assert out.ndim == 3 and out.shape[0] == B
    assert out.shape[1] == int(round(T * 200.0 / 100.0)) // 50
    assert out.shape[2] == m.model.config.encoder.dim
    assert torch.isfinite(out).all()


def test_wrapper_pickles(tmp_path):
    import pickle
    m = OPMNeuroBenchModel(_ckpt(tmp_path), sfreq=200.0)
    pickle.loads(pickle.dumps(m))


def test_load_run_as_raw():
    pytest.importorskip("mne")
    pytest.importorskip("zarr")
    from pathlib import Path
    run = Path("data/ucl_opm_auditory/preprocessed/run-001")
    if not run.exists():
        pytest.skip("local UCL run not present")
    raw = load_run_as_raw(run)
    assert raw.info["nchan"] == 95
    assert raw.info["sfreq"] == 200.0
    assert np.isfinite(raw.info["chs"][0]["loc"][:3]).all()
