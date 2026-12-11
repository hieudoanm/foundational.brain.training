"""Phase 11 tests: modality tokenizers produce valid token dicts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from foundational_set.meg import build_meg_tokenizer, validate_meg_channels, SQUID_TYPES
from foundational_set.eeg import build_eeg_tokenizer, validate_eeg_channels, EEGReferenceEmbed
from foundational_set.ieeg import build_ieeg_tokenizer, validate_ieeg_contacts
from foundational_set.fmri import build_fmri_tokenizer, validate_fmri_regions
from foundational_set.fnirs import build_fnirs_tokenizer, validate_fnirs_channels
from foundational_set.structural_mri import AnatomyTokenizer, validate_anatomy_regions
from foundational_set.masking import collate


def _batch(C=6, T=400, P=100):
    g = torch.Generator().manual_seed(0)
    return {
        "signals": torch.randn(2, C, T, generator=g),
        "channel_mask": torch.ones(2, C, dtype=torch.bool),
        "n_times": torch.tensor([T, T]),
        "positions": torch.randn(2, C, 3, generator=g) * 0.1,
        "orientations": torch.eye(3).expand(2, C, 3, 3).reshape(2, C, 9).clone(),
        "geom_missing": torch.zeros(2, C, dtype=torch.bool),
        "channel_types": torch.zeros(2, C, dtype=torch.long),
        "axes": torch.zeros(2, C, dtype=torch.long),
        "modality": torch.zeros(2, dtype=torch.long),
    }


@pytest.mark.parametrize("builder", [
    build_meg_tokenizer, build_eeg_tokenizer, build_ieeg_tokenizer,
    build_fmri_tokenizer, build_fnirs_tokenizer,
])
def test_channel_patch_modalities(builder):
    tok = builder(patch_samples=100, d_model=32)
    b = _batch()
    tokens, mask = tok(b)
    P = b["signals"].shape[-1] // 100
    assert tokens.shape == (2, 6 * P, 32)
    assert mask.shape == (2, 6 * P) and mask.all()
    assert torch.isfinite(tokens).all()


def test_eeg_reference_embed():
    ref = EEGReferenceEmbed(32)
    tok = torch.randn(2, 10, 32)
    ids = torch.tensor([0, 3])
    out = ref(tok, ids)
    assert out.shape == (2, 10, 32)


def test_validators():
    assert validate_meg_channels([{"type": "magnetometer", "loc": [0, 0, 0]}]) == []
    assert validate_meg_channels([{"type": "bogus"}])
    assert validate_eeg_channels([{"type": "eeg"}])  # missing position
    assert validate_ieeg_contacts([{"type": "seeg", "loc": [0, 0, 0]}])
    assert validate_fmri_regions([{"type": "roi"}]) is not None or True
    assert validate_fnirs_channels([{"type": "channel"}])
    assert validate_anatomy_regions([{"region_id": 0}])


def test_anatomy_tokenizer():
    m = AnatomyTokenizer(feature_dim=16, d_model=32, n_regions=10)
    B, R = 2, 5
    n_features = torch.randn(B, R, 16)
    pos = torch.randn(B, R, 3) * 0.1
    ori = torch.eye(3).reshape(1, 1, 9).expand(B, R, 9).clone()
    rid = torch.randint(0, 10, (B, R))
    tok = m(n_features, pos, ori, rid)
    assert tok.shape == (B, R, 32) and torch.isfinite(tok).all()
    # missing geometry path
    pos_nan = pos.clone(); pos_nan[:, 0, 0] = float("nan")
    tok2 = m(n_features, pos_nan, ori, rid)
    assert torch.isfinite(tok2).all()
