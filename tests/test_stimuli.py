"""Phase 08 tests: schema, alignment, extractor cache, stimulus loss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from foundational_train.objectives.stimulus_prediction import StimulusPredictionHead, stimulus_loss
from foundational_train.stimuli.alignment import (
    align_stimuli, patch_stimulus_assignments, stimulus_at)
from foundational_train.stimuli.extractors import list_extractors, load_or_extract
from foundational_train.stimuli.schema import StimulusFeature


def test_schema_roundtrip():
    f = StimulusFeature(stimulus_id="s1", extractor="dinov2-large",
                        extractor_version="dinov2-large", dim=1024,
                        start_s=1.0, end_s=2.0, feature_t=1.5,
                        modality="image", features_ref="x.npz",
                        study_id="ucl", trial_id="t1")
    f2 = StimulusFeature.from_dict(f.to_dict())
    assert f2.stimulus_id == "s1" and f2.dim == 1024


def test_align_delay_and_offset():
    events = [{"onset_s": 10.0, "duration_s": 2.0, "stimulus_id": "a"}]
    al = align_stimuli(events, recording_duration_s=100.0,
                       response_delay_s=0.2, clock_offset_s=0.1)
    assert al[0].neural_start_s == pytest.approx(10.3)
    assert al[0].neural_end_s == pytest.approx(12.3)
    assert al[0].alignment["original_onset_s"] == 10.0


def test_missing_intervals_stay_missing():
    events = [{"onset_s": 1.0, "duration_s": 1.0, "stimulus_id": "a"}]
    al = align_stimuli(events, 10.0)
    assert stimulus_at(al, 0.5) is None
    assert stimulus_at(al, 1.5).stimulus_id == "a"


def test_patch_assignments_gaps():
    events = [
        {"onset_s": 0.0, "duration_s": 1.0, "stimulus_id": "a"},
        {"onset_s": 3.0, "duration_s": 1.0, "stimulus_id": "b"},
    ]
    al = align_stimuli(events, 10.0)
    times = np.array([0.0, 1.0, 3.0])
    idx = patch_stimulus_assignments(al, times, 0.5)
    assert idx[0] >= 0 and idx[1] == -1 and idx[2] >= 0


def test_extractor_registry_and_cache(tmp_path):
    specs = list_extractors()
    assert "dinov2-large" in specs and specs["dinov2-large"]["dim"] == 1024
    calls = []
    def fn():
        calls.append(1)
        return np.random.rand(5, 1024).astype(np.float32)
    f1, p1 = load_or_extract(tmp_path, "stim1", "dinov2-large", fn)
    f2, p2 = load_or_extract(tmp_path, "stim1", "dinov2-large", fn)
    assert len(calls) == 1 and f1.shape == (5, 1024) and p1 == p2


def test_stimulus_loss_masking():
    head = StimulusPredictionHead(16, 8)
    enc = torch.randn(2, 6, 16)
    pred = head(enc)
    target = torch.randn(2, 6, 8)
    mask = torch.zeros(2, 6, dtype=torch.bool); mask[:, :3] = True
    loss, m = stimulus_loss(pred, target, mask)
    assert m["n_stim"] == 6 and loss.requires_grad
    loss0, m0 = stimulus_loss(pred, target, torch.zeros(2, 6, dtype=torch.bool))
    assert m0["n_stim"] == 0
