"""Stimulus runtime: feature series IO + patch target lookup."""

from __future__ import annotations

import numpy as np
import pytest

from foundational_train.stimuli.runtime import (
    feature_path_for, load_feature_series, patch_targets, save_feature_series)


def test_series_roundtrip(tmp_path):
    times = np.array([0.0, 0.2, 0.4, 0.6])
    feats = np.random.randn(4, 8).astype(np.float32)
    p = save_feature_series(tmp_path / "run" / "stimulus_features.npz",
                            times, feats)
    t2, f2 = load_feature_series(p)
    np.testing.assert_allclose(t2, times)
    np.testing.assert_allclose(f2, feats)


def test_load_or_extract_meta_fps(tmp_path):
    """load_or_extract cache format (features + meta.fps) is readable."""
    import json
    feats = np.random.randn(10, 4).astype(np.float32)
    p = tmp_path / "c.npz"
    np.savez_compressed(p, features=feats,
                        meta=json.dumps({"fps": 5.0}))
    t, f = load_feature_series(p)
    np.testing.assert_allclose(t, np.arange(10) / 5.0)


def test_patch_targets_lookup():
    times = np.arange(0, 10, 0.5)          # 5 fps over 10 s
    feats = np.stack([np.full(4, float(i)) for i in range(len(times))])
    # neural patches at 1.0, 1.25 s; delay 0.1 -> stim 0.9, 1.15
    neural = np.array([1.0, 1.25])
    t, valid = patch_targets(times, feats, neural, delay_s=0.1)
    assert valid.all()
    # nearest feature to 0.9 is idx 1 (t=0.5? no: times[1]=0.5,times[2]=1.0)
    # stim_t = 0.9 -> nearest is times[2]=1.0 -> feature value 2.0
    np.testing.assert_allclose(t[:, 0], [2.0, 2.0])


def test_patch_targets_out_of_range_masked():
    times = np.array([0.0, 0.5, 1.0])
    feats = np.ones((3, 4), np.float32)
    neural = np.array([-1.0, 0.5, 99.0])
    t, valid = patch_targets(times, feats, neural)
    assert valid.tolist() == [False, True, False]


def test_patch_targets_empty():
    times = np.array([], dtype=np.float64)
    feats = np.zeros((0, 4), np.float32)
    t, valid = patch_targets(times, feats, np.array([1.0]))
    assert t.shape == (1, 4) and not valid.any()


def test_feature_path_for(tmp_path):
    run = tmp_path / "run-001"
    run.mkdir()
    assert feature_path_for(run) is None
    (run / "stimulus_features.npz").write_bytes(b"x")
    assert feature_path_for(run) == run / "stimulus_features.npz"
    ext = tmp_path / "elsewhere.npz"
    ext.write_bytes(b"x")
    assert feature_path_for(run, str(ext)) == ext
    # explicit missing -> None (no silent fallback)
    assert feature_path_for(run, str(tmp_path / "nope.npz")) is None


def test_match_video_entities(tmp_path):
    from foundational_train.stimuli.run_features import match_video
    vids = [tmp_path / "sub-001_ses-001_task-hokeycokey_run-001.mp4",
            tmp_path / "sub-001_ses-001_task-hokeycokey_run-002.mp4",
            tmp_path / "sub-002_ses-001_task-motor_run-001.mp4"]
    v, s = match_video("sub-001_ses-001_task-hokeycokey_run-001", vids)
    assert v.name.endswith("run-001.mp4") and s == 4
    v, s = match_video("sub-003_ses-001_task-hokeycokey_run-001", vids)
    assert v is None
