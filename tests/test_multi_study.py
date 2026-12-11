"""Phase 09 tests: registry, leakage-safe splits, weighted sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from foundational_train.training.data_pipeline import (
    leakage_check, load_recordings, participant_registry, split_by_participant)
from foundational_train.training.sampling import WeightedWindowSampler
from foundational_train.training.distributed import shard, all_reduce_mean, init_distributed


def _mk_rec(tmp_path: Path, name: str, pid: str, study: str,
            n_win: int = 4) -> Path:
    d = tmp_path / name / "run-001"
    d.mkdir(parents=True)
    meta = {
        "study_id": study, "participant_id": pid,
        "duration_s": n_win * 8.0,
        "windows": {"n_windows": n_win, "samples_per_window": 1600,
                    "window_s": 8.0},
        "channels": [{"type": "mag"}] * 10,
    }
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "recording.json").write_text(json.dumps({"participant_id": pid}))
    return d


def test_registry_and_split_no_leak(tmp_path):
    dirs = [_mk_rec(tmp_path, f"s{i}", f"p{i}", f"study{i}") for i in range(6)]
    refs = load_recordings(dirs)
    reg = participant_registry(refs)
    assert len(reg) == 6
    tr, va = split_by_participant(refs, val_fraction=0.34, seed=0)
    train_pids = {refs[i].participant_id for i in tr}
    val_pids = {refs[i].participant_id for i in va}
    assert not leakage_check(refs, train_pids, val_pids)
    assert train_pids.isdisjoint(val_pids)


def test_split_by_study(tmp_path):
    # two studies, 2 participants each
    dirs = []
    for s in ("A", "B"):
        for p in ("p1", "p2"):
            dirs.append(_mk_rec(tmp_path, f"{s}{p}", f"{s}-{p}", s))
    refs = load_recordings(dirs)
    tr, va = split_by_participant(refs, val_fraction=0.5, seed=1, mode="study")
    assert {refs[i].study_id for i in va} != {refs[i].study_id for i in tr}


def test_weighted_sampler_deterministic():
    class R:
        def __init__(s, n, w): s.n_windows, s.weight = n, w
        path, study_id, participant_id, duration_s, channels = "", "", "", 0, 0
    refs = [R(10, 1.0), R(10, 9.0)]
    s1 = WeightedWindowSampler(refs, seed=0)
    s2 = WeightedWindowSampler(refs, seed=0)
    a = [s1.sample() for _ in range(200)]
    b = [s2.sample() for _ in range(200)]
    assert a == b
    frac1 = sum(1 for ri, _ in a if ri == 0) / len(a)
    assert 0.05 < frac1 < 0.2  # weight 1 vs 9 -> ~10%


def test_shard_and_nodist():
    idx = list(range(10))
    assert shard(idx, 2, 0) == [0, 2, 4, 6, 8]
    assert shard(idx, 2, 1) == [1, 3, 5, 7, 9]
    rank, ws, _ = init_distributed()
    assert (rank, ws) == (0, 1)
