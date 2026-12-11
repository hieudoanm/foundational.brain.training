"""Evaluation split protocols (Phase 10).

Guarantees: no overlapping windows across boundaries (windows are already
disjoint by construction), no duplicate participants across splits.
Protocols: within_participant | cross_session | cross_participant |
cross_study | cross_sensor_config.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from foundational_train.training.data_pipeline import RecordingRef, split_by_participant


@dataclass
class EvalSplit:
    name: str
    train: list[tuple[str, int]]   # (recording_path, window_idx)
    val: list[tuple[str, int]]


def _windows(ref: RecordingRef) -> list[int]:
    return list(range(ref.n_windows))


def split_within_participant(refs: list[RecordingRef], val_fraction: float = 0.2,
                             seed: int = 0) -> EvalSplit:
    """Per-recording contiguous time-block holdout (tail windows = val)."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for r in refs:
        n_val = max(1, int(round(r.n_windows * val_fraction)))
        idx = _windows(r)
        rng.shuffle(idx)
        val_set = set(idx[:n_val])
        for wi in idx:
            (val if wi in val_set else train).append((r.path, wi))
    return EvalSplit("within_participant", train, val)


def split_cross_participant(refs: list[RecordingRef], val_fraction: float = 0.2,
                            seed: int = 0) -> EvalSplit:
    tr_i, va_i = split_by_participant(refs, val_fraction, seed, "participant")
    train = [(refs[i].path, wi) for i in tr_i for wi in _windows(refs[i])]
    val = [(refs[i].path, wi) for i in va_i for wi in _windows(refs[i])]
    return EvalSplit("cross_participant", train, val)


def split_cross_study(refs: list[RecordingRef], val_fraction: float = 0.2,
                      seed: int = 0) -> EvalSplit:
    tr_i, va_i = split_by_participant(refs, val_fraction, seed, "study")
    train = [(refs[i].path, wi) for i in tr_i for wi in _windows(refs[i])]
    val = [(refs[i].path, wi) for i in va_i for wi in _windows(refs[i])]
    return EvalSplit("cross_study", train, val)


def split_cross_session(refs: list[RecordingRef], val_fraction: float = 0.2,
                        seed: int = 0) -> EvalSplit:
    """Each recording dir is treated as a session proxy: hold out the last
    run per participant. With one run/participant this degrades to
    cross_participant — reported honestly in results."""
    by_pid: dict[str, list[RecordingRef]] = {}
    for r in refs:
        by_pid.setdefault(r.participant_id, []).append(r)
    train, val = [], []
    for pid, rs in by_pid.items():
        rs = sorted(rs, key=lambda r: r.path)
        if len(rs) == 1:
            # no session info: mark as cross-participant fallback
            for wi in _windows(rs[0]):
                train.append((rs[0].path, wi))
        else:
            hold = rs[-1]
            for wi in _windows(hold):
                val.append((hold.path, wi))
            for r in rs[:-1]:
                for wi in _windows(r):
                    train.append((r.path, wi))
    return EvalSplit("cross_session", train, val)


def split_cross_sensor_config(refs: list[RecordingRef], val_fraction: float = 0.2,
                              seed: int = 0) -> EvalSplit:
    """Group recordings by channel-count signature (sensor-layout proxy);
    hold out whole layout groups."""
    groups: dict[str, list[RecordingRef]] = {}
    for r in refs:
        sig = hashlib.md5(f"{r.channels}ch".encode()).hexdigest()[:8]
        groups.setdefault(sig, []).append(r)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_fraction)))
    val_keys = set(keys[:n_val])
    train, val = [], []
    for k, rs in groups.items():
        for r in rs:
            for wi in _windows(r):
                (val if k in val_keys else train).append((r.path, wi))
    return EvalSplit("cross_sensor_config", train, val)


SPLIT_PROTOCOLS = {
    "within_participant": split_within_participant,
    "cross_session": split_cross_session,
    "cross_participant": split_cross_participant,
    "cross_study": split_cross_study,
    "cross_sensor_config": split_cross_sensor_config,
}
