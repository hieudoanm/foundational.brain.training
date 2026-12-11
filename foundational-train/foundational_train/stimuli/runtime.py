"""Stimulus targets at training time (Phase 08 wiring).

A *feature series* is an ``.npz`` with ``features`` (T, D) float32 and
either ``times`` (T,) seconds or a ``meta`` JSON carrying ``fps`` for
uniformly sampled series (video frames). ``feature_path_for`` resolves the
file for a recording: explicit config path > ``<run_dir>/stimulus_features.npz``
> single-recording ``stimulus.feature_file``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_feature_series(path: str | Path, times: np.ndarray,
                        features: np.ndarray) -> Path:
    """Write the canonical stimulus_features.npz layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path,
                        times=np.asarray(times, dtype=np.float64),
                        features=np.asarray(features, dtype=np.float32))
    return path


def load_feature_series(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """-> (times_s (T,), features (T,D) float32)."""
    z = np.load(path)
    feats = np.asarray(z["features"], dtype=np.float32)
    if "times" in z.files:
        times = np.asarray(z["times"], dtype=np.float64)
    else:
        meta = json.loads(str(z["meta"]))
        fps = float(meta["fps"])
        times = np.arange(feats.shape[0], dtype=np.float64) / fps
    order = np.argsort(times)
    return times[order], feats[order]


def feature_path_for(run_dir: str | Path,
                     explicit: str | None = None) -> Path | None:
    """Resolve a recording's feature file, or None if it has none."""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    p = Path(run_dir) / "stimulus_features.npz"
    return p if p.exists() else None


def patch_targets(times: np.ndarray, features: np.ndarray,
                  neural_times: np.ndarray,
                  delay_s: float = 0.0, offset_s: float = 0.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Stimulus feature at each neural patch midpoint.

    neural_t = stim_t + delay + offset  =>  stim_t = neural_t - delay - offset.
    Nearest feature sample wins; patches outside the series are masked out.
    Returns (targets (N,D) float32, valid (N,) bool).
    """
    stim_t = np.asarray(neural_times, dtype=np.float64) - delay_s - offset_s
    n = len(times)
    if n < 2:
        return np.zeros((len(stim_t), features.shape[-1]), np.float32), \
            np.zeros(len(stim_t), dtype=bool)
    idx = np.clip(np.searchsorted(times, stim_t), 1, n - 1)
    left = np.abs(times[idx - 1] - stim_t)
    right = np.abs(times[idx] - stim_t)
    near = np.where(left <= right, idx - 1, idx)
    valid = (stim_t >= times[0]) & (stim_t <= times[-1])
    return features[near].astype(np.float32), valid
