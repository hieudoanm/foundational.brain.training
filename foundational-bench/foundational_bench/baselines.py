"""Baseline feature extractors (Phase 10).

Each baseline maps a recording window -> feature vector. Classical
features are hand-crafted; model-based baselines load checkpoints via the
inference API (Phase 12). Missing checkpoints are reported, never faked.
"""

from __future__ import annotations

import numpy as np


def classical_features(signals: np.ndarray) -> np.ndarray:
    """Per-channel summary stats -> flat vector.

    signals: (C, T) single window. Features per channel: mean, std, ptp,
    band powers (delta/theta/alpha/beta/gamma via rfft), line-noise ratio.
    """
    x = np.asarray(signals, dtype=np.float64)
    C, T = x.shape
    feats = []
    fs = 200.0  # shortcut: fixed to preprocessing sfreq; pass fs for others
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(x, axis=1)) ** 2
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 80)]
    for c in range(C):
        row = [x[c].mean(), x[c].std(), x[c].max() - x[c].min()]
        for lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            row.append(float(psd[c, m].mean()) if m.any() else 0.0)
        feats.append(row)
    return np.asarray(feats).reshape(-1)


def classical_features_multi(windows: list[np.ndarray], fs: float = 200.0
                             ) -> np.ndarray:
    """Vectorised wrapper: (N,C,T) -> (N, F)."""
    return np.stack([_cf(w, fs) for w in windows])


def _cf(x, fs):
    x = np.asarray(x, dtype=np.float64)
    C, T = x.shape
    feats = []
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(x, axis=1)) ** 2
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 80)]
    for c in range(C):
        row = [x[c].mean(), x[c].std(), x[c].max() - x[c].min()]
        for lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            row.append(float(psd[c, m].mean()) if m.any() else 0.0)
        feats.append(row)
    return np.asarray(feats).reshape(-1)


BASELINES = {
    "classical_psd_stats": "foundational_bench.baselines:classical_features_multi",
    "random_init_transformer": "foundational_train.models.foundation_model:from_preset(random init)",
    "supervised_transformer": "requires task labels; see probes.train_linear_probe",
    "ssl_opm_encoder": "inference API (Phase 12) — checkpoint required",
    "ssl_opm_stimulus": "Phase 08 objective; blocked on stimulus media",
    "meta_ub_meg_encoder": "not installed; upstream weights not redistributable",
}
