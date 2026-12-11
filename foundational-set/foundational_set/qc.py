"""Quality control: channel-level, signal-level and interference analysis.

All functions are pure numpy on arrays — no MNE dependency — so they can run
on raw or processed data and be unit-tested on small fixtures.
"""

from __future__ import annotations

import typing as tp

import numpy as np


def channel_qc(data: np.ndarray, names: list[str], sfreq: float) -> dict[str, tp.Any]:
    """Per-channel stats: flat/dead channels, extreme amplitudes, variance
    outliers. ``data`` is (n_channels, n_times)."""
    std = data.std(axis=1)
    ptp = np.ptp(data, axis=1)
    med_std = float(np.median(std[std > 0])) if (std > 0).any() else 0.0
    with np.errstate(divide="ignore"):
        log_std = np.log10(std, out=np.full_like(std, np.nan), where=std > 0)
    finite = np.isfinite(log_std)
    mad = float(np.median(np.abs(log_std[finite] - np.median(log_std[finite])))) if finite.any() else 0.0
    med_log = float(np.median(log_std[finite])) if finite.any() else 0.0
    z = np.abs(log_std - med_log) / (1.4826 * mad) if mad > 0 else np.zeros_like(log_std)

    channels = []
    for i, name in enumerate(names):
        flag = "ok"
        if std[i] == 0 or ptp[i] == 0:
            flag = "flat"
        elif mad > 0 and finite[i] and z[i] > 5:
            flag = "variance_outlier"
        channels.append(
            {
                "name": name,
                "std": float(std[i]),
                "ptp": float(ptp[i]),
                "max_abs": float(np.abs(data[i]).max()),
                "flag": flag,
            }
        )
    return {
        "n_channels": len(names),
        "n_flat": sum(1 for c in channels if c["flag"] == "flat"),
        "n_outliers": sum(1 for c in channels if c["flag"] == "variance_outlier"),
        "median_std": med_std,
        "channels": channels,
    }


def signal_qc(data: np.ndarray, sfreq: float) -> dict[str, tp.Any]:
    """Whole-recording amplitude distribution and clipping fraction."""
    flat = data.ravel()
    return {
        "n_channels": int(data.shape[0]),
        "n_times": int(data.shape[1]),
        "duration_s": float(data.shape[1] / sfreq),
        "median_abs": float(np.median(np.abs(flat))),
        "p99_abs": float(np.quantile(np.abs(flat), 0.99)),
        "max_abs": float(np.abs(flat).max()),
        "frac_abs_gt_20": float(np.mean(np.abs(flat) > 20.0)),
        "frac_zero": float(np.mean(flat == 0.0)),
    }


def interference_analysis(
    data: np.ndarray, sfreq: float, line_freq: float | None = None
) -> dict[str, tp.Any]:
    """Detect line-frequency interference and harmonics via median PSD.

    Returns per-harmonic peak/median ratios. ``line_freq`` defaults to 50 Hz
    (override per recording, e.g. from meg.json PowerLineFrequency).
    """
    if line_freq is None:
        line_freq = 50.0
    n_times = data.shape[1]
    seg = int(4 * sfreq)
    if seg >= n_times:
        seg = n_times
    nseg = n_times // seg
    if nseg == 0:
        return {"line_freq": line_freq, "note": "too few samples for PSD"}
    segs = data[:, : nseg * seg].reshape(data.shape[0], nseg, seg)
    win = np.hanning(seg)
    psd = np.abs(np.fft.rfft(segs * win, axis=2)) ** 2
    med_psd = np.median(psd.mean(axis=0), axis=0)
    freqs = np.fft.rfftfreq(seg, 1.0 / sfreq)

    peaks = []
    nyq = sfreq / 2
    h = line_freq
    while h < nyq - 1:
        band = (freqs >= h - 2) & (freqs <= h + 2)
        if band.any():
            peak = float(med_psd[band].max())
            neigh = (freqs >= h - 10) & (freqs <= h + 10) & ~band
            base = float(np.median(med_psd[neigh])) if neigh.any() else 1.0
            peaks.append(
                {"freq_hz": h, "peak_psd": peak, "baseline_psd": base,
                 "ratio_db": float(10 * np.log10(peak / max(base, 1e-30)))}
            )
        h += line_freq
    return {"line_freq": line_freq, "nyquist_hz": nyq, "harmonics": peaks}
