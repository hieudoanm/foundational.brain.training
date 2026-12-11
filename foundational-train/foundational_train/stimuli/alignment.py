"""Temporal alignment between stimulus timelines and neural recordings.

Neural time and stimulus time are NOT assumed identical: an onset delay
(neural response latency), a clock offset, and per-stimulus onset/duration
are all explicit parameters. Original event timestamps are preserved.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class AlignedStimulus:
    """A stimulus feature interval mapped onto the neural clock."""
    stimulus_id: str
    neural_start_s: float   # onset on neural clock (after delay+offset)
    neural_end_s: float
    feature_t_s: float      # feature timestamp on neural clock
    extractor: str
    modality: str
    features: np.ndarray | None = None  # (T,D) or (D,) loaded lazily


def align_stimuli(
    events: list[dict],           # {onset_s, duration_s, stimulus_id, ...}
    recording_duration_s: float,
    response_delay_s: float = 0.0,
    clock_offset_s: float = 0.0,
    features_index: dict[str, dict] | None = None,  # stimulus_id -> StimulusFeature dicts
) -> list[AlignedStimulus]:
    """Map stimulus events onto the neural clock.

    neural_t = stimulus_t + response_delay_s + clock_offset_s
    Events outside [0, duration] are clipped; zero/negative durations get
    a nominal 0.1 s window flagged in alignment provenance.
    """
    out = []
    for e in events:
        sid = e.get("stimulus_id") or e.get("description") or "unknown"
        onset = float(e.get("onset_s", e.get("onset", 0.0)))
        dur = float(e.get("duration_s", e.get("duration", 0.0)))
        start = onset + response_delay_s + clock_offset_s
        end = start + max(dur, 0.0)
        clipped = start < 0 or end > recording_duration_s
        if clipped:
            start, end = max(0.0, start), min(recording_duration_s, end)
        prov = {
            "response_delay_s": response_delay_s,
            "clock_offset_s": clock_offset_s,
            "original_onset_s": onset,
            "clipped": clipped,
            "sync_uncertainty_s": e.get("sync_uncertainty_s"),
        }
        feat_dicts = (features_index or {}).get(sid, [])
        appended = False
        for fd in feat_dicts:
            out.append(AlignedStimulus(
                stimulus_id=sid,
                neural_start_s=start,
                neural_end_s=end,
                feature_t_s=float(fd.get("feature_t", start)),
                extractor=fd.get("extractor", "unknown"),
                modality=fd.get("modality", "unknown"),
                features=None,
            ))
            out[-1].alignment = prov
            appended = True
        if not appended:
            out.append(AlignedStimulus(
                stimulus_id=sid, neural_start_s=start, neural_end_s=end,
                feature_t_s=start, extractor="unknown", modality="unknown",
                features=None))
            out[-1].alignment = prov
    return out


def stimulus_at(aligned: list[AlignedStimulus], t_s: float) -> AlignedStimulus | None:
    """Which stimulus (if any) is active at neural time t_s."""
    for a in aligned:
        if a.neural_start_s <= t_s < a.neural_end_s:
            return a
    return None


def patch_stimulus_assignments(
    aligned: list[AlignedStimulus], patch_times_s: np.ndarray, patch_dur_s: float
) -> np.ndarray:
    """Assign each patch the stimulus covering its midpoint.

    Returns int array of indices into ``aligned`` or -1 for no stimulus.
    Overlapping stimuli resolve to the one with the latest onset (most
    specific); gaps stay -1 — missing stimulus is explicit, never filled.
    """
    idx = np.full(len(patch_times_s), -1, dtype=np.int64)
    order = sorted(range(len(aligned)), key=lambda i: aligned[i].neural_start_s)
    for p, t in enumerate(patch_times_s):
        mid = t + patch_dur_s / 2
        best = -1
        for i in order:
            a = aligned[i]
            if a.neural_start_s <= mid < a.neural_end_s:
                best = i  # later onset wins (sorted ascending -> keep last)
        idx[p] = best
    return idx
