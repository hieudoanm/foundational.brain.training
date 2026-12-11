"""Weighted window sampler across recordings (Phase 09).

Prevents large studies dominating: each recording contributes windows
proportional to ``weight`` (e.g. inverse dataset size or quality score),
then uniform within the recording. Deterministic under a seed.
"""

from __future__ import annotations

import numpy as np

from .data_pipeline import RecordingRef


class WeightedWindowSampler:
    """Sample (recording_idx, window_idx) pairs."""

    def __init__(self, refs: list[RecordingRef], seed: int = 0):
        self.refs = refs
        self.rng = np.random.default_rng(seed)
        weights = np.array([max(r.weight, 0.0) * r.n_windows for r in refs],
                           dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.ones(len(refs))
        self.p_rec = weights / weights.sum()

    def sample(self) -> tuple[int, int]:
        ri = int(self.rng.choice(len(self.refs), p=self.p_rec))
        wi = int(self.rng.integers(0, self.refs[ri].n_windows))
        return ri, wi

    def epoch_indices(self, n_samples: int) -> list[tuple[int, int]]:
        return [self.sample() for _ in range(n_samples)]
