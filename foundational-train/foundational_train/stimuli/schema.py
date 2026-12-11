"""Stimulus feature schema — every extracted feature carries full provenance."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class StimulusFeature:
    """One stimulus feature vector aligned to a neural recording.

    All timestamps in SECONDS on the neural recording clock unless
    ``clock`` says otherwise. ``feature_t`` is the timestamp the feature
    represents (may differ from stimulus onset for windowed features).
    """

    stimulus_id: str
    extractor: str            # e.g. "llama-3.2-3b", "wav2vec2-bert-2.0", "dinov2-large"
    extractor_version: str
    dim: int
    start_s: float
    end_s: float
    feature_t: float          # timestamp this feature vector describes
    modality: str             # text | audio | image | video
    features_ref: str         # path to .npy/.npz feature store
    study_id: str | None = None
    participant_id: str | None = None   # None = study-level stimulus
    trial_id: str | None = None
    clock: str = "neural"     # neural | stimulus | unknown
    alignment: dict = dataclasses.field(default_factory=dict)  # onset/delay/offset provenance

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StimulusFeature":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})
