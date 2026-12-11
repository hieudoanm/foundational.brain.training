"""Preprocessing configuration.

Defaults match the model-input reference settings from the spec; they are
applied to the *model input*, never silently to raw data — every step is
recorded in provenance and can be disabled.
"""

from __future__ import annotations

import dataclasses
import typing as tp
from pathlib import Path


@dataclasses.dataclass
class DenoiseConfig:
    """Optional interference removal. Both default OFF: never apply HFC or
    reference regression blindly — enable per recording after checking the
    assumptions documented in docs/OPM_PREPROCESSING.md."""

    reference_regression: bool = False
    reference_fmax_hz: float = 5.0  # refs low-passed before fitting weights
    hfc: bool = False
    hfc_order: int = 2  # 1 = homogeneous, 2 = homogeneous + gradients
    hfc_accuracy: str = "accurate"


@dataclasses.dataclass
class FilterConfig:
    l_freq: float | None = 0.1
    h_freq: float | None = 75.0
    notch_freqs: tuple[float, ...] = (50.0, 60.0)
    notch_width: float = 4.0


@dataclasses.dataclass
class PreprocessConfig:
    """Model-input reference settings (see prompts/03.md)."""

    sfreq_target: float = 200.0
    filter: FilterConfig = dataclasses.field(default_factory=FilterConfig)
    window_s: float = 8.0
    patch_s: float = 0.5
    normalise: bool = True
    clip: float = 20.0  # clip after robust scaling; <=0 disables
    preload: bool = True
    denoise: DenoiseConfig = dataclasses.field(default_factory=DenoiseConfig)
    # keep non-MEG channels (stim, misc) in output?
    keep_non_meg: bool = True
    picks_meg: str = "meg"  # 'meg' covers mag+grad; ref_meg kept separately

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PreprocessConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        filt = dict(raw.pop("filter", {}) or {})
        den = dict(raw.pop("denoise", {}) or {})
        filt["notch_freqs"] = tuple(filt.get("notch_freqs", (50.0, 60.0)))
        cfg = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        cfg.filter = FilterConfig(**{k: v for k, v in filt.items() if k in FilterConfig.__dataclass_fields__})
        cfg.denoise = DenoiseConfig(**{k: v for k, v in den.items() if k in DenoiseConfig.__dataclass_fields__})
        return cfg

    def provenance_dict(self) -> dict[str, tp.Any]:
        return {
            "sfreq_target": self.sfreq_target,
            "window_s": self.window_s,
            "patch_s": self.patch_s,
            "normalise": self.normalise,
            "clip": self.clip,
            "keep_non_meg": self.keep_non_meg,
            "filter": dataclasses.asdict(self.filter),
            "denoise": dataclasses.asdict(self.denoise),
        }
