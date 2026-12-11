"""fNIRS tokenizer (Phase 11).

Channels are source-detector pairs -> HbO/HbR concentration signals.
Geometry: channel position = source-detector midpoint; orientation =
source->detector axis (the only meaningful "orientation" for a scalar
optical measurement). Two measurement axes (hbo, hbr) map to the axis
embedding — same dual-axis convention as OPM.
"""

from __future__ import annotations

from .opm_meg import OPMMegTokenizer, build_vocab

FNIRS_TYPES = ["channel", "short_sep", "long_sep", "unknown"]
FNIRS_AXES = ["hbo", "hbr", "unknown"]


def build_fnirs_tokenizer(patch_samples: int = 10, d_model: int = 128,
                          **kw) -> OPMMegTokenizer:
    """patch_samples default 10 samples (~1 s at typical 10 Hz fNIRS)."""
    return OPMMegTokenizer(
        patch_samples=patch_samples, d_model=d_model,
        type_vocab=build_vocab(FNIRS_TYPES),
        axis_vocab=build_vocab(FNIRS_AXES),
        modality_vocab=build_vocab(["fnirs"]),
        **kw)


def validate_fnirs_channels(channels: list[dict]) -> list[str]:
    problems = []
    for i, c in enumerate(channels):
        if c.get("type", "channel") not in FNIRS_TYPES:
            problems.append(f"ch{i}: unknown type")
        if c.get("source") is None or c.get("detector") is None:
            problems.append(f"ch{i}: missing source/detector optode ids")
        if c.get("source_pos") is None or c.get("detector_pos") is None:
            problems.append(f"ch{i}: missing optode positions")
    return problems
