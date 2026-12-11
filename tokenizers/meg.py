"""SQUID-MEG tokenizer (Phase 11).

Reuses the channel×patch machinery of OPMMegTokenizer with SQUID-specific
vocabularies: sensor types {magnetometer, axial_gradiometer,
planar_gradiometer, ref_*} and measurement axes {radial, planar_x,
planar_y}. Planar gradiometers contribute two orthogonal axis-channels —
same sensors≠channels convention as OPM dual-axis QuSpin.
"""

from __future__ import annotations

from .opm_meg import OPMMegTokenizer, build_vocab

SQUID_TYPES = ["magnetometer", "axial_gradiometer", "planar_gradiometer",
               "ref_mag", "ref_grad", "eeg", "stim", "misc", "unknown"]
SQUID_AXES = ["radial", "planar_x", "planar_y", "unknown"]


def build_meg_tokenizer(patch_samples: int = 100, d_model: int = 128,
                        **kw) -> OPMMegTokenizer:
    return OPMMegTokenizer(
        patch_samples=patch_samples, d_model=d_model,
        type_vocab=build_vocab(SQUID_TYPES),
        axis_vocab=build_vocab(SQUID_AXES),
        modality_vocab=build_vocab(["squid_meg"]),
        **kw)


def validate_meg_channels(channels: list[dict]) -> list[str]:
    """Return list of problems; empty = OK."""
    problems = []
    for i, c in enumerate(channels):
        t = c.get("type", "")
        if t not in SQUID_TYPES:
            problems.append(f"ch{i}: unknown type {t!r}")
        if c.get("position") is None and c.get("loc") is None:
            problems.append(f"ch{i}: missing position")
        # planar gradiometer needs two orthogonal orientations
        if t == "planar_gradiometer" and not c.get("orientations"):
            problems.append(f"ch{i}: planar gradiometer missing orientations")
    return problems
