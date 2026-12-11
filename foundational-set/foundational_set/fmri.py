"""fMRI tokenizer (Phase 11).

Not a channel×patch sensor problem: tokens are ROIs/vertices × TR
windows. "Channels" = regions (Desikan/Glasser/etc. or vertices); each
carries an MNI/surface centroid as its position and identity embedding
carries the region label. Orientation is identity — BOLD has no field
direction. patch_samples counts TRs, so callers must resample BOLD to a
regular TR grid first (documented in MULTIMODAL_ARCHITECTURE.md).
"""

from __future__ import annotations

from .opm_meg import OPMMegTokenizer, build_vocab

FMRI_TYPES = ["roi", "vertex", "parcel", "unknown"]
FMRI_AXES = ["bold", "cbf", "unknown"]


def build_fmri_tokenizer(patch_samples: int = 8, d_model: int = 128,
                         **kw) -> OPMMegTokenizer:
    """patch_samples default 8 TRs (≈6 s at TR=0.75 s typical)."""
    return OPMMegTokenizer(
        patch_samples=patch_samples, d_model=d_model,
        type_vocab=build_vocab(FMRI_TYPES),
        axis_vocab=build_vocab(FMRI_AXES),
        modality_vocab=build_vocab(["fmri"]),
        **kw)


def validate_fmri_regions(regions: list[dict]) -> list[str]:
    problems = []
    for i, r in enumerate(regions):
        if r.get("type", "roi") not in FMRI_TYPES:
            problems.append(f"region{i}: unknown type")
        pos = r.get("centroid_mni") or r.get("position")
        if pos is None:
            problems.append(f"region{i}: missing centroid/position")
        if r.get("time_series") is None and r.get("signals_ref") is None:
            problems.append(f"region{i}: missing time series")
    return problems
