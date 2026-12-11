"""iEEG tokenizer (Phase 11).

Intracranial EEG: sEEG depth contacts, ECoG grid/strip contacts, DBS
electrodes. Positions are anatomical (MNI or native); contact type and
(optional) atlas region are embeddings. No orientation — field is
intracranial potential. Depth vs surface geometry differs wildly, which
the coordinate embedding handles continuously.
"""

from __future__ import annotations

from .opm_meg import OPMMegTokenizer, build_vocab

IEEG_TYPES = ["seeg", "ecog", "dbs", "ecog_macro", "seeg_macro",
              "reference", "stim", "unknown"]
IEEG_AXES = ["unipolar", "bipolar", "unknown"]


def build_ieeg_tokenizer(patch_samples: int = 100, d_model: int = 128,
                         **kw) -> OPMMegTokenizer:
    return OPMMegTokenizer(
        patch_samples=patch_samples, d_model=d_model,
        type_vocab=build_vocab(IEEG_TYPES),
        axis_vocab=build_vocab(IEEG_AXES),
        modality_vocab=build_vocab(["ieeg"]),
        **kw)


def validate_ieeg_contacts(channels: list[dict]) -> list[str]:
    problems = []
    for i, c in enumerate(channels):
        t = c.get("type", "")
        if t not in IEEG_TYPES:
            problems.append(f"ch{i}: unknown contact type {t!r}")
        if c.get("position") is None and c.get("loc") is None:
            problems.append(f"ch{i}: contact missing anatomical position")
        if t in ("seeg", "ecog") and not (c.get("region") or c.get("atlas_label")):
            problems.append(f"ch{i}: {t} contact missing region label "
                            "(recommended, not fatal)")
    return problems
