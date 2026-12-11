"""EEG tokenizer (Phase 11).

Channel×patch tokens like MEG but: electrodes have positions and NO
orientation field (scalar potential), a reference configuration is a
first-class embedding, and channel types cover eeg/eog/emg/eog/ref/stim.
Variable montages are handled by geometry — missing positions get the
explicit missing-geometry path, never fabricated coords.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .opm_meg import OPMMegTokenizer, build_vocab
from .temporal import patchify

EEG_TYPES = ["eeg", "eog", "emg", "ecg", "ref", "stim", "misc", "unknown"]
EEG_REFS = ["average", "linked_mastoids", "nose", "cz", "mastoid_left",
            "mastoid_right", "car", "unknown"]
EEG_AXES = ["scalar", "unknown"]


def build_eeg_tokenizer(patch_samples: int = 100, d_model: int = 128,
                        **kw) -> OPMMegTokenizer:
    tok = OPMMegTokenizer(
        patch_samples=patch_samples, d_model=d_model,
        type_vocab=build_vocab(EEG_TYPES),
        axis_vocab=build_vocab(EEG_AXES),
        modality_vocab=build_vocab(["eeg"]),
        **kw)
    return tok


class EEGReferenceEmbed(nn.Module):
    """Adds a learned reference-configuration embedding to EEG tokens."""

    def __init__(self, d_model: int):
        super().__init__()
        self.ref_embed = nn.Embedding(len(EEG_REFS), d_model)
        self.ref_vocab = {r: i for i, r in enumerate(EEG_REFS)}

    def forward(self, tokens: torch.Tensor, ref_ids: torch.Tensor) -> torch.Tensor:
        # tokens (B,N,d); ref_ids (B,) or (B,1)
        if ref_ids.dim() == 1:
            ref_ids = ref_ids.unsqueeze(1)
        return tokens + self.ref_embed(ref_ids)


def validate_eeg_channels(channels: list[dict]) -> list[str]:
    problems = []
    for i, c in enumerate(channels):
        if c.get("type", "") not in EEG_TYPES:
            problems.append(f"ch{i}: unknown type {c.get('type')!r}")
        if c.get("position") is None and c.get("loc") is None \
                and c.get("type") == "eeg":
            problems.append(f"ch{i}: EEG channel missing position")
    return problems
