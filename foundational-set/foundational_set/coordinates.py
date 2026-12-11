"""Coordinate-system bookkeeping.

MNE ``info['chs'][*]['loc']`` is expressed in the *head* coordinate frame;
``dev_head_t`` maps device -> head. MRI and MNI305 transforms are NOT
guessed: they come from explicit transform files (``-trans.fif`` /
``coordsystem.json``) when present, otherwise recorded as unavailable.
"""

from __future__ import annotations

import typing as tp
from pathlib import Path

import numpy as np


def head_to_mri(trans_path: str | Path | None) -> dict[str, tp.Any] | None:
    """Load an MNE/FIF transform (head->mri) if a path is given."""
    if trans_path is None:
        return None
    import mne

    tr = mne.read_trans(str(trans_path), verbose="error")
    return {
        "from": "head",
        "to": "mri",
        "trans": np.asarray(tr["trans"], float).tolist(),
        "coord_frame": tr.get("coord_frame"),
        "source": str(trans_path),
    }


def mri_to_mni305(trans_path: str | Path | None) -> dict[str, tp.Any] | None:
    """Load an MNE/FIF transform (mri->mni305) if a path is given."""
    if trans_path is None:
        return None
    import mne

    tr = mne.read_trans(str(trans_path), verbose="error")
    return {
        "from": "mri",
        "to": "mni305",
        "trans": np.asarray(tr["trans"], float).tolist(),
        "coord_frame": tr.get("coord_frame"),
        "source": str(trans_path),
    }


def coordinate_report(meta: dict[str, tp.Any], head_to_mri_t=None, mri_to_mni_t=None) -> dict[str, tp.Any]:
    """Summarize which frames are defined for this recording."""
    return {
        "channel_loc_frame": "head",
        "device_to_head": meta.get("dev_head_t"),
        "head_to_mri": head_to_mri(head_to_mri_t),
        "mri_to_mni305": mri_to_mni305(mri_to_mni_t),
        "note": "device frame is only reachable via dev_head_t; missing "
        "transforms are reported as null, never assumed identity",
    }
