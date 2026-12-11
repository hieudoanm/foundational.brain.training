"""Native file ingestion.

Dispatches to the right MNE reader. RawFIL (.bin + *_meg.json sidecar,
QuSpin/FieldTrip-style) is handled by ``mne.io.read_raw_fil``; FIF and
other formats by MNE's auto-detection. BIDS-OPM directories are found via
their ``*_meg.bin``/``*_meg.fif`` + ``channels.tsv`` layout.
"""

from __future__ import annotations

import typing as tp
from pathlib import Path

import mne


def find_recording(path: str | Path) -> Path:
    """Resolve a user-supplied path to a single recording file.

    Accepts a file, or a directory containing exactly one obvious recording
    (``*_meg.bin``, ``*_meg.fif``, ``*.fif``).
    """
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    candidates = [
        p
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".fif", ".bin", ".con", ".bdf", ".vhdr", ".ds"}
        and "derivatives" not in p.parts
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"{path}: expected 1 recording file, found {len(candidates)}: "
            f"{[str(c) for c in candidates[:10]]}"
        )
    return candidates[0]


def load_raw(path: str | Path, preload: bool = True) -> mne.io.BaseRaw:
    """Open a recording with MNE auto-detection, verbose errors only."""
    path = find_recording(path)
    raw = mne.io.read_raw(path, preload=preload, verbose="error")
    raw._preprocessing_source = str(path)  # provenance breadcrumb
    return raw
