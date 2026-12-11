"""Resolve the UCL OPM auditory dataset through MNE's own fetcher.

MNE verifies the archive md5 itself; we record the resolved path in the
manifest instead of re-downloading.
"""

from __future__ import annotations

import typing as tp
from pathlib import Path

from .base import RemoteFile


def resolve_mne(entry: dict[str, tp.Any]) -> list[RemoteFile]:
    """Return the local dataset path as a pseudo-file for the manifest."""
    import mne

    path = Path(mne.datasets.ucl_opm_auditory.data_path())
    return [
        RemoteFile(
            name=path.name,
            url=entry["source_url"],
            role="local",
        )
    ]
