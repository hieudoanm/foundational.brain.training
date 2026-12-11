"""Native file ingestion.

Dispatches to the right MNE reader. RawFIL (.bin + *_meg.json sidecar,
QuSpin/FieldTrip-style) is handled by ``mne.io.read_raw_fil``; FIF and
other formats by MNE's auto-detection. BIDS-OPM directories are found via
their ``*_meg.bin``/``*_meg.fif`` + ``channels.tsv`` layout.
"""

from __future__ import annotations

import csv
import json
import re
import typing as tp
from pathlib import Path

import mne
import numpy as np
from mne.io.constants import FIFF


def _rie_read_info(path: Path) -> Path | None:
    """Rier-style ``X_meg.dat`` recordings carry ``X_meg_read_info.txt``."""
    if path.suffix.lower() != ".dat":
        return None
    sidecar = Path(str(path.with_suffix("")) + "_read_info.txt")
    return sidecar if sidecar.exists() else None


_RIE_DTYPE = {
    "double": "f8", "single": "f4", "float": "f4",
    "integer": "i4", "long": "i8",
}
_RIE_ENDIAN = {"ieee-be": ">", "ieee-le": "<"}
_RIE_CH_TYPES = {
    "opmmegmag": "mag", "mag": "mag", "grad": "grad", "eeg": "eeg",
    "stim": "stim", "eog": "eog", "ecg": "ecg", "emg": "emg",
    "seeg": "seeg", "ecog": "ecog", "ref_meg": "ref_meg",
    "misc": "misc", "temp": "temp",
}
_POS_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001}
_UNIT_SCALE = {"t": 1.0, "ft": 1e-15, "v": 1.0, "uv": 1e-6}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _coil_basis(normal: list[float]) -> np.ndarray | None:
    """Orthonormal 3x3 coil frame (ex,ey,ez rows) from a sensor axis vector."""
    ez = np.asarray(normal, dtype=float)
    n = np.linalg.norm(ez)
    if not np.isfinite(n) or n == 0:
        return None
    ez = ez / n
    ref = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ez, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return np.concatenate([ex, ey, ez])


def load_rie_opm(path: str | Path, preload: bool = True) -> mne.io.RawArray:
    """Read Rier et al. (2024) QuSpin OPM-MEG ``*_meg.dat`` recordings.

    ``X_meg.dat`` is a raw ``channels x times`` matrix written column-major
    (channel-fastest); ``X_meg_read_info.txt`` gives size/precision/endianness,
    ``X_meg.json`` the sampling rate, ``channels.tsv`` positions/orientations
    and ``X_meg_events.tsv`` the event table. Values are scaled to Tesla.
    """
    path = Path(path)
    base = str(path.with_suffix(""))
    fields = {}
    for line in Path(base + "_read_info.txt").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip().lower()] = v.strip()
    n_chan, n_times = (int(x) for x in re.split(r"[x×\s]+", fields["size"]) if x)
    endian = _RIE_ENDIAN[fields["ordering"].lower()]
    code = _RIE_DTYPE[fields["precision"].lower()]
    raw_data = np.fromfile(path, dtype=np.dtype(endian + code),
                           count=n_chan * n_times)
    data = raw_data.reshape(n_chan, n_times, order="F")

    meta = json.loads(Path(base + ".json").read_text())
    sfreq = float(meta["SamplingFrequency"])

    rows = _read_tsv(path.parent / "channels.tsv")
    ch_names, ch_types, locs, scales = [], [], [], []
    for row in rows:
        ch_names.append(row["name"].strip().replace(" ", "_"))
        ch_types.append(_RIE_CH_TYPES.get(row.get("type", "").strip().lower(), "misc"))
        pos_scale = _POS_SCALE.get(row.get("Pos_units", "m").strip().lower(), 1.0)
        pos = [float(row[k]) * pos_scale for k in ("Px", "Py", "Pz")]
        basis = _coil_basis([float(row[k]) for k in ("Ox", "Oy", "Oz")])
        if basis is not None and np.isfinite(pos).all():
            locs.append(np.concatenate([pos, basis.ravel()]))
        else:
            locs.append(np.full(12, np.nan))
        scales.append(_UNIT_SCALE.get(row.get("units", "T").strip().lower(), 1.0))

    info = mne.create_info(ch_names, sfreq, ch_types)
    for i, ch in enumerate(info["chs"]):
        ch["loc"] = locs[i]
        ch["coord_frame"] = (FIFF.FIFFV_COORD_HEAD
                             if np.isfinite(locs[i]).all() else FIFF.FIFFV_COORD_UNKNOWN)
        if rows[i].get("status", "").strip().lower() == "bad":
            info["bads"].append(ch_names[i])
    data = data * np.asarray(scales, dtype=np.float64)[:, None]

    raw = mne.io.RawArray(data, info, verbose="error")
    events_path = Path(base + "_events.tsv")
    if events_path.exists():
        onsets, durs, descs = [], [], []
        for row in _read_tsv(events_path):
            kind = row.get("type", "").strip()
            if not kind or kind == "n/a":
                continue
            onsets.append(float(row["onset"]))
            durs.append(float(row.get("duration") or 0.0))
            descs.append(kind)
        if onsets:
            raw.set_annotations(mne.Annotations(onsets, durs, descs))
    return raw


def find_recording(path: str | Path) -> Path:
    """Resolve a user-supplied path to a single recording file.

    Accepts a file, or a directory containing exactly one obvious recording
    (``*_meg.bin``, ``*_meg.fif``, ``*_meg.dat`` + read-info sidecar, ``*.fif``).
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
        and (p.suffix.lower() in {".fif", ".bin", ".con", ".bdf", ".vhdr", ".ds"}
             or _rie_read_info(p) is not None)
        and not ("derivatives" in p.parts
                 and not (p.parent / "channels.tsv").exists())
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"{path}: expected 1 recording file, found {len(candidates)}: "
            f"{[str(c) for c in candidates[:10]]}"
        )
    return candidates[0]


def _bids_root(path: Path) -> Path | None:
    """Walk up from ``path`` to the BIDS dataset root (dataset_description.json)."""
    for parent in [path, *path.parents]:
        if (parent / "dataset_description.json").exists():
            return parent
    return None


def load_raw(path: str | Path, preload: bool = True) -> mne.io.BaseRaw:
    """Open a recording with MNE auto-detection, verbose errors only.

    BIDS-OPM ``*_meg.bin`` files are routed through
    ``mne.io.read_raw_bids`` — plain ``read_raw`` cannot parse them.
    ``read_raw_bids`` accepts a path inside the dataset and infers
    sub-/ses-/task-/run- from it.
    """
    path = find_recording(path)
    if _rie_read_info(path) is not None:
        raw = load_rie_opm(path, preload=preload)
        raw._preprocessing_source = str(path)
        return raw
    if path.suffix.lower() == ".bin":
        root = _bids_root(path)
        if root is not None:
            raw = mne.io.read_raw_bids(
                str(path.parent), verbose="error", preload=preload)
            raw._preprocessing_source = str(path)
            return raw
    raw = mne.io.read_raw(path, preload=preload, verbose="error")
    raw._preprocessing_source = str(path)  # provenance breadcrumb
    return raw
