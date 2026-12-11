"""OptiTrack/Motive head-motion parsing (Phase 03 follow-up).

Motive CSV export (``*_eul_world.csv`` / ``*_pos_world.csv``):
6 metadata rows, then Frame, Time, per-rigid-body Rotation XYZ +
Position XYZ (mm) + Mean Marker Error, then marker columns.
We extract the FIRST rigid body — for UCL that is the Scannercast
(helmet) rigid body, i.e. head pose.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np


def parse_motive_csv(path: str | Path) -> dict:
    """Return pose time series dict; raises ValueError on bad layout."""
    path = Path(path)
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    # metadata row 0: key/value pairs
    meta = {}
    for i in range(0, len(rows[0]), 2):
        if i + 1 < len(rows[0]):
            meta[rows[0][i]] = rows[0][i + 1]
    # locate header row containing "Frame"
    hdr_i = next(i for i, r in enumerate(rows) if r and r[0] == "Frame")
    # header layout: Type(hdr-4), Name(hdr-3), ID(hdr-2), property(hdr-1),
    # Frame(hdr). Column names sit at index>=2, aligned with data cols>=2.
    names = rows[hdr_i - 3][2:]
    # rigid-body block: columns named like the body (markers contain ':')
    rb_cols = [i for i, n in enumerate(names)
               if n and ":" not in n and n not in ("Marker",)]
    if not rb_cols:
        raise ValueError(f"{path}: no rigid body columns found")
    body = names[rb_cols[0]]
    # Rotation XYZ + Position XYZ + MeanMarkerError = 7 contiguous cols
    start = rb_cols[0] + 2          # +2: data col offset (Frame, Time)
    rot_cols = list(range(start, start + 3))
    pos_cols = list(range(start + 3, start + 6))
    err_col = start + 6

    data = []
    for r in rows[hdr_i + 1:]:
        if not r or not r[0].strip().lstrip("-").isdigit():
            continue
        try:
            data.append([float(x) if x != "" else np.nan for x in r])
        except ValueError:
            continue
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] <= err_col:
        raise ValueError(f"{path}: unexpected data shape {arr.shape}")
    return {
        "frame_rate_hz": float(meta.get("Export Frame Rate",
                                       meta.get("Capture Frame Rate", 0)) or 0),
        "rigid_body": body,
        "time_s": arr[:, 1],
        "rotation_xyz_deg": arr[:, rot_cols],
        "position_mm": arr[:, pos_cols],
        "mean_marker_error_mm": arr[:, err_col],
        "coordinate_space": meta.get("Coordinate Space", "unknown"),
        "length_units": meta.get("Length Units", "unknown"),
    }


def save_motion(npz_path: str | Path, motion: dict) -> None:
    np.savez_compressed(
        npz_path,
        time_s=motion["time_s"],
        rotation_xyz_deg=motion["rotation_xyz_deg"],
        position_mm=motion["position_mm"],
        mean_marker_error_mm=motion["mean_marker_error_mm"],
        meta=np.str_(str({k: v for k, v in motion.items()
                          if isinstance(v, (str, float, int))})))
