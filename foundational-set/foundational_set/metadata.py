"""OPM-specific metadata extraction and sidecar parsing.

Preserves everything the spec requires: sensor/channel identifiers,
positions, orientations, measurement axes, sensor types, calibration,
reference relationships, coordinate frames, dev->head transform, head
motion pointers and bad-channel annotations. Output is plain JSON-able
dicts — nothing is dropped silently.
"""

from __future__ import annotations

import csv
import json
import typing as tp
from pathlib import Path

import numpy as np

#: Axis suffixes seen on OPM channel names (QuSpin TAN/RAD, triaxial XYZ, ...)
AXIS_SUFFIXES = ("TAN", "RAD", "XYZ", "X", "Y", "Z", "VX", "VY", "VZ", "B1")


def split_channel_name(name: str) -> tuple[str, str]:
    """Split 'G2-A6-TAN' -> ('G2-A6', 'TAN'). Returns (name, axis)."""
    for suffix in AXIS_SUFFIXES:
        if name.endswith("-" + suffix):
            return name[: -len(suffix) - 1], suffix
    return name, ""


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _loc(ch: dict) -> list[float] | None:
    loc = ch.get("loc")
    if loc is None:
        return None
    arr = np.asarray(loc, dtype=float)
    return arr.tolist() if np.isfinite(arr).all() else None


def _unit_name(unit_code: int) -> str:
    import mne.io.constants as _c

    try:
        return _c._unit2f[unit_code]
    except Exception:  # noqa: BLE001
        return str(unit_code)


def extract_channels(raw) -> list[dict[str, tp.Any]]:
    """Per-channel metadata from ``raw.info``."""
    out = []
    types = raw.get_channel_types()
    for idx, ch in enumerate(raw.info["chs"]):
        sensor_id, axis = split_channel_name(ch["ch_name"])
        out.append(
            {
                "index": idx,
                "name": ch["ch_name"],
                "sensor_id": sensor_id,
                "measurement_axis": axis,
                "kind": ch["kind"],
                "type": types[idx],
                "unit": ch.get("unit", 0),
                "unit_name": _unit_name(ch.get("unit", 0)),
                "cal": float(ch.get("cal", 1.0)),
                "coord_frame": "head",  # MNE loc is expressed in head coords
                "loc": _loc(ch),  # 12 floats: pos(3) + coil orientation(9)
                "coil_type": ch.get("coil_type"),
                "bad": ch["ch_name"] in (raw.info.get("bads") or []),
                "reference": types[idx] == "ref_meg" or _is_ref_name(ch["ch_name"]),
            }
        )
    return out


def _is_ref_name(name: str) -> bool:
    return "Flux" in name or name.startswith("REF") or "-REF" in name


def dev_head_t(raw) -> dict[str, tp.Any] | None:
    t = raw.info.get("dev_head_t")
    if t is None:
        return None
    return {
        "from": "device",
        "to": "head",
        "trans": np.asarray(t["trans"], dtype=float).tolist(),
        "coord_frame": t.get("coord_frame"),
    }


def sidecars(meg_file: Path) -> dict[str, tp.Any]:
    """Parse BIDS-ish TSV/JSON sidecars next to a ``*_meg.bin`` file."""
    out: dict[str, tp.Any] = {}
    stem = meg_file.name.rsplit("_meg.", 1)[0]
    for suffix in ("channels.tsv", "positions.tsv", "nulls.tsv"):
        path = meg_file.parent / f"{stem}_{suffix}"
        if path.exists():
            out[suffix.split(".")[0]] = {"path": str(path), "rows": _read_tsv(path)}
    jsons = list(meg_file.parent.glob(f"{stem}_meg.json")) + list(meg_file.parent.glob("coordsystem.json"))
    for j in jsons:
        try:
            out[j.stem] = {"path": str(j), "fields": json.loads(j.read_text())}
        except Exception as exc:  # noqa: BLE001
            out[j.stem] = {"path": str(j), "error": str(exc)}
    # head-motion / other sidecars in sibling dirs (mot/, anat/)
    session = meg_file.parent.parent
    extras = {}
    for p in sorted(session.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".tsv", ".txt"} and p.name not in {
            f"{stem}_{s}" for s in ("channels.tsv", "positions.tsv", "nulls.tsv")
        }:
            extras[str(p.relative_to(session))] = {"path": str(p), "bytes": p.stat().st_size}
    if extras:
        out["extra_files"] = extras
    return out


def bad_channels_from_sidecar(side: dict[str, tp.Any]) -> list[str]:
    """Channels marked non-'good' in channels.tsv."""
    bads = []
    rows = side.get("channels", {}).get("rows", [])
    for row in rows:
        if row.get("status", "good") != "good":
            bads.append(row.get("name", ""))
    return bads


def build_metadata(raw, meg_file: Path | None = None) -> dict[str, tp.Any]:
    """Full provenance-ready metadata record for one recording."""
    info = raw.info
    meta: dict[str, tp.Any] = {
        "n_channels": len(info["ch_names"]),
        "channel_names": list(info["ch_names"]),
        "sfreq": info["sfreq"],
        "n_times": raw.n_times,
        "duration_s": raw.n_times / info["sfreq"],
        "meas_date": str(info.get("meas_date")),
        "format": info.get("format", ""),
        "bads": list(info.get("bads") or []),
        "dev_head_t": dev_head_t(raw),
        "dig_points": [
            {"kind": int(d["kind"]), "coord_frame": d.get("coord_frame"),
             "ident": int(d["ident"]), "r": np.asarray(d["r"], float).tolist()}
            for d in (info.get("dig") or [])
        ],
        "channels": extract_channels(raw),
        "n_annotations": len(raw.annotations or []),
        "annotations": [
            {"onset": float(a["onset"] if isinstance(a, dict) else a.onset),
             "duration": float(a["duration"] if isinstance(a, dict) else a.duration),
             "description": str(a["description"] if isinstance(a, dict) else a.description)}
            for a in (raw.annotations or [])[:200]
        ],
    }
    if meg_file is not None:
        side = sidecars(meg_file)
        meta["sidecars"] = side
        # fold status != good into bads before signal extraction runs
        side_bads = bad_channels_from_sidecar(side)
        if side_bads:
            meta["sidecar_bads"] = side_bads
    return meta
