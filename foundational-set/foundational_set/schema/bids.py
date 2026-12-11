"""BIDS <-> schema conversion utilities.

Reads standard BIDS sidecars (channels.tsv, events.tsv, participants.json,
coordsystem.json) into schema objects, and emits a BIDS-flavoured view of a
NeuralRecording. Project-specific OPM fields go under the versioned
``OpenNeuroModel`` namespace — never invented as official BIDS fields
(see docs/BIDS_COMPATIBILITY.md).
"""

from __future__ import annotations

import csv
import json
import typing as tp
from pathlib import Path

from .types import (
    COORD_FRAMES,
    ChannelMetadata,
    DatasetReference,
    Event,
    ParticipantMetadata,
    SpatialTransform,
    Stimulus,
)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def channels_from_tsv(path: str | Path) -> list[ChannelMetadata]:
    """BIDS channels.tsv -> ChannelMetadata list.

    Maps name/type/units/status/cal/loc; optional producer-written
    ``sensor_id``/``measurement_axis`` columns are picked up when present.
    """
    out = []
    for row in _read_tsv(Path(path)):
        loc = None
        if row.get("loc"):
            try:
                loc = [float(x) for x in row["loc"].split(",")]
            except ValueError:
                loc = None
        out.append(
            ChannelMetadata(
                name=row["name"],
                channel_type=row.get("type", "unknown"),
                sensor_id=row.get("sensor_id") or None,
                measurement_axis=row.get("measurement_axis") or None,
                unit=row.get("units", "unknown"),
                cal=float(row["cal"]) if row.get("cal") else 1.0,
                coord_frame="head",  # BIDS loc is head-space per spec
                loc=loc,
                bad=row.get("status", "good") != "good",
                native=dict(row),
            )
        )
    return out


def events_from_tsv(path: str | Path) -> tuple[list[Event], list[Stimulus]]:
    """BIDS events.tsv -> (Events, Stimuli). ``trial_type`` -> Event.type;
    rows carrying ``modality``/``stim_file`` also become Stimuli."""
    events, stimuli = [], []
    for row in _read_tsv(Path(path)):
        onset = float(row.get("onset", 0) or 0)
        dur = float(row.get("duration", 0) or 0)
        desc = row.get("trial_type") or row.get("value") or None
        events.append(
            Event(onset_s=onset, duration_s=dur, type=desc or "unknown",
                  description=row.get("trial_name"))
        )
        if row.get("modality") or row.get("stim_file"):
            stimuli.append(
                Stimulus(
                    onset_s=onset,
                    duration_s=dur,
                    modality=row.get("modality", "unknown"),
                    description=desc,
                    features_ref=row.get("stim_file") or row.get("features_ref"),
                )
            )
    return events, stimuli


def participant_from_json(path: str | Path) -> ParticipantMetadata:
    """BIDS participants.json -> ParticipantMetadata (first/only entry)."""
    data = _read_json(Path(path))
    if isinstance(data, dict) and "participants" in data:
        data = data["participants"]
    row: dict = {}
    if isinstance(data, dict):
        first = next(iter(data.values()), {})
        row = first if isinstance(first, dict) else {}
    elif isinstance(data, list) and data:
        row = data[0]
    pid = str(row.get("participant_id") or row.get("label") or "unknown")
    return ParticipantMetadata(
        participant_id=pid.removeprefix("sub-"),
        age=_float_or_none(row.get("age")),
        sex=row.get("sex"),
        handedness=row.get("handedness"),
        native=row,
    )


def transforms_from_coordsystem(path: str | Path) -> list[SpatialTransform]:
    """BIDS coordsystem.json -> SpatialTransform list.

    BIDS frame names that are not in our COORD_FRAMES are mapped to
    'unknown' with the native names preserved in ``native``."""
    data = _read_json(Path(path))
    rows = data.get("Transformations", data.get("transformations", [])) or []
    out = []
    for t in rows:
        src, dst = str(t.get("from", "unknown")), str(t.get("to", "unknown"))
        out.append(
            SpatialTransform(
                from_frame=src if src in COORD_FRAMES else "unknown",
                to_frame=dst if dst in COORD_FRAMES else "unknown",
                matrix=t.get("Matrix") or t.get("matrix") or [],
                source=str(path),
                native={"from": src, "to": dst, "raw": t},
            )
        )
    return out


def dataset_reference(dataset_id: str, **kw: tp.Any) -> DatasetReference:
    return DatasetReference(dataset_id=dataset_id, **kw)


def _float_or_none(v: tp.Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
