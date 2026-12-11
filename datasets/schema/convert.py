"""Convert preprocessing output (meta.json + signals.zarr) into the
internal recording schema. Bridge from Phase 03 -> Phase 04.
"""

from __future__ import annotations

import json
import typing as tp
from pathlib import Path

from .types import (
    ChannelMetadata,
    DatasetReference,
    Event,
    NeuralRecording,
    Orientation,
    ParticipantMetadata,
    Position,
    PreprocessingHistory,
    SensorMetadata,
    SpatialTransform,
)

_MAG_TYPES = {"mag", "grad", "ref_meg"}
_SENSOR_TYPES = _MAG_TYPES | {"eeg", "ecog", "seeg", "dbs", "fnirs", "eog", "ecg"}
_NON_SENSOR_TYPES = {"stim", "misc", "sys", "eyetrack", "resp", "bio", "temperature", "chpi", "ias", "syst", "exci"}


def from_preprocessing_dir(path: str | Path, dataset_id: str | None = None) -> NeuralRecording:
    """Build a NeuralRecording from a preprocessing output directory
    containing ``meta.json`` (and optionally ``signals.zarr``)."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    return from_preprocessing_meta(meta, signals_dir=path, dataset_id=dataset_id)


def from_preprocessing_meta(meta: dict, signals_dir: str | Path | None = None,
                            dataset_id: str | None = None) -> NeuralRecording:
    """Build a NeuralRecording from a preprocessing ``meta.json`` dict."""
    ids = meta.get("ids", {})
    channels = [_channel(c) for c in meta.get("channels", [])]
    if not channels:  # meta predates per-channel records -> synthesize
        channels = [
            ChannelMetadata(name=n, channel_type=t or "unknown", coord_frame="head")
            for n, t in zip(meta.get("channel_names", []), meta.get("channel_types", []))
        ]
    sensors = _sensors_from_channels(channels)
    events = [
        Event(onset_s=e["onset"], duration_s=e.get("duration", 0.0),
              type=e.get("description", "annotation"), description=e.get("description"))
        for e in meta.get("events", {}).get("annotations", [])
    ] + [
        Event(onset_s=e["time_s"], type=f"stim_{e.get('event_id', 'unknown')}",
              sample=e.get("sample"))
        for e in meta.get("events", {}).get("stim_events", [])
    ]
    n_times = int(meta.get("windows", {}).get("n_times", meta.get("n_times", 0)))
    zarr_path = None
    if signals_dir is not None:
        cand = Path(signals_dir) / "signals.zarr"
        zarr_path = str(cand) if cand.exists() else None
    recording_id = "-".join(
        x for x in [ids.get("participant_id"), ids.get("session_id"),
                    ids.get("study_id"), ids.get("run_id")] if x
    ) or (Path(signals_dir).name if signals_dir else "unknown")

    lic = _license_hint(meta)
    return NeuralRecording(
        recording_id=recording_id,
        modality=_modality(meta),
        sfreq=float(meta.get("output_sfreq", meta.get("sfreq"))),
        n_times=n_times,
        channels=channels,
        sensors=sensors,
        signals={
            "store": "zarr", "path": zarr_path, "array": "data",
            "dtype": "float32", "shape": [len(channels), n_times],
        } if zarr_path else {},
        events=events,
        transforms=_transforms(meta),
        participant=ParticipantMetadata(participant_id=ids["participant_id"]) if ids.get("participant_id") else None,
        session_id=ids.get("session_id"),
        study_id=ids.get("study_id"),
        dataset=DatasetReference(dataset_id=dataset_id or "unknown", license=lic) if (dataset_id or lic) else None,
        preprocessing=PreprocessingHistory(
            steps=meta.get("provenance", []), config=meta.get("config", {})
        ),
        native={"preprocessing_meta_keys": sorted(meta.keys())},
    )


def _channel(c: dict) -> ChannelMetadata:
    mapped = {"name", "type", "sensor_id", "measurement_axis", "unit",
              "unit_name", "cal", "coord_frame", "loc", "bad", "reference"}
    return ChannelMetadata(
        name=c["name"],
        channel_type=c.get("type") or ("meg" if c.get("measurement_axis") else "unknown"),
        sensor_id=None if (c.get("type") or "") in _NON_SENSOR_TYPES else (c.get("sensor_id") or None),
        measurement_axis=c.get("measurement_axis") or None,
        unit=c.get("unit_name") or str(c.get("unit", "unknown")),
        unit_name=c.get("unit_name"),
        cal=float(c.get("cal", 1.0)),
        coord_frame=c.get("coord_frame", "head"),
        loc=c.get("loc"),
        bad=bool(c.get("bad")),
        reference=bool(c.get("reference")),
        native={k: v for k, v in c.items() if k not in mapped},
    )


def _sensors_from_channels(channels: list[ChannelMetadata]) -> list[SensorMetadata]:
    """Group channels by sensor_id. Position/orientation come from the first
    channel's loc; per-axis coil orientation remains on each channel loc."""
    by_sensor: dict[str, list[ChannelMetadata]] = {}
    for c in channels:
        if c.sensor_id and c.channel_type in _SENSOR_TYPES:
            by_sensor.setdefault(c.sensor_id, []).append(c)
    sensors = []
    for sid, chans in sorted(by_sensor.items()):
        loc = chans[0].loc
        pos = orient = None
        if loc and len(loc) >= 12:
            pos = Position(x=loc[0], y=loc[1], z=loc[2], unit="m", frame="head")
            orient = Orientation(matrix=[loc[3:6], loc[6:9], loc[9:12]], frame="head")
        sensors.append(
            SensorMetadata(
                sensor_id=sid,
                sensor_type=("reference" if all(c.reference for c in chans)
                             else "opm" if any(c.channel_type in _MAG_TYPES for c in chans)
                             else chans[0].channel_type),
                position=pos,
                orientation=orient,
                coord_frame="head",
                axes=sorted({c.measurement_axis for c in chans if c.measurement_axis}),
                reference_group="flux_ref" if any(c.reference for c in chans) else None,
            )
        )
    return sensors


def _transforms(meta: dict) -> list[SpatialTransform]:
    out = []
    dht = meta.get("dev_head_t")
    if dht and dht.get("trans"):
        out.append(SpatialTransform(
            from_frame="device", to_frame="head", matrix=dht["trans"],
            source="info.dev_head_t", coord_frame=dht.get("coord_frame"),
        ))
    return out


def _modality(meta: dict) -> str:
    types = set(meta.get("channel_types", []))
    if types & {"mag", "grad", "ref_meg"}:
        side = json.dumps(meta.get("sidecars", {})).lower()
        return "opm_meg" if ("opm" in side or "quspin" in side) else "squid_meg"
    if "eeg" in types:
        return "eeg"
    return "unknown"


def _license_hint(meta: dict) -> str | None:
    for key in ("meg", "dataset_description"):
        fields = meta.get("sidecars", {}).get(key, {}).get("fields", {})
        lic = fields.get("License") or fields.get("license")
        if lic:
            return str(lic)
    return None
