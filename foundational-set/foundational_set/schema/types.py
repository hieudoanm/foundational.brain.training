"""Typed data structures for the internal recording schema.

Design rules (prompts/04.md):
- modality-independent; no transformer/model dependencies
- physical sensors separated from measurement channels (one sensor -> many axes)
- geometry may vary over time (GeometrySeries)
- BIDS conventions where possible; project extensions under EXT_NAMESPACE
- unknown values are None, never guessed
"""

from __future__ import annotations

import dataclasses
import typing as tp
from dataclasses import dataclass, field

#: Versioned namespace for project-specific (non-BIDS-official) metadata.
EXT_NAMESPACE = "OpenNeuroModel"
EXT_VERSION = "0.1"

#: Recognised coordinate frames. "unknown" is allowed and must stay explicit.
COORD_FRAMES = {"device", "head", "mri", "mni305", "scanner", "world", "unknown"}


# ---------------------------------------------------------------- geometry

@dataclass
class Position:
    x: float
    y: float
    z: float
    unit: str = "m"  # m | mm | voxel
    frame: str = "unknown"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(
            x=d["x"], y=d["y"], z=d["z"],
            unit=d.get("unit", "m"), frame=d.get("frame", "unknown"),
        )


@dataclass
class Orientation:
    """3x3 rotation matrix (row-major) expressing sensor axes in ``frame``."""

    matrix: list[list[float]]
    frame: str = "unknown"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Orientation":
        return cls(matrix=d["matrix"], frame=d.get("frame", "unknown"))


@dataclass
class SpatialTransform:
    """Rigid transform mapping ``from_frame`` -> ``to_frame``.

    ``matrix`` is a 4x4 homogeneous transform; ``source`` records provenance
    (file path, algorithm, manual); ``coord_frame`` the MNE coord_frame tag.
    """

    from_frame: str
    to_frame: str
    matrix: list[list[float]]
    source: str | None = None
    coord_frame: str | None = None
    native: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "SpatialTransform":
        return _load(cls, d)


@dataclass
class GeometrySeries:
    """Time-varying sensor geometry. ``samples`` entries:
    {timestamp_s, position?, orientation?}. Empty = static geometry."""

    samples: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"samples": self.samples}

    @classmethod
    def from_dict(cls, d: dict) -> "GeometrySeries":
        return cls(samples=d.get("samples", []))


# ---------------------------------------------------------------- sensors/channels

@dataclass
class SensorMetadata:
    """A physical sensor. One sensor may drive several measurement axes —
    those axes are separate ChannelMetadata records pointing here via
    ``sensor_id``."""

    sensor_id: str
    sensor_type: str = "unknown"  # e.g. opm_quspin_dual_axis, squid_mag, eeg_
    position: Position | None = None
    orientation: Orientation | None = None
    coord_frame: str = "unknown"
    axes: list[str] = field(default_factory=list)
    calibration: dict = field(default_factory=dict)
    reference_group: str | None = None
    geometry_series: GeometrySeries | None = None
    native: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "SensorMetadata":
        return _load(cls, d)


@dataclass
class ChannelMetadata:
    """One measurement channel = one axis of one sensor (or a non-sensor
    channel like stim/eog with sensor_id=None)."""

    name: str
    channel_type: str  # BIDS-ish: meg, eeg, ecog, seeg, fnirs, stim, eog, misc...
    sensor_id: str | None = None
    measurement_axis: str | None = None  # TAN/RAD/XYZ/VX/... or None
    unit: str = "unknown"
    unit_name: str | None = None
    cal: float = 1.0
    coord_frame: str = "unknown"
    loc: list[float] | None = None  # 12 floats: pos(3)+coil orient(9), native frame
    bad: bool = False
    reference: bool = False
    native: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelMetadata":
        return _load(cls, d)


# ---------------------------------------------------------------- events/stimuli

@dataclass
class Event:
    onset_s: float
    duration_s: float = 0.0
    type: str = "unknown"
    description: str | None = None
    sample: int | None = None

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        return _load(cls, d)


@dataclass
class Stimulus:
    onset_s: float
    duration_s: float = 0.0
    modality: str = "unknown"  # audio, visual, tactile, ...
    description: str | None = None
    features_ref: str | None = None

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "Stimulus":
        return _load(cls, d)


# ---------------------------------------------------------------- participants/datasets

@dataclass
class ParticipantMetadata:
    participant_id: str
    age: float | None = None
    sex: str | None = None
    handedness: str | None = None
    native: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "ParticipantMetadata":
        return _load(cls, d)


@dataclass
class DatasetReference:
    dataset_id: str
    source: str | None = None
    version: str | None = None
    license: str | None = None
    native: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetReference":
        return _load(cls, d)


@dataclass
class PreprocessingHistory:
    steps: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingHistory":
        return cls(steps=d.get("steps", []), config=d.get("config", {}))


# ---------------------------------------------------------------- top level

@dataclass
class NeuralRecording:
    """One recording = one run of neural data + its metadata.

    ``signals`` points at the signal store (e.g. Zarr path + array name);
    signals themselves are not embedded.
    """

    recording_id: str
    modality: str  # opm_meg | squid_meg | eeg | ieeg | fmri | smri | fnirs
    sfreq: float
    n_times: int
    channels: list[ChannelMetadata] = field(default_factory=list)
    sensors: list[SensorMetadata] = field(default_factory=list)
    signals: dict = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    stimuli: list[Stimulus] = field(default_factory=list)
    transforms: list[SpatialTransform] = field(default_factory=list)
    participant: ParticipantMetadata | None = None
    session_id: str | None = None
    study_id: str | None = None
    dataset: DatasetReference | None = None
    preprocessing: PreprocessingHistory | None = None
    native: dict = field(default_factory=dict)
    schema_version: str = EXT_VERSION

    def to_dict(self) -> dict:
        d = _strip_none(dataclasses.asdict(self))
        d["schema_version"] = EXT_VERSION
        d["extension"] = {"namespace": EXT_NAMESPACE, "version": EXT_VERSION}
        return d

    def to_json(self, path: str) -> None:
        import json

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "NeuralRecording":
        rec = _load(cls, d)
        errors = rec.validate()
        if errors:
            raise ValueError("invalid NeuralRecording: " + "; ".join(errors))
        return rec

    @classmethod
    def from_json(cls, path: str) -> "NeuralRecording":
        import json

        with open(path) as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.sfreq <= 0:
            errors.append("sfreq must be > 0")
        if self.n_times <= 0:
            errors.append("n_times must be > 0")
        names = [c.name for c in self.channels]
        if len(names) != len(set(names)):
            errors.append("duplicate channel names")
        sensor_ids = {s.sensor_id for s in self.sensors}
        for c in self.channels:
            if c.sensor_id is not None and c.sensor_id not in sensor_ids:
                errors.append(f"channel {c.name!r} references unknown sensor {c.sensor_id!r}")
            if c.coord_frame not in COORD_FRAMES:
                errors.append(f"channel {c.name!r} has unknown coord_frame {c.coord_frame!r}")
        for t in self.transforms:
            if t.from_frame not in COORD_FRAMES or t.to_frame not in COORD_FRAMES:
                errors.append(f"transform {t.from_frame}->{t.to_frame} uses unknown frame")
        for e in self.events:
            if e.onset_s < 0:
                errors.append("event onset_s < 0")
        return errors

    def to_bids_dict(self) -> dict:
        """BIDS-flavoured dict: standard fields at top level, project-specific
        OPM extras under the versioned extension namespace."""
        d = self.to_dict()
        ext = d.pop("extension", {})
        d[EXT_NAMESPACE] = {"version": EXT_VERSION, **ext}
        return d


@dataclass
class RecordingSession:
    """A recording session = participant + study + its recordings."""

    session_id: str
    participant: ParticipantMetadata | None = None
    study_id: str | None = None
    recordings: list[NeuralRecording] = field(default_factory=list)
    dataset: DatasetReference | None = None

    def to_dict(self) -> dict:
        return _strip_none(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "RecordingSession":
        return _load(cls, d)


# ---------------------------------------------------------------- codec

def _strip_none(obj: tp.Any) -> tp.Any:
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _strip_none(dataclasses.asdict(obj))
    return obj


def _load(cls: type, d: dict) -> tp.Any:
    """Generic dataclass decoder: nested dataclasses, lists, Unions."""
    if d is None:
        return None
    hints = tp.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for name, value in d.items():
        if name not in known or value is None:
            continue
        kwargs[name] = _decode(hints.get(name, tp.Any), value)
    return cls(**kwargs)


def _decode(tp_: tp.Any, v: tp.Any) -> tp.Any:
    import types

    origin = tp.get_origin(tp_)
    args = tp.get_args(tp_)
    if origin is list or tp_ is list:
        inner = args[0] if args else tp.Any
        return [_decode(inner, x) for x in (v or [])]
    if origin is dict or tp_ is dict:
        return v or {}
    if origin is tp.Union or isinstance(tp_, getattr(types, "UnionType", ())):
        for a in args:
            if a is type(None):
                continue
            try:
                return _decode(a, v)
            except Exception:  # noqa: BLE001
                continue
        return v
    if isinstance(tp_, type) and dataclasses.is_dataclass(tp_):
        return tp_.from_dict(v) if hasattr(tp_, "from_dict") else _load(tp_, v)
    return v
