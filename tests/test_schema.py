"""Tests for the neuroscience recording schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundational_set.schema import (
    ChannelMetadata,
    DatasetReference,
    Event,
    NeuralRecording,
    Orientation,
    ParticipantMetadata,
    Position,
    SensorMetadata,
    SpatialTransform,
)
from foundational_set.schema.bids import (
    channels_from_tsv,
    events_from_tsv,
    participant_from_json,
    transforms_from_coordsystem,
)
from foundational_set.schema.convert import from_preprocessing_dir


def _mini_recording() -> NeuralRecording:
    return NeuralRecording(
        recording_id="sub-001-ses-001-run-001",
        modality="opm_meg",
        sfreq=200.0,
        n_times=1600,
        channels=[
            ChannelMetadata(name="G2-A6-TAN", channel_type="mag", sensor_id="G2-A6",
                            measurement_axis="TAN", unit="fT", coord_frame="head",
                            loc=[0, 0, 0.1] + [1, 0, 0, 0, 1, 0, 0, 0, 1]),
            ChannelMetadata(name="G2-A6-RAD", channel_type="mag", sensor_id="G2-A6",
                            measurement_axis="RAD", unit="fT", coord_frame="head",
                            loc=[0, 0, 0.1] + [0, 1, 0, -1, 0, 0, 0, 0, 1]),
            ChannelMetadata(name="STI 014", channel_type="stim", coord_frame="head"),
        ],
        sensors=[
            SensorMetadata(sensor_id="G2-A6", sensor_type="opm",
                           position=Position(0, 0, 0.1, unit="m", frame="head"),
                           orientation=Orientation([[1, 0, 0], [0, 1, 0], [0, 0, 1]], frame="head"),
                           coord_frame="head", axes=["RAD", "TAN"]),
        ],
        signals={"store": "zarr", "path": "x/signals.zarr", "array": "data"},
        events=[Event(onset_s=1.0, type="audio", description="beep")],
        transforms=[SpatialTransform("device", "head", [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])],
        participant=ParticipantMetadata(participant_id="001"),
        dataset=DatasetReference(dataset_id="test", license="CC0"),
    )


def test_roundtrip():
    rec = _mini_recording()
    assert rec.validate() == []
    d = rec.to_dict()
    rec2 = NeuralRecording.from_dict(d)
    assert rec2.recording_id == rec.recording_id
    assert len(rec2.channels) == 3 and len(rec2.sensors) == 1
    assert rec2.sensors[0].axes == ["RAD", "TAN"]
    assert rec2.channels[0].measurement_axis == "TAN"


def test_json_roundtrip(tmp_path):
    rec = _mini_recording()
    p = tmp_path / "rec.json"
    rec.to_json(str(p))
    rec2 = NeuralRecording.from_json(str(p))
    assert rec2.n_times == 1600 and rec2.modality == "opm_meg"


def test_validation_duplicate_channels():
    rec = _mini_recording()
    rec.channels.append(rec.channels[0])
    assert any("duplicate" in e for e in rec.validate())


def test_validation_unknown_sensor():
    rec = _mini_recording()
    rec.channels[2].sensor_id = "GHOST"
    assert any("unknown sensor" in e for e in rec.validate())
    with pytest.raises(ValueError):
        NeuralRecording.from_dict(rec.to_dict())


def test_bids_dict_namespace():
    d = _mini_recording().to_bids_dict()
    assert "OpenNeuroModel" in d and d["OpenNeuroModel"]["version"] == "0.1"


def test_channels_from_tsv(tmp_path):
    tsv = tmp_path / "channels.tsv"
    tsv.write_text(
        "name\ttype\tunits\tstatus\tcal\tloc\n"
        "G2-A6-TAN\tMEGMAG\tfT\tgood\t1\t0,0,0.1,1,0,0,0,1,0,0,0,1\n"
        "G2-B7-RAD\tMEGMAG\tfT\tbad\t1\t\n"
        "STI 014\tSTIM\t\tgood\t1\t\n"
    )
    chans = channels_from_tsv(tsv)
    assert chans[0].name == "G2-A6-TAN" and chans[0].channel_type == "MEGMAG"
    assert chans[1].bad is True and chans[1].loc is None


def test_events_from_tsv(tmp_path):
    tsv = tmp_path / "events.tsv"
    tsv.write_text(
        "onset\tduration\ttrial_type\tmodality\tstim_file\n"
        "1.0\t0.5\taudio\taudio\tface.npy\n"
        "2.0\t0\trest\t\t\n"
    )
    events, stimuli = events_from_tsv(tsv)
    assert len(events) == 2 and events[0].type == "audio"
    assert len(stimuli) == 1 and stimuli[0].features_ref == "face.npy"


def test_participant_from_json(tmp_path):
    p = tmp_path / "participants.json"
    p.write_text(json.dumps({"sub-001": {"participant_id": "sub-001", "age": "30", "sex": "F"}}))
    pm = participant_from_json(p)
    assert pm.participant_id == "001" and pm.age == 30.0 and pm.sex == "F"


def test_transforms_from_coordsystem(tmp_path):
    p = tmp_path / "coordsystem.json"
    p.write_text(json.dumps({"Transformations": [
        {"from": "Head", "to": "MRI", "Matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
    ]}))
    trs = transforms_from_coordsystem(p)
    assert trs[0].from_frame == "unknown"  # 'Head' not in our frames -> mapped
    assert trs[0].native["from"] == "Head"  # native name preserved


@pytest.mark.skipif(
    not Path("data/ucl_opm_auditory/preprocessed/run-001/meta.json").exists(),
    reason="requires locally preprocessed UCL data (gitignored)")
def test_ucl_conversion():
    """Integration: real UCL preprocessing output -> schema."""
    rec = from_preprocessing_dir("data/ucl_opm_auditory/preprocessed/run-001",
                                 dataset_id="ucl_opm_auditory")
    assert rec.modality == "opm_meg"
    assert rec.sfreq == 200.0 and rec.n_times == 80976
    assert len(rec.channels) == 95
    assert len(rec.sensors) > 40          # ~43 dual-axis sensors + 8 refs
    assert any(s.axes for s in rec.sensors)  # TAN/RAD axes captured
    assert any(t.from_frame == "device" and t.to_frame == "head" for t in rec.transforms)
    assert len(rec.events) > 500          # stim events
    assert rec.validate() == []
    # serialization roundtrip on real data
    rec2 = NeuralRecording.from_dict(rec.to_dict())
    assert len(rec2.sensors) == len(rec.sensors)
