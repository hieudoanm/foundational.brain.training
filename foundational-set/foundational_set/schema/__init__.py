"""Neuroscience recording schema - modality-independent data contract.

Typed structures for neural recordings (OPM-MEG first; SQUID-MEG, EEG,
iEEG, fMRI, sMRI, fNIRS later). Independent of any model implementation.
See docs/RECORDING_SCHEMA.md.
"""

from .types import (
    ChannelMetadata, DatasetReference, Event, GeometrySeries, NeuralRecording,
    Orientation, ParticipantMetadata, Position, PreprocessingHistory,
    RecordingSession, SensorMetadata, SpatialTransform, Stimulus,
)

__all__ = [
    "ChannelMetadata", "DatasetReference", "Event", "GeometrySeries",
    "NeuralRecording", "Orientation", "ParticipantMetadata", "Position",
    "PreprocessingHistory", "RecordingSession", "SensorMetadata",
    "SpatialTransform", "Stimulus",
]
