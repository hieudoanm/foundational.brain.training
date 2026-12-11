"""Load and validate ``datasets/registry/datasets.yaml``.

The registry is the single source of truth for public OPM-MEG foundational_fetch.
Every entry must carry the full field set; missing knowledge is recorded as
the literal string ``"unknown"`` — never guessed, never omitted.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REGISTRY_PATH = Path(__file__).resolve().parent / "datasets.yaml"

#: Fields every registry entry must define (prompt 02 requirements).
REQUIRED_FIELDS = (
    "id",
    "title",
    "doi",
    "source_url",
    "publication",
    "licence",
    "modality",
    "participants",
    "sessions",
    "recording_duration",
    "sampling_frequency_hz",
    "channel_count",
    "sensor_types",
    "sensor_geometry",
    "coordinate_systems",
    "sensor_orientation",
    "events",
    "stimulus_availability",
    "mri_availability",
    "native_formats",
    "bids_compatibility",
    "download",
    "download_status",
    "validation_status",
)

VALID_DOWNLOAD_METHODS = {"zenodo", "mendeley", "osf", "atr", "mne", "manual"}
VALID_DOWNLOAD_STATUS = {"available", "downloaded", "restricted", "unavailable", "unknown"}
VALID_VALIDATION_STATUS = {"not_validated", "validated", "failed", "partial"}

#: Datasets whose full download exceeds this need explicit consent.
LARGE_DOWNLOAD_BYTES = 5 * 1024**3  # 5 GiB


class RegistryError(ValueError):
    """Raised when the registry file is malformed."""


def registry_path() -> Path:
    return REGISTRY_PATH


def load_registry(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and schema-check the registry. Returns a deep copy."""
    path = Path(path) if path else REGISTRY_PATH
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise RegistryError(f"{path}: top level must be a list of datasets")
    errors: list[str] = []
    seen: set[str] = set()
    for i, entry in enumerate(data):
        where = entry.get("id", f"entry[{i}]") if isinstance(entry, dict) else f"entry[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{where}: not a mapping")
            continue
        missing = [k for k in REQUIRED_FIELDS if k not in entry]
        if missing:
            errors.append(f"{where}: missing fields {missing}")
        if entry.get("id") in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(entry.get("id"))
        download = entry.get("download") or {}
        if download.get("method") not in VALID_DOWNLOAD_METHODS:
            errors.append(f"{where}: download.method {download.get('method')!r} invalid")
        if entry.get("download_status") not in VALID_DOWNLOAD_STATUS:
            errors.append(f"{where}: download_status invalid")
        if entry.get("validation_status") not in VALID_VALIDATION_STATUS:
            errors.append(f"{where}: validation_status invalid")
        if not entry.get("licence"):
            errors.append(f"{where}: licence must be set (use 'unknown' if unstated)")
    if errors:
        raise RegistryError("\n".join(errors))
    return copy.deepcopy(data)


def iter_datasets(path: Path | str | None = None):
    for entry in load_registry(path):
        yield entry


def get_dataset(dataset_id: str, path: Path | str | None = None) -> dict[str, Any]:
    for entry in load_registry(path):
        if entry["id"] == dataset_id:
            return entry
    raise RegistryError(f"no dataset with id {dataset_id!r}")
