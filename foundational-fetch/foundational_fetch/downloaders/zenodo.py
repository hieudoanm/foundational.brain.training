"""Resolve Zenodo record files via the REST API."""

from __future__ import annotations

import typing as tp

import requests

from .base import RemoteFile

API = "https://zenodo.org/api/records/{record_id}"


def resolve_zenodo(entry: dict[str, tp.Any]) -> list[RemoteFile]:
    record_id = entry["download"]["record_id"]
    r = requests.get(API.format(record_id=record_id), timeout=60)
    r.raise_for_status()
    files = []
    for spec in r.json()["files"]:
        checksum = spec.get("checksum", "")
        algo, _, value = checksum.partition(":")
        files.append(
            RemoteFile(
                name=spec["key"],
                url=spec["links"]["self"],
                size_bytes=spec.get("size"),
                md5=value if algo == "md5" else None,
                sha256=value if algo == "sha256" else None,
            )
        )
    return files
