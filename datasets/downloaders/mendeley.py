"""Resolve Mendeley Data public dataset files via the public API."""

from __future__ import annotations

import typing as tp

import requests

from .base import RemoteFile

API = "https://data.mendeley.com/public-api/datasets/{dataset_id}"


def resolve_mendeley(entry: dict[str, tp.Any]) -> list[RemoteFile]:
    dataset_id = entry["download"]["dataset_id"]
    r = requests.get(API.format(dataset_id=dataset_id), timeout=60, headers={"User-Agent": "open-neuro-model/0.1"})
    r.raise_for_status()
    seen: set[tuple[str, str]] = set()
    files = []
    for spec in r.json()["files"]:
        details = spec["content_details"]
        # The listing can span published versions: dedupe identical files.
        key = (spec["filename"], details["sha256_hash"])
        if key in seen:
            continue
        seen.add(key)
        files.append(
            RemoteFile(
                name=spec["filename"],
                url=details["download_url"],
                size_bytes=details.get("size"),
                sha256=details.get("sha256_hash"),
            )
        )
    return files
