"""Dataset discovery: query source APIs for candidate OPM-MEG foundational_fetch.

Used to (re)build the registry — each function returns the raw API payload
so registry entries stay evidence-based. Requires network; not used by the
validators or downloaders at runtime.
"""

from __future__ import annotations

import typing as tp

import requests

ZENODO_API = "https://zenodo.org/api/records/{record_id}"
MENDELEY_API = "https://data.mendeley.com/public-api/datasets/{dataset_id}"
OSF_FILE_API = "https://api.osf.io/v2/files/{guid}/"
OSF_NODE_API = "https://api.osf.io/v2/nodes/{node_id}/"


def zenodo_record(record_id: str) -> dict[str, tp.Any]:
    r = requests.get(ZENODO_API.format(record_id=record_id), timeout=60)
    r.raise_for_status()
    return r.json()


def mendeley_dataset(dataset_id: str) -> dict[str, tp.Any]:
    r = requests.get(
        MENDELEY_API.format(dataset_id=dataset_id),
        timeout=60,
        headers={"User-Agent": "open-neuro-model/0.1"},
    )
    r.raise_for_status()
    return r.json()


def osf_file(guid: str) -> dict[str, tp.Any]:
    r = requests.get(OSF_FILE_API.format(guid=guid), timeout=60)
    r.raise_for_status()
    return r.json()["data"]


def osf_node(node_id: str) -> dict[str, tp.Any]:
    r = requests.get(OSF_NODE_API.format(node_id=node_id), timeout=60)
    r.raise_for_status()
    return r.json()["data"]
