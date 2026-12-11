"""Shared download machinery: resolve registry entries to remote files,
then fetch them resumably with checksum verification and manifests."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path

import requests

from ..registry.loader import LARGE_DOWNLOAD_BYTES

LOGGER = logging.getLogger(__name__)

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"
CHUNK = 8 * 1024 * 1024
MAX_RETRIES = 4


class DownloadError(RuntimeError):
    pass


class ConsentRequired(RuntimeError):
    """Raised when a large download is attempted without ``assume_yes``."""


@dataclass(frozen=True)
class RemoteFile:
    """One downloadable artefact."""

    name: str  # relative path inside the dataset folder
    url: str
    size_bytes: int | None = None
    md5: str | None = None
    sha256: str | None = None
    role: str = "data"


@dataclass
class FetchResult:
    path: Path
    size_bytes: int
    checksum_ok: bool | None  # None = no checksum published
    resumed: bool = False


def _hash_file(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _verify(path: Path, remote: RemoteFile) -> bool | None:
    """Return True/False when a checksum exists, else None (size checked by caller)."""
    if remote.md5 and _hash_file(path, "md5") != remote.md5.lower():
        return False
    if remote.sha256 and _hash_file(path, "sha256") != remote.sha256.lower():
        return False
    if remote.md5 or remote.sha256:
        return True
    return None


def _open_stream(session: requests.Session, url: str, headers: dict):
    """GET with stream=True; on 403 retry via cloudscraper (Cloudflare-
    protected hosts like data.mendeley.com challenge plain clients)."""
    r = session.get(url, headers=headers, stream=True, timeout=60)
    if r.status_code == 403:
        try:
            import cloudscraper
            r.close()
            r = cloudscraper.create_scraper().get(
                url, headers=headers, stream=True, timeout=60)
        except ImportError:
            pass
    return r


def fetch_file(
    remote: RemoteFile,
    dest_dir: Path,
    session: requests.Session | None = None,
    *,
    dry_run: bool = False,
    resume: bool = True,
) -> FetchResult | None:
    """Download one file. Returns None in dry-run mode."""
    dest = dest_dir / remote.name
    LOGGER.info("fetch %s (%s bytes)", remote.name,
                remote.size_bytes if remote.size_bytes is not None else "?")
    if dry_run:
        LOGGER.info("[dry-run] would fetch %s (%s bytes) -> %s", remote.url, remote.size_bytes, dest)
        return None
    if dest.exists() and (remote.size_bytes is None
                          or dest.stat().st_size == remote.size_bytes):
        LOGGER.info("skip %s (already downloaded)", remote.name)
        return FetchResult(path=dest, size_bytes=dest.stat().st_size,
                           checksum_ok=None, resumed=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    session = session or requests.Session()
    headers = {}
    offset = 0
    if resume and part.exists() and (remote.size_bytes is None or part.stat().st_size < remote.size_bytes):
        offset = part.stat().st_size
        headers["Range"] = f"bytes={offset}-"

    for attempt in range(MAX_RETRIES):
        try:
            with _open_stream(session, remote.url, headers) as r:
                if offset and r.status_code == 200:
                    offset = 0  # server ignored Range: restart
                    headers = {}
                r.raise_for_status()
                mode = "ab" if offset else "wb"
                with open(part, mode) as f:
                    for block in r.iter_content(CHUNK):
                        f.write(block)
                break
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES - 1:
                raise DownloadError(f"{remote.name}: {exc}") from exc
            time.sleep(2**attempt)
    else:  # pragma: no cover
        raise DownloadError(f"{remote.name}: retries exhausted")

    size = part.stat().st_size
    if remote.size_bytes is not None and size != remote.size_bytes:
        raise DownloadError(
            f"{remote.name}: size mismatch: got {size}, expected {remote.size_bytes}"
        )
    checksum_ok = _verify(part, remote)
    if checksum_ok is False:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{remote.name}: checksum mismatch")
    resumed = offset > 0
    part.rename(dest)
    LOGGER.info("done %s: %d bytes%s", remote.name, size,
                " (resumed)" if resumed else "")
    return FetchResult(path=dest, size_bytes=size, checksum_ok=checksum_ok, resumed=resumed)


def estimate_size(files: list[RemoteFile]) -> int | None:
    """Total bytes when every file has a known size, else None."""
    if all(f.size_bytes is not None for f in files):
        return sum(f.size_bytes or 0 for f in files)
    return None


def check_consent(files: list[RemoteFile], assume_yes: bool) -> int | None:
    """Return total size; raise ConsentRequired for large downloads."""
    total = estimate_size(files)
    if total is not None and total > LARGE_DOWNLOAD_BYTES and not assume_yes:
        raise ConsentRequired(
            f"dataset is {total / 1024**3:.1f} GiB (> {LARGE_DOWNLOAD_BYTES / 1024**3:.0f} GiB); "
            "re-run with assume_yes=True / --yes to confirm"
        )
    return total


def write_manifest(dataset_id: str, files: list[RemoteFile], results: list[FetchResult]) -> Path:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    path = MANIFEST_DIR / f"{dataset_id}.json"
    payload = {
        "dataset_id": dataset_id,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": [
            {
                "name": r.path.name,
                "size_bytes": r.size_bytes,
                "checksum_ok": r.checksum_ok,
                "resumed": r.resumed,
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def fetch_all(
    dataset_id: str,
    files: list[RemoteFile],
    dest_dir: Path,
    *,
    dry_run: bool = False,
    assume_yes: bool = False,
    session: requests.Session | None = None,
) -> list[FetchResult]:
    """Consent-check, fetch every file, write the manifest."""
    if dry_run:
        check_consent(files, assume_yes=True)  # size reported, nothing fetched
        for f in files:
            fetch_file(f, dest_dir, session, dry_run=True)
        return []
    check_consent(files, assume_yes)
    results = [
        r
        for r in (fetch_file(f, dest_dir, session) for f in files)
        if r is not None
    ]
    write_manifest(dataset_id, files, results)
    return results


def resolve_files(entry: dict[str, tp.Any]) -> list[RemoteFile]:
    """Dispatch on ``download.method`` to the source-specific resolver."""
    method = entry["download"]["method"]
    if method == "zenodo":
        from .zenodo import resolve_zenodo

        return resolve_zenodo(entry)
    if method == "mendeley":
        from .mendeley import resolve_mendeley

        return resolve_mendeley(entry)
    if method in {"osf", "atr", "manual"}:
        return _resolve_static(entry)
    if method == "mne":
        from .mne import resolve_mne

        return resolve_mne(entry)
    raise DownloadError(f"unknown download method {method!r}")


def _resolve_static(entry: dict[str, tp.Any]) -> list[RemoteFile]:
    """Registry entries that already spell out url + checksums."""
    dl = entry["download"]
    files: list[RemoteFile] = []
    if dl.get("files"):
        for spec in dl["files"]:
            url = spec.get("url") or dl.get("base_url", "") + spec["name"]
            size = spec.get("size_bytes")
            files.append(
                RemoteFile(
                    name=spec["name"],
                    url=url,
                    size_bytes=size if isinstance(size, int) else None,
                    md5=spec.get("md5"),
                    sha256=spec.get("sha256"),
                    role=spec.get("role", "data"),
                )
            )
    elif dl.get("file"):
        files.append(
            RemoteFile(
                name=dl["file"],
                url=entry["source_url"],
                size_bytes=dl.get("size_bytes"),
                md5=dl.get("md5"),
                sha256=dl.get("sha256"),
            )
        )
    else:
        raise DownloadError(f"{entry['id']}: download block lists no files")
    return files
