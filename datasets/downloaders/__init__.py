"""Dataset downloaders: resumable, checksummed, manifest-recording.

Every downloader reduces to a list of :class:`RemoteFile` resolved from the
registry entry; :func:`fetch_all` performs the actual transfer with:

- HTTP Range resume into ``<name>.part`` files (no partial overwrites of
  completed files),
- md5/sha256 verification when the source publishes one,
- size verification when only a size is known,
- a JSON manifest per dataset under ``datasets/manifests/``,
- a dry-run mode that lists files and sizes without touching the network
  body,
- a consent gate for datasets larger than ``LARGE_DOWNLOAD_BYTES``.
"""

from .base import (
    ConsentRequired,
    DownloadError,
    RemoteFile,
    fetch_all,
    resolve_files,
)

__all__ = [
    "ConsentRequired",
    "DownloadError",
    "RemoteFile",
    "fetch_all",
    "resolve_files",
]
