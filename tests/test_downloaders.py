import hashlib
import http.server
import json
import threading
from pathlib import Path

import pytest

from foundational_fetch.downloaders.base import (
    ConsentRequired,
    DownloadError,
    RemoteFile,
    check_consent,
    fetch_all,
    fetch_file,
)


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal Range support so resume paths are exercised."""

    def send_head(self):
        rng = self.headers.get("Range")
        if not rng:
            return super().send_head()
        path = self.translate_path(self.path)
        start = int(rng.split("=")[1].split("-")[0])
        size = Path(path).stat().st_size
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.send_header("Content-Length", str(size - start))
        self.end_headers()
        f = open(path, "rb")
        f.seek(start)
        return f


@pytest.fixture()
def http_root(tmp_path):
    """Serve tmp_path over HTTP on an ephemeral port (with Range support)."""
    handler = lambda *a, **k: _RangeHandler(*a, directory=str(tmp_path), **k)  # noqa: E731
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", tmp_path
    server.shutdown()


def _payload(n: int = 100_000) -> bytes:
    return (b"opm-meg-test-data" * (n // 16 + 1))[:n]


def test_fetch_file_downloads_and_verifies(http_root):
    base, root = http_root
    payload = _payload()
    (root / "a.bin").write_bytes(payload)
    remote = RemoteFile(
        name="a.bin",
        url=f"{base}/a.bin",
        size_bytes=len(payload),
        md5=hashlib.md5(payload).hexdigest(),
    )
    dest = root / "out"
    result = fetch_file(remote, dest)
    assert result is not None and result.checksum_ok is True
    assert (dest / "a.bin").read_bytes() == payload
    assert not (dest / "a.bin.part").exists()


def test_fetch_file_checksum_mismatch_raises(http_root):
    base, root = http_root
    (root / "b.bin").write_bytes(b"data")
    remote = RemoteFile(name="b.bin", url=f"{base}/b.bin", md5="0" * 32)
    with pytest.raises(DownloadError, match="checksum"):
        fetch_file(remote, root / "out")
    assert not (root / "out" / "b.bin").exists()


def test_fetch_file_size_mismatch_raises(http_root):
    base, root = http_root
    (root / "c.bin").write_bytes(b"short")
    remote = RemoteFile(name="c.bin", url=f"{base}/c.bin", size_bytes=999)
    with pytest.raises(DownloadError, match="size mismatch"):
        fetch_file(remote, root / "out")


def test_fetch_file_resume_from_part(http_root):
    base, root = http_root
    payload = _payload(50_000)
    (root / "d.bin").write_bytes(payload)
    remote = RemoteFile(name="d.bin", url=f"{base}/d.bin", size_bytes=len(payload))
    dest = root / "out"
    dest.mkdir()
    # simulate a partial download
    (dest / "d.bin.part").write_bytes(payload[:20_000])
    result = fetch_file(remote, dest)
    assert result is not None and result.resumed is True
    assert (dest / "d.bin").read_bytes() == payload


def test_dry_run_fetches_nothing(http_root):
    base, root = http_root
    remote = RemoteFile(name="e.bin", url=f"{base}/e.bin", size_bytes=10)
    assert fetch_file(remote, root / "out", dry_run=True) is None
    assert not (root / "out").exists()


def test_consent_gate():
    big = RemoteFile(name="big", url="http://x", size_bytes=6 * 1024**3)
    with pytest.raises(ConsentRequired):
        check_consent([big], assume_yes=False)
    assert check_consent([big], assume_yes=True) == 6 * 1024**3
    small = RemoteFile(name="s", url="http://x", size_bytes=10)
    assert check_consent([small], assume_yes=False) == 10


def test_fetch_all_writes_manifest(http_root):
    base, root = http_root
    payload = _payload(10_000)
    (root / "f.bin").write_bytes(payload)
    files = [RemoteFile(name="f.bin", url=f"{base}/f.bin", size_bytes=len(payload))]
    results = fetch_all("test_ds", files, root / "data")
    assert len(results) == 1
    manifest = json.loads((root.parent / "manifests" / "test_ds.json").read_text()) if False else None
    # manifest dir is fixed inside the package; check via write_manifest path
    from foundational_fetch.downloaders.base import MANIFEST_DIR

    manifest = json.loads((MANIFEST_DIR / "test_ds.json").read_text())
    assert manifest["dataset_id"] == "test_ds"
    assert manifest["files"][0]["size_bytes"] == len(payload)
