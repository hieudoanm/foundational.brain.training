import numpy as np
import pytest

mne = pytest.importorskip("mne")

from foundational_fetch.validators.inspect import inspect_file, validate_dataset


def _write_fif(path, sfreq=200.0, n_channels=8, n_times=400):
    info = mne.create_info(
        ch_names=[f"MEG{ i:03d}" for i in range(1, n_channels + 1)],
        sfreq=sfreq,
        ch_types="mag",
    )
    # give channels a plausible loc so geometry checks see data
    for ch in info["chs"]:
        ch["loc"] = np.zeros(12)
        ch["loc"][:3] = np.random.default_rng(0).normal(size=3) * 0.1
        ch["loc"][9:12] = [0, 0, 1.0]
    data = np.random.default_rng(1).normal(size=(n_channels, n_times))
    raw = mne.io.RawArray(data, info)
    raw.save(path, overwrite=True)
    return path


def test_inspect_file_reads_fif(tmp_path):
    f = _write_fif(tmp_path / "sub-01_task-test_run-01_meg.fif")
    report = inspect_file(f)
    assert report["readable"] is True
    assert report["sfreq"] == pytest.approx(200.0)
    assert report["n_channels"] == 8
    assert report["duration_s"] == pytest.approx(2.0)
    assert report["channel_types"].get("mag") == 8
    assert report["sensor_geometry"]["channels_with_full_orient"] == 8


def test_inspect_file_reports_unreadable(tmp_path):
    bad = tmp_path / "broken.fif"
    bad.write_bytes(b"not a fif")
    report = inspect_file(bad)
    assert report["readable"] is False
    assert report["errors"]


def test_validate_dataset_summary(tmp_path):
    _write_fif(tmp_path / "a_meg.fif", sfreq=100.0, n_channels=4, n_times=1000)
    _write_fif(tmp_path / "b_meg.fif", sfreq=100.0, n_channels=4, n_times=1000)
    (tmp_path / "notes.txt").write_text("ignored")
    (tmp_path / "archive.zip").write_bytes(b"PK\x03\x04fake")
    report = validate_dataset(tmp_path, "fixture")
    s = report["summary"]
    assert s["dataset_id"] == "fixture"
    assert s["n_files_found"] == 2
    assert s["n_readable"] == 2
    assert s["n_failed"] == 0
    assert s["n_archives_unextracted"] == 1
    assert s["sfreqs_hz"] == [100.0]
    assert s["channel_counts"] == [4]
    assert s["channel_type_totals"].get("mag") == 8
