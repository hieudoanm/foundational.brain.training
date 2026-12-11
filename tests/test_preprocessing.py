"""Tests for the preprocessing pipeline on small synthetic recordings."""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest
import zarr

from foundational_set.config import FilterConfig, PreprocessConfig
from foundational_set import qc
from foundational_set.metadata import bad_channels_from_sidecar, split_channel_name
from foundational_set.pipeline import run_pipeline


def _make_raw(n_sensors=4, sfreq=200.0, n_times=1600, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"G2-{i:02d}-TAN" for i in range(n_sensors)]
    names += [f"G2-{i:02d}-RAD" for i in range(n_sensors)]
    names += ["REF1", "STI 014"]
    info = mne.create_info(
        ch_names=names, sfreq=sfreq,
        ch_types=["mag"] * (2 * n_sensors) + ["ref_meg", "stim"],
    )
    for i, ch in enumerate(info["chs"]):
        if ch["kind"] == 1:  # FIFFV_MEG_CH
            ch["loc"][:3] = [i * 10.0, 0, 50]
            ch["loc"][3:12] = np.eye(3).ravel()
            ch["coord_frame"] = 4  # FIFFV_COORD_HEAD
    data = rng.normal(0, 1e-13, (len(names), n_times))
    data[-2] = 1e-12
    data[-1] = 0
    data[-1, ::100] = 1
    return mne.io.RawArray(data, info)


def test_split_channel_name():
    assert split_channel_name("G2-A6-TAN") == ("G2-A6", "TAN")
    assert split_channel_name("REF1") == ("REF1", "")


def test_channel_qc_flags_flat():
    rng = np.random.default_rng(0)
    data = np.ones((4, 100))
    data[1] = rng.normal(size=100)
    data[2] = 0.0
    out = qc.channel_qc(data, ["a", "b", "c", "d"], 100.0)
    flags = {c["name"]: c["flag"] for c in out["channels"]}
    assert flags["a"] == "flat" and flags["c"] == "flat"


def test_interference_detects_line_freq():
    sfreq, n = 200.0, 4000
    t = np.arange(n) / sfreq
    data = np.stack([np.sin(2 * np.pi * 50 * t) + 0.01 * np.random.default_rng(0).normal(size=n)
                     for _ in range(3)])
    out = qc.interference_analysis(data, sfreq, line_freq=50.0)
    assert out["harmonics"][0]["freq_hz"] == 50.0
    assert out["harmonics"][0]["ratio_db"] > 10


def test_pipeline_roundtrip(tmp_path):
    raw = _make_raw()
    fif = tmp_path / "test_raw.fif"
    raw.save(fif, overwrite=True)
    cfg = PreprocessConfig(
        sfreq_target=100.0, window_s=1.0, patch_s=0.5,
        normalise=True, clip=20.0,
    )
    result = run_pipeline(fif, tmp_path / "out", cfg)
    assert result["n_channels"] == 10  # 8 mag + ref + stim
    assert result["sfreq"] == pytest.approx(100.0)
    assert (tmp_path / "out" / "meta.json").exists()
    arr = zarr.open_group(str(tmp_path / "out" / "signals.zarr"))["data"]
    assert arr.shape[0] == 10
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert meta["windows"]["n_windows"] >= 1
    steps = [s["step"] for s in meta["provenance"]]
    assert "ingest" in steps and "bandpass" in steps and "resample" in steps
    # stim channel values untouched by scaling (0/1 pattern preserved)
    stim_idx = meta["channel_names"].index("STI 014")
    stim = np.asarray(arr[stim_idx])
    assert set(np.unique(stim)).issubset({0.0, 1.0})


def test_pipeline_no_filter(tmp_path):
    raw = _make_raw(n_sensors=2)
    fif = tmp_path / "r.fif"
    raw.save(fif, overwrite=True)
    cfg = PreprocessConfig(sfreq_target=200.0, filter=FilterConfig(l_freq=None, h_freq=None, notch_freqs=()),
                           window_s=1.0)
    run_pipeline(fif, tmp_path / "out", cfg)
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    steps = [s["step"] for s in meta["provenance"]]
    assert "bandpass" not in steps and "notch" not in steps and "resample" not in steps


def test_bad_channels_from_sidecar():
    side = {"channels": {"rows": [
        {"name": "A", "status": "good"}, {"name": "B", "status": "bad"}]}}
    assert bad_channels_from_sidecar(side) == ["B"]


def test_config_from_yaml(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("sfreq_target: 100\nfilter:\n  l_freq: 1\n  h_freq: 40\n")
    cfg = PreprocessConfig.from_yaml(cfg_file)
    assert cfg.sfreq_target == 100.0
    assert cfg.filter.l_freq == 1.0 and cfg.filter.h_freq == 40.0
    assert cfg.filter.notch_freqs == (50.0, 60.0)  # default kept
