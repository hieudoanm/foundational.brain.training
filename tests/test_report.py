import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from foundational_report.checks import run_checks
from foundational_report.alignment import check_alignment
from foundational_report.decode import evoked_response
from foundational_report.report import build_record, render_html, write_report


def _make_run(tmp_path, n_ch=8, n_times=4000, sfreq=200.0, n_events=10):
    d = tmp_path / "run-001"
    d.mkdir()
    rng = np.random.default_rng(0)
    # evoked bump after each event so the probe has something to find
    data = rng.normal(0, 1, (n_ch, n_times)).astype("float32")
    events = []
    for i in range(n_events):
        c = int((i + 1) * n_times / (n_events + 1))
        data[:, c:c + int(0.1 * sfreq)] += 3.0
        events.append({"sample": c, "time_s": c / sfreq, "event_id": 1})
    g = zarr.open_group(str(d / "signals.zarr"), mode="w")
    g.create_array("data", data=data, chunks=(n_ch, 1000))
    meta = {
        "n_channels": n_ch, "n_output_channels": n_ch,
        "sfreq": sfreq, "raw_sfreq": sfreq, "duration_s": n_times / sfreq,
        "bads": [], "dev_head_t": True,
        "windows": {"window_s": 2.0, "n_windows": n_times / sfreq / 2},
        "events": {"stim_events": events},
        "qc_processed": {"signal": {"frac_abs_gt_20": 0.0, "max_abs": 5.0,
                                   "frac_zero": 0.0}},
        "ids": {"participant_id": "001"},
    }
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def test_checks_all_ok(tmp_path):
    checks = run_checks(_make_run(tmp_path))
    assert all(c["status"] == "ok" for c in checks), checks


def test_checks_flag_clipping(tmp_path):
    d = _make_run(tmp_path)
    m = json.loads((d / "meta.json").read_text())
    m["qc_processed"]["signal"]["frac_abs_gt_20"] = 0.5
    (d / "meta.json").write_text(json.dumps(m))
    clip = [c for c in run_checks(d) if c["name"] == "amplitude_clipping"][0]
    assert clip["status"] == "fail"


def test_alignment_counts(tmp_path):
    al = check_alignment(_make_run(tmp_path))
    assert al["status"] == "ok" and al["n_events"] == 10


def test_evoked_response_finds_signal(tmp_path):
    dec = evoked_response(_make_run(tmp_path))
    assert dec["status"] == "ok"
    assert dec["evoked_snr"] > 1.0


def test_report_files(tmp_path):
    d = _make_run(tmp_path)
    rec = write_report(d, tmp_path / "r.html", tmp_path / "r.json")
    html = (tmp_path / "r.html").read_text()
    assert "<html" in html and "Signal checks" in html
    assert json.loads((tmp_path / "r.json").read_text())["run"] == "run-001"
