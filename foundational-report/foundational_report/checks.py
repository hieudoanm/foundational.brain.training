"""Signal QC checks over a preprocessed run directory."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _check(name, status, detail):
    return {"name": name, "status": status, "detail": detail}


def run_checks(run_dir: str | Path) -> list[dict]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    qc = meta.get("qc_processed", {}).get("signal", {})
    checks = []

    n_ch = meta.get("n_output_channels") or meta.get("n_channels", 0)
    checks.append(_check("channels_present", "ok" if n_ch > 0 else "fail",
                         f"{n_ch} output channels"))

    n_bads = len(meta.get("bads") or [])
    checks.append(_check("bad_channels", "warn" if n_bads else "ok",
                         f"{n_bads} bad channels marked"))

    frac_clip = qc.get("frac_abs_gt_20", 0.0)
    checks.append(_check("amplitude_clipping",
                         "fail" if frac_clip > 0.01 else ("warn" if frac_clip > 0 else "ok"),
                         f"frac |x|>20 = {frac_clip:.4g}, max |x| = {qc.get('max_abs', 0):.3g}"))

    frac_zero = qc.get("frac_zero", 0.0)
    checks.append(_check("flat_signal", "warn" if frac_zero > 0.05 else "ok",
                         f"frac exactly-zero samples = {frac_zero:.4g}"))

    win = meta.get("windows", {})
    covered = win.get("n_windows", 0) * win.get("window_s", 0)
    dur = meta.get("duration_s", 0)
    checks.append(_check("window_coverage",
                         "ok" if covered > 0 else "warn",
                         f"{win.get('n_windows', 0)} windows x {win.get('window_s', 0)} s "
                         f"= {covered:.0f} s of {dur:.0f} s recording"))

    n_events = len((meta.get("events") or {}).get("stim_events") or [])
    checks.append(_check("stim_events", "ok" if n_events else "warn",
                         f"{n_events} stimulus events recovered"))

    sfreq = meta.get("sfreq", 0)
    checks.append(_check("sfreq_recorded", "ok" if sfreq > 0 else "fail",
                         f"output sfreq = {sfreq} Hz (raw {meta.get('raw_sfreq', '?')} Hz)"))

    head = bool(meta.get("dev_head_t"))
    checks.append(_check("head_pose", "ok" if head else "warn",
                         "dev_head_t present" if head else "no head-pose channel"))
    return checks
