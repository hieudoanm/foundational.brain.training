"""Event-alignment checks: are stimulus onsets sane relative to the recording?"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def check_alignment(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    events = (meta.get("events") or {}).get("stim_events") or []
    dur = float(meta.get("duration_s", 0))
    sfreq = float(meta.get("sfreq", 1))
    out = {"n_events": len(events), "status": "ok", "issues": []}
    if not events:
        out.update(status="warn", issues=["no stimulus events"])
        return out

    times = np.array([e["time_s"] for e in events], dtype=float)
    if times.min() < 0 or times.max() > dur:
        out["status"] = "fail"
        out["issues"].append(f"events outside [0, {dur:.1f}] s")
    isi = np.diff(np.sort(times))
    if len(isi) and isi.min() < 0.005:
        out["status"] = "warn"
        out["issues"].append(f"min inter-event interval {isi.min()*1000:.1f} ms (<5 ms)")
    ids = {}
    for e in events:
        ids[e.get("event_id")] = ids.get(e.get("event_id"), 0) + 1
    out["event_id_counts"] = {str(k): v for k, v in sorted(ids.items(), key=lambda x: str(x[0]))}
    out["first_event_s"] = float(times.min())
    out["last_event_s"] = float(times.max())
    out["median_isi_ms"] = float(np.median(isi) * 1000) if len(isi) else None
    return out
