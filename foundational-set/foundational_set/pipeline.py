"""Preprocessing pipeline: raw recording -> Zarr signals + JSON metadata.

Every step is recorded in ``provenance``; nothing is dropped without a
logged reason (bad channels are marked, not interpolated; excluded channels
are listed in metadata).
"""

from __future__ import annotations

import datetime
import json
import logging
import re
import typing as tp
from pathlib import Path

import numpy as np

from . import denoise, ingest, qc
from .config import PreprocessConfig
from .metadata import build_metadata

LOGGER = logging.getLogger(__name__)

_MAG_TYPES = {"mag", "grad", "ref_meg"}


def _json_default(obj: tp.Any) -> tp.Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _ids_from_path(path: Path) -> dict[str, str | None]:
    text = str(path)

    def grab(pat: str) -> str | None:
        m = re.search(pat, text)
        return m.group(1) if m else None

    return {
        "participant_id": grab(r"sub-([A-Za-z0-9]+)"),
        "session_id": grab(r"ses-([A-Za-z0-9]+)"),
        "study_id": grab(r"task-([A-Za-z0-9]+)"),
        "run_id": grab(r"run-([A-Za-z0-9]+)"),
    }


def _robust_scale(data: np.ndarray, clip: float) -> tuple[np.ndarray, dict[str, tp.Any]]:
    """Per-channel median/IQR scaling."""
    med = np.median(data, axis=1, keepdims=True)
    q75, q25 = np.percentile(data, [75, 25], axis=1)
    iqr = (q75 - q25)[:, None]
    iqr[iqr == 0] = 1.0  # flat channel stays flat at 0 after centering
    scaled = (data - med) / iqr
    n_clipped = 0
    if clip > 0:
        n_clipped = int(np.count_nonzero(np.abs(scaled) > clip))
        scaled = np.clip(scaled, -clip, clip)
    return scaled.astype(np.float32), {
        "method": "median_iqr",
        "clip": clip,
        "n_values_clipped": n_clipped,
    }


def run_pipeline(raw_path: str | Path, out_dir: str | Path, config: PreprocessConfig | None = None) -> dict[str, tp.Any]:
    """Run the full pipeline and write ``signals.zarr`` + ``meta.json``."""
    import mne

    config = config or PreprocessConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance: list[dict[str, tp.Any]] = []

    def step(name: str, **params: tp.Any) -> None:
        provenance.append({"step": name, "params": params,
                           "at": datetime.datetime.now(datetime.timezone.utc).isoformat()})

    raw = ingest.load_raw(raw_path, preload=config.preload)
    step("ingest", path=str(raw_path), sfreq=raw.info["sfreq"], n_channels=len(raw.ch_names))

    source = Path(getattr(raw, "_preprocessing_source", str(raw_path)))
    meta = build_metadata(raw, source if source.suffix == ".bin" else None)
    side_bads = meta.pop("sidecar_bads", [])
    new_bads = [b for b in side_bads if b in raw.ch_names and b not in raw.info["bads"]]
    if new_bads:
        raw.info["bads"] = list(raw.info["bads"]) + new_bads
        step("mark_bads_from_sidecar", channels=new_bads)

    types = raw.get_channel_types()
    meg_idx = [i for i, t in enumerate(types) if t in {"mag", "grad"}]
    mag_mask = np.array([t in _MAG_TYPES for t in types], dtype=bool)

    # --- QC on raw (meg channels only) ---
    if meg_idx and config.preload:
        qc_raw = qc.channel_qc(raw.get_data(picks=meg_idx),
                               [raw.ch_names[i] for i in meg_idx], raw.info["sfreq"])
        meta["qc_raw"] = {
            "channels": qc_raw,
            "signal": qc.signal_qc(raw.get_data(picks=meg_idx), raw.info["sfreq"]),
            "interference": qc.interference_analysis(
                raw.get_data(picks=meg_idx[: min(20, len(meg_idx))]),
                raw.info["sfreq"], _line_freq(meta)),
        }
        step("qc_raw", n_flat=qc_raw["n_flat"], n_outliers=qc_raw["n_outliers"])

    # --- optional denoising ---
    if config.denoise.reference_regression:
        rec = denoise.apply_reference_regression(
            raw, ref_fmax_hz=config.denoise.reference_fmax_hz)
        step("reference_regression", **rec)
    if config.denoise.hfc:
        rec = denoise.apply_hfc(raw, order=config.denoise.hfc_order,
                                accuracy=config.denoise.hfc_accuracy)
        step("hfc", **rec)

    # --- filter / notch / resample ---
    f = config.filter
    if f is not None and (f.l_freq is not None or f.h_freq is not None):
        raw.filter(f.l_freq, f.h_freq, verbose="error")
        step("bandpass", l_freq=f.l_freq, h_freq=f.h_freq)
    if f is not None and f.notch_freqs:
        raw.notch_filter(f.notch_freqs, notch_widths=f.notch_width, verbose="error")
        step("notch", freqs=list(f.notch_freqs), width_hz=f.notch_width)
    if raw.info["sfreq"] != config.sfreq_target:
        step("resample", from_hz=raw.info["sfreq"], to_hz=config.sfreq_target)
        raw.resample(config.sfreq_target, verbose="error")

    data = raw.get_data()
    sfreq = raw.info["sfreq"]

    # --- normalise + clip (magnetic channels only; stim/eeg untouched) ---
    if config.normalise:
        scaled, rec = _robust_scale(data[mag_mask], config.clip)
        data = data.copy()
        data[mag_mask] = scaled
        step("normalise", **rec, channels="mag/grad/ref_meg only")

    # keep only wanted channels
    keep = [i for i, t in enumerate(types) if t in _MAG_TYPES or config.keep_non_meg]
    dropped = [raw.ch_names[i] for i in range(len(types)) if i not in keep]
    if dropped:
        step("drop_channels", channels=dropped, reason="keep_non_meg=False")
    data = data[keep].astype(np.float32)
    kept_names = [raw.ch_names[i] for i in keep]
    kept_types = [types[i] for i in keep]

    # --- events ---
    events = _events(raw, sfreq)

    # --- window bookkeeping (signals stay full-length; model chunks later) ---
    n_times = data.shape[1]
    win_n = int(config.window_s * sfreq)
    meta["windows"] = {
        "window_s": config.window_s, "patch_s": config.patch_s,
        "samples_per_window": win_n,
        "samples_per_patch": int(config.patch_s * sfreq),
        "n_windows": n_times // win_n,
        "n_times": int(n_times),
    }

    proc_idx = [i for i, t in enumerate(kept_types) if t in {"mag", "grad"}]
    meta["qc_processed"] = {
        "signal": qc.signal_qc(data[proc_idx] if proc_idx else data, sfreq),
    }

    # --- write ---
    import zarr

    zpath = out_dir / "signals.zarr"
    group = zarr.open_group(str(zpath), mode="w")
    arr = group.create_array(
        "data", shape=data.shape,
        chunks=(min(256, data.shape[0]), min(1_000_000, data.shape[1])),
        dtype="float32",
    )
    arr[:] = data
    arr.attrs["sfreq"] = sfreq

    meta.update(
        {
            "sfreq": float(sfreq),
            "raw_sfreq": float(meta.get("sfreq", sfreq)),
            "output_sfreq": float(sfreq),
            "n_output_channels": int(data.shape[0]),
            "channel_names": kept_names,
            "channel_types": kept_types,
            "dropped_channels": dropped,
            "events": events,
            "ids": _ids_from_path(Path(raw_path)),
            "provenance": provenance,
            "config": config.provenance_dict(),
        }
    )
    # OptiTrack/Motive head-motion sidecar (BIDS mot/ dir, if present)
    base = Path(raw_path)
    base = base if base.is_dir() else base.parent
    mot_dir = base.parent / "mot" if (base.parent / "mot").is_dir() \
        else base / "mot"
    if mot_dir.is_dir():
        mots = sorted(mot_dir.glob("*_eul_world.csv")) or             sorted(mot_dir.glob("*.csv"))
        if mots:
            from .motion import parse_motive_csv, save_motion
            motion = parse_motive_csv(mots[0])
            save_motion(out_dir / "motion.npz", motion)
            meta["motion"] = {"file": mots[0].name,
                              "rigid_body": motion["rigid_body"],
                              "frame_rate_hz": motion["frame_rate_hz"],
                              "n_frames": int(len(motion["time_s"])),
                              "coordinate_space": motion["coordinate_space"]}
            step("motion", file=mots[0].name,
                 body=motion["rigid_body"], hz=motion["frame_rate_hz"])

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return {"out_dir": str(out_dir), "n_channels": int(data.shape[0]),
            "n_times": int(n_times), "sfreq": float(sfreq)}


def _line_freq(meta: dict[str, tp.Any]) -> float | None:
    fields = meta.get("sidecars", {}).get("meg", {}).get("fields", {})
    try:
        return float(fields["PowerLineFrequency"])
    except (KeyError, TypeError, ValueError):
        return None


def _events(raw, sfreq: float) -> dict[str, tp.Any]:
    """Events from annotations + stim channel."""
    out: dict[str, tp.Any] = {
        "annotations": [
            {"onset": float(a["onset"] if isinstance(a, dict) else a.onset),
             "duration": float(a["duration"] if isinstance(a, dict) else a.duration),
             "description": str(a["description"] if isinstance(a, dict) else a.description)}
            for a in (raw.annotations or [])[:500]
        ],
        "stim_events": [],
    }
    try:
        events = _find_events(raw)
        out["stim_events"] = [
            {"sample": int(e[0]), "time_s": float(e[0] / sfreq), "event_id": int(e[2])}
            for e in events[:1000]
        ]
        out["n_stim_events"] = int(events.shape[0])
    except Exception as exc:  # noqa: BLE001
        out["stim_events_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _find_events(raw):
    import mne

    return mne.find_events(raw, verbose="error")
