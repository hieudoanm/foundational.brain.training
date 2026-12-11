"""Dataset validation: inspect actual downloaded files with MNE.

For every recording file under a dataset directory we open it read-only and
report integrity, readability, sampling rate, channels, types, sensor
metadata, events, duration, coordinate info and missing metadata. Output is
a JSON report plus a console summary; nothing is modified.
"""

from __future__ import annotations

import json
import logging
import typing as tp
from pathlib import Path

LOGGER = logging.getLogger(__name__)

#: Extensions MNE can open directly, plus containers we flag separately.
RECORDING_SUFFIXES = {
    ".fif", ".fif.gz", ".con", ".cnt", ".edf", ".bdf", ".vhdr", ".set",
    ".ds", ".bin", ".gdf", ".egi", ".bti", ".4d", ".kdf", ".pdf", ".mat",
}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar"}
#: Suffixes that are recordings only with a sibling header/sidecar.
AMBIGUOUS_SUFFIXES = {".bin", ".dat", ".mat", ".pdf"}


def iter_files(root: Path) -> tp.Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def _is_probable_recording(path: Path) -> bool:
    name = path.name.lower()
    suffixes = {s.lower() for s in path.suffixes}
    if suffixes & ARCHIVE_SUFFIXES:
        return False
    if "." not in name:
        return False  # e.g. CTF .ds directories are handled by suffix check below
    if path.suffix.lower() in {".ds"} or name.endswith(".ds"):
        return True
    if path.suffix.lower() in AMBIGUOUS_SUFFIXES:
        # .bin/.mat/.pdf need a sibling marker to count as recordings
        sib = {p.name.lower() for p in path.parent.iterdir()}
        if path.suffix.lower() == ".bin" and (
            any(s.endswith("_meg.json") or s.endswith(".json") for s in sib)
            or any("channels.tsv" in s for s in sib)
        ):
            return True
        if path.suffix.lower() == ".dat" and any(
            s.endswith("_read_info.txt") or s.endswith("_meg.json")
            for s in sib
        ):
            return True
        return False
    return path.suffix.lower() in RECORDING_SUFFIXES


def inspect_file(path: Path) -> dict[str, tp.Any]:
    """Open one recording read-only and extract validation fields."""
    import mne

    report: dict[str, tp.Any] = {
        "file": str(path),
        "readable": False,
        "errors": [],
    }
    try:
        raw = mne.io.read_raw(path, preload=False, verbose="error")
    except Exception as exc:  # noqa: BLE001 - report any reader failure
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        return report

    report["readable"] = True
    info = raw.info
    report.update(
        {
            "format": info.get("format", type(raw).__name__),
            "sfreq": info["sfreq"],
            "n_times": raw.n_times,
            "duration_s": raw.n_times / info["sfreq"],
            "n_channels": len(info["ch_names"]),
            "channel_names": info["ch_names"][:50],
            "channel_names_truncated": len(info["ch_names"]) > 50,
            "channel_types": _count_types(info),
            "meas_date": str(info.get("meas_date")),
            "dev_head_t": info.get("dev_head_t") is not None,
            "dig_points": len(info.get("dig") or []),
            "n_annotations": len(raw.annotations or []),
            "events": _events_summary(raw),
            "sensor_geometry": _geometry_summary(raw),
        }
    )
    raw.close()
    return report


def _count_types(info) -> dict[str, int]:
    """Channel counts per MNE type via ``mne.pick_types`` selectors."""
    import mne

    selectors = {
        "mag": dict(meg="mag"),
        "grad": dict(meg="grad"),
        "ref_meg": dict(ref_meg=True),
        "eeg": dict(eeg=True),
        "ecog": dict(ecog=True),
        "seeg": dict(seeg=True),
        "dbs": dict(dbs=True),
        "eog": dict(eog=True),
        "ecg": dict(ecg=True),
        "emg": dict(emg=True),
        "fnirs": dict(fnirs=True),
        "misc": dict(misc=True),
        "stim": dict(stim=True),
        "exci": dict(exci=True),
        "ias": dict(ias=True),
        "syst": dict(syst=True),
        "chpi": dict(chpi=True),
        "gsr": dict(gsr=True),
        "bio": dict(bio=True),
        "temperature": dict(temperature=True),
        "eyetrack": dict(eyetrack=True),
        "resp": dict(resp=True),
    }
    counts: dict[str, int] = {}
    counted: set[int] = set()
    for name, kwargs in selectors.items():
        idx = mne.pick_types(info, exclude=[], **kwargs)
        new = [int(i) for i in idx if int(i) not in counted]
        counted.update(int(i) for i in idx)
        if new:
            counts[name] = counts.get(name, 0) + len(new)
    # anything left (e.g. custom kinds) as "other"
    n_other = len(info["chs"]) - len(counted)
    if n_other:
        counts["other"] = n_other
    return counts


def _events_summary(raw) -> dict[str, tp.Any]:
    """Annotation/event counts without decoding every event."""
    import mne

    out: dict[str, tp.Any] = {"n_annotations": len(raw.annotations or [])}
    if raw.annotations is not None and len(raw.annotations):
        out["annotation_desc"] = sorted({str(d) for d in raw.annotations.description})[:20]
    try:
        events = mne.find_events(raw, verbose="error")
        out["n_events"] = int(events.shape[0])
        if events.shape[0]:
            import numpy as np

            out["event_ids"] = sorted(int(v) for v in np.unique(events[:, 2]))[:50]
    except Exception as exc:  # noqa: BLE001
        out["events_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _geometry_summary(raw) -> dict[str, tp.Any]:
    """Fraction of channels with finite 3D loc and coil orientation."""
    import numpy as np

    locs = []
    for ch in raw.info["chs"]:
        loc = np.asarray(ch.get("loc", np.full(12, np.nan)), dtype=float)
        locs.append(loc)
    if not locs:
        return {"channels_with_loc": 0}
    arr = np.stack(locs)
    has_pos = np.isfinite(arr[:, :3]).all(axis=1).sum()
    has_orient = np.isfinite(arr[:, 3:12]).all(axis=1).sum()
    return {
        "channels_with_loc": int(has_pos),
        "channels_with_full_orient": int(has_orient),
        "loc_frame": "device->head via dev_head_t" if raw.info.get("dev_head_t") is not None else "no dev_head_t",
    }


def validate_dataset(root: Path, dataset_id: str | None = None) -> dict[str, tp.Any]:
    """Inspect every probable recording file under ``root``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    files = [p for p in iter_files(root) if _is_probable_recording(p)]
    reports = [inspect_file(p) for p in files]
    archives = [str(p.relative_to(root)) for p in iter_files(root) if p.suffix.lower() in ARCHIVE_SUFFIXES]
    readable = [r for r in reports if r["readable"]]
    summary = {
        "dataset_id": dataset_id or root.name,
        "root": str(root),
        "n_files_found": len(reports),
        "n_readable": len(readable),
        "n_failed": len(reports) - len(readable),
        "n_archives_unextracted": len(archives),
        "archives": archives[:50],
        "sfreqs_hz": sorted({r["sfreq"] for r in readable}),
        "durations_s": [round(r["duration_s"], 1) for r in readable][:50],
        "channel_counts": sorted({r["n_channels"] for r in readable}),
        "channel_type_totals": _merge_types(readable),
        "files_with_dev_head_t": sum(1 for r in readable if r.get("dev_head_t")),
        "files_with_events": sum(1 for r in readable if r.get("events", {}).get("n_events")),
    }
    return {"summary": summary, "files": reports}


def _merge_types(reports: list[dict[str, tp.Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for r in reports:
        for kind, n in r.get("channel_types", {}).items():
            totals[kind] = totals.get(kind, 0) + n
    return totals


def _json_default(obj: tp.Any) -> tp.Any:
    """Serialize numpy scalars and other non-JSON types."""
    import numpy as np

    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="foundational_fetch.validate")
    parser.add_argument("path", type=Path)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--out", type=Path, default=None, help="write JSON report here")
    args = parser.parse_args(argv)

    report = validate_dataset(args.path, args.dataset_id)
    text = json.dumps(report, indent=2, default=_json_default)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["n_failed"] == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
