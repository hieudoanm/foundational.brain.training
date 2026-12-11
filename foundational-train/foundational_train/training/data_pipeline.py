"""Multi-study data pipeline (Phase 09).

Loads N preprocessed recordings (each a run dir with meta.json +
signals.zarr, optionally a schema JSON for participant/study ids), builds a
participant registry, and produces leakage-safe splits: validation is by
PARTICIPANT (or study), never by window — window-level holdout leaks
participant identity into pretraining eval.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zarr

_MAG_TYPES = {"mag", "grad", "ref_meg"}


@dataclass
class RecordingRef:
    path: str
    study_id: str
    participant_id: str
    n_windows: int
    duration_s: float
    channels: int
    weight: float = 1.0          # sampling weight (inverse-frequency usable)
    stimulus_features: str | None = None  # optional .npz feature series


def _participant_id(recording_dir: Path) -> str:
    """Best-effort participant id: schema JSON > meta.json > dir name hash."""
    d = Path(recording_dir)
    for cand in d.glob("*.json"):
        if "schema" in cand.name or "recording" in cand.name:
            try:
                j = json.loads(cand.read_text())
                pid = (j.get("participant") or {}).get("participant_id") \
                    or j.get("participant_id")
                if pid:
                    return str(pid)
            except Exception:
                continue
    meta_p = d / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        pid = (meta.get("ids") or {}).get("participant_id") \
            or meta.get("participant_id") or meta.get("subject")
        if pid:
            return f"sub-{pid}" if not str(pid).startswith("sub-") else str(pid)
    # deterministic fallback: hash of absolute path so reruns are stable
    return "unknown-" + hashlib.sha256(str(d.resolve()).encode()).hexdigest()[:8]


def load_recordings(recording_dirs: list[str | Path],
                    study_ids: list[str] | None = None,
                    weights: list[float] | None = None,
                    stimulus_features: list[str | None] | None = None
                    ) -> list[RecordingRef]:
    """Index recordings; study_ids/weights optional parallel lists to the
    CONFIG entries. Paths may contain glob patterns — each match inherits
    its entry's study_id/weight."""
    import glob as _glob
    refs = []
    for i, rd in enumerate(recording_dirs):
        pat = str(rd)
        matches = (sorted(_glob.glob(pat))
                   if any(c in pat for c in "*?[") else [pat])
        for m in matches:
            d = Path(m)
            meta = json.loads((d / "meta.json").read_text())
            w = meta["windows"]
            refs.append(RecordingRef(
                path=str(d),
                study_id=(study_ids[i] if study_ids else
                          (meta.get("study_id") or d.parent.parent.name)),
                participant_id=_participant_id(d),
                n_windows=int(w["n_windows"]),
                duration_s=float(meta.get("duration_s", w["n_windows"]
                                          * w.get("window_s", 8.0))),
                channels=len([c for c in meta["channels"]
                              if c.get("type") in _MAG_TYPES]),
                weight=(weights[i] if weights else 1.0),
                stimulus_features=(stimulus_features[i]
                                   if stimulus_features else None)))
    return refs


def participant_registry(refs: list[RecordingRef]) -> dict[str, list[RecordingRef]]:
    """participant_id -> recordings (leakage audit trail)."""
    reg: dict[str, list[RecordingRef]] = {}
    for r in refs:
        reg.setdefault(r.participant_id, []).append(r)
    return reg


def leakage_check(refs: list[RecordingRef], train_pids: set[str],
                  val_pids: set[str]) -> list[str]:
    """Return warnings if train/val share a participant or study-level leak
    is possible. Caller decides policy; this only reports."""
    warns = []
    inter = train_pids & val_pids
    if inter:
        warns.append(f"participant overlap train/val: {sorted(inter)}")
    return warns


def split_by_participant(refs: list[RecordingRef], val_fraction: float = 0.2,
                         seed: int = 0,
                         mode: str = "participant") -> tuple[list[int], list[int]]:
    """Return (train_idx, val_idx) into refs.

    mode='participant': hold out whole participants (default, leakage-safe).
    mode='study': hold out whole studies (cross-study generalisation eval).
    mode='window' is NOT offered — it leaks; see module docstring.
    """
    if mode == "participant":
        groups = {}
        for i, r in enumerate(refs):
            groups.setdefault(r.participant_id, []).append(i)
        keys = sorted(groups)
        rng = np.random.default_rng(seed)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_fraction)))
        val_keys = set(keys[:n_val])
        train_idx = [i for i, r in enumerate(refs) if r.participant_id not in val_keys]
        val_idx = [i for i, r in enumerate(refs) if r.participant_id in val_keys]
    elif mode == "study":
        groups = {}
        for i, r in enumerate(refs):
            groups.setdefault(r.study_id, []).append(i)
        keys = sorted(groups)
        rng = np.random.default_rng(seed)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_fraction)))
        val_keys = set(keys[:n_val])
        train_idx = [i for i, r in enumerate(refs) if r.study_id not in val_keys]
        val_idx = [i for i, r in enumerate(refs) if r.study_id in val_keys]
    else:
        raise ValueError(f"mode must be 'participant' or 'study', got {mode!r}")
    return train_idx, val_idx
