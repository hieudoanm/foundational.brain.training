"""Recording loading for inference — preprocessed Zarr runs only.

Raw .fif/.fif.gz ingest is intentionally out of scope for the inference
package (that lives in preprocessing/ which is a training dep). Convert
first: ``python -m preprocessing <meg-dir> <out>``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import zarr


def load_run(recording_dir: str | Path):
    """Return (meta, signals_zarr_array, channel_meta)."""
    d = Path(recording_dir)
    meta = json.loads((d / "meta.json").read_text())
    data = zarr.open_group(str(d / "signals.zarr"))["data"]
    return meta, data, meta["channels"]


def iter_windows(recording_dir: str | Path, meg_only: bool = True):
    """Yield (window_idx, signals (C,T) float32, channel_meta)."""
    meta, data, channels = load_run(recording_dir)
    keep = [i for i, c in enumerate(channels)
            if (not meg_only) or c.get("type") in {"mag", "grad", "ref_meg"}]
    chans = [channels[i] for i in keep]
    w = meta["windows"]
    n = w["samples_per_window"]
    arr = np.asarray(data[keep, :])
    for wi in range(w["n_windows"]):
        seg = arr[:, wi * n:(wi + 1) * n]
        yield wi, torch.from_numpy(
            np.ascontiguousarray(seg, dtype=np.float32)), chans
