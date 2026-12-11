"""Evoked-response probe: is there a time-locked signal after stimulus events?

Honest analogue of neuralreport's linear decoding for our data regime:
we have stimulus onsets but no stimulus features, so instead of decoding
stimulus identity we test whether the average evoked response differs
from a baseline of randomly time-shifted windows. numpy + zarr only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr


def evoked_response(run_dir: str | Path, pre_s: float = 0.1, post_s: float = 0.5,
                    max_events: int = 300, seed: int = 0) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    events = (meta.get("events") or {}).get("stim_events") or []
    if not events:
        return {"status": "skipped", "reason": "no stimulus events"}
    data = zarr.open(str(run_dir / "signals.zarr" / "data"), mode="r")
    sfreq = float(meta.get("sfreq", data.attrs.get("sfreq", 200)))
    n_times = data.shape[1]
    pre, post = int(pre_s * sfreq), int(post_s * sfreq)
    win = pre + post
    rng = np.random.default_rng(seed)

    evs = events[:max_events]
    sig = np.empty((len(evs), win), dtype=np.float64)
    base = np.empty_like(sig)
    for i, e in enumerate(evs):
        c = int(e["sample"])
        lo, hi = c - pre, c + post
        if lo < 0 or hi > n_times:
            sig[i] = np.nan
            base[i] = np.nan
            continue
        seg = np.asarray(data[:, lo:hi], dtype=np.float64)
        sig[i] = seg.mean(axis=0)
        # baseline: same window shifted by a random offset away from the event
        shift = int(rng.integers(post + pre, max(post + pre + 1, n_times - hi)))
        blo, bhi = lo + shift, hi + shift
        if bhi <= n_times:
            base[i] = np.asarray(data[:, blo:bhi], dtype=np.float64).mean(axis=0)
        else:
            base[i] = np.nan
    sig = sig[~np.isnan(sig).any(axis=1)]
    base = base[~np.isnan(base).any(axis=1)]
    if len(sig) < 3:
        return {"status": "skipped", "reason": "too few usable events"}

    evoked = sig.mean(axis=0)
    baseline = base.mean(axis=0)
    resid = sig - sig.mean(axis=0)
    noise = float(np.sqrt((resid ** 2).sum(axis=1).mean() / win))
    # compare only the post-stimulus portion
    ev_post = evoked[pre:]
    bl_post = baseline[pre:]
    peak_t = float(np.argmax(np.abs(ev_post - bl_post))) / sfreq
    snr = float(np.abs(ev_post - bl_post).max() / noise) if noise > 0 else 0.0
    return {
        "status": "ok",
        "n_events_used": int(len(sig)),
        "pre_s": pre_s, "post_s": post_s,
        "peak_latency_s": peak_t,
        "peak_abs_diff": float(np.abs(ev_post - bl_post).max()),
        "noise_std": noise,
        "evoked_snr": snr,
        "note": "mean across channels; evoked vs randomly-shifted baseline",
    }
