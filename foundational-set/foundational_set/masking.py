"""Batching and masking utilities for variable sensor counts / lengths."""

from __future__ import annotations

import torch


def collate(samples: list[dict], chan_key: str = "channel_mask") -> dict:
    """Pad a list of per-recording sample dicts into a batch.

    Each sample dict may contain:
      signals       (C, T) float tensor
      positions     (C, 3) float tensor (NaN = missing geometry)
      orientations  (C, 3, 3) or (C, 9) float tensor
      geom_missing  (C,) bool
      channel_types (C,) long tensor of type ids
      axes          (C,) long tensor of axis ids
      modality      int
      n_times       int (valid samples; T may be padded)
      channel_mask  (C,) bool — False = absent/padded channel
      window_idx    int (optional bookkeeping)

    Returns dict of batched tensors + ``token_patch_valid`` info needed by
    the tokenizer (n_patches per sample may differ -> padded to max).
    """
    B = len(samples)
    C_max = max(s["signals"].shape[0] for s in samples)
    T_max = max(s["signals"].shape[1] for s in samples)

    signals = torch.zeros(B, C_max, T_max)
    positions = torch.full((B, C_max, 3), float("nan"))
    orientations = torch.zeros(B, C_max, 9)
    geom_missing = torch.ones(B, C_max, dtype=torch.bool)
    channel_types = torch.zeros(B, C_max, dtype=torch.long)
    axes = torch.zeros(B, C_max, dtype=torch.long)
    channel_mask = torch.zeros(B, C_max, dtype=torch.bool)
    modality = torch.zeros(B, dtype=torch.long)
    n_times = torch.zeros(B, dtype=torch.long)
    window_idx = torch.full((B,), -1, dtype=torch.long)

    for b, s in enumerate(samples):
        C, T = s["signals"].shape
        signals[b, :C, :T] = s["signals"]
        if "positions" in s:
            positions[b, :C] = s["positions"]
        if "orientations" in s:
            o = s["orientations"]
            orientations[b, :C] = o.reshape(C, -1)[:, :9]
        geom_missing[b, :C] = s.get("geom_missing", torch.ones(C, dtype=torch.bool))
        channel_types[b, :C] = s.get("channel_types", torch.zeros(C, dtype=torch.long))
        axes[b, :C] = s.get("axes", torch.zeros(C, dtype=torch.long))
        channel_mask[b, :C] = s.get(chan_key, torch.ones(C, dtype=torch.bool))
        modality[b] = s.get("modality", 0)
        n_times[b] = s.get("n_times", T)
        window_idx[b] = s.get("window_idx", -1)

    return {
        "signals": signals,
        "positions": positions,
        "orientations": orientations,
        "geom_missing": geom_missing,
        "channel_types": channel_types,
        "axes": axes,
        "channel_mask": channel_mask,
        "modality": modality,
        "n_times": n_times,
        "window_idx": window_idx,
    }


def time_valid_mask(n_times: torch.Tensor, T_max: int) -> torch.Tensor:
    """(B,) sample counts -> (B, T_max) bool of valid time samples."""
    idx = torch.arange(T_max).unsqueeze(0)
    return idx < n_times.unsqueeze(1)
