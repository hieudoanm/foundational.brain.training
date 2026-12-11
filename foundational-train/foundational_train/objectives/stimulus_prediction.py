"""Stimulus-conditioned objective (Phase 08).

Brain->stimulus distillation head: contextualised brain token embeddings
predict the stimulus feature vector active at that patch's time.
Missing stimulus intervals and missing features are excluded from the loss.
Combined with masked reconstruction via configurable weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StimulusPredictionHead(nn.Module):
    """encoder embedding (d_model) -> stimulus feature dim."""

    def __init__(self, d_model: int, stim_dim: int, hidden: int | None = None):
        super().__init__()
        h = hidden or d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.Linear(h, stim_dim))

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        return self.mlp(enc)  # (B,N,stim_dim)


def stimulus_loss(
    pred: torch.Tensor,        # (B,N,stim_dim)
    target: torch.Tensor,      # (B,N,stim_dim) zero where absent
    assign_mask: torch.Tensor, # (B,N) bool True=stimulus present & feature exists
    metric: str = "cosine+mse",
) -> tuple[torch.Tensor, dict]:
    """Loss only over patches with an aligned, available stimulus feature."""
    if not assign_mask.any():
        return pred.sum() * 0.0, {"n_stim": 0, "loss": 0.0}
    p = pred[assign_mask]
    t = target[assign_mask]
    tn = F.normalize(t, dim=-1)
    pn = F.normalize(p, dim=-1)
    cos = 1 - (pn * tn).sum(-1).mean()
    mse = F.mse_loss(p, t)
    if metric == "cosine":
        loss = cos
    elif metric == "mse":
        loss = mse
    else:
        loss = cos + mse
    with torch.no_grad():
        n = int(assign_mask.sum())
    return loss, {"loss": float(loss.detach()), "cos_dist": float(cos.detach()),
                  "mse": float(mse.detach()), "n_stim": n}
