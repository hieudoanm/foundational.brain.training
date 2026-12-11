"""Masked signal-patch reconstruction objective (Phase 07).

Random 75% masking is the primary replication baseline; temporal/spatial/
spatiotemporal block masking are experiments. The encoder only ever sees
visible tokens; masked positions get a learned mask token in the decoder.
Loss = normalised MSE on masked patches only (MAE methodology).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MaskConfig:
    ratio: float = 0.75
    strategy: str = "random"  # random | temporal_block | spatial_block | spatiotemporal
    block_size: int = 4       # patches per block dim for block strategies
    generator_seed: int | None = None


def _bernoulli_mask(rng: torch.Generator, shape: tuple, ratio: float,
                    keep_valid: torch.Tensor) -> torch.Tensor:
    """True = masked. Only valid positions can be masked."""
    u = torch.rand(shape, generator=rng)
    masked = u < ratio
    return masked & keep_valid


def sample_masked_positions(
    token_mask: torch.Tensor,   # (B, C*P) bool True=valid tokens
    shape_c: int, n_patches: int, cfg: MaskConfig,
) -> torch.Tensor:
    """Returns masked_positions (B, C*P) bool True=to-reconstruct.

    token_mask is channel-major flattened (c*P+p); strategies reshape to
    (B, C, P) internally.
    """
    B, N = token_mask.shape
    C = shape_c
    P = n_patches
    assert C * P == N, f"C*P={C*P} != N={N}"
    device = token_mask.device
    rng = torch.Generator(device="cpu")
    if cfg.generator_seed is not None:
        rng.manual_seed(cfg.generator_seed)

    valid = token_mask.view(B, C, P)
    masked = torch.zeros(B, C, P, dtype=torch.bool)

    if cfg.strategy == "random":
        masked = _bernoulli_mask(rng, (B, C, P), cfg.ratio, valid)
    elif cfg.strategy == "temporal_block":
        # mask contiguous runs of patches, same channels
        bs = max(1, cfg.block_size)
        n_blocks = (P + bs - 1) // bs
        for b in range(B):
            for c in range(C):
                if not valid[b, c].any():
                    continue
                block_scores = torch.rand(n_blocks, generator=rng)
                for bi in range(n_blocks):
                    if block_scores[bi] < cfg.ratio:
                        masked[b, c, bi * bs : (bi + 1) * bs] = True
        masked &= valid
    elif cfg.strategy == "spatial_block":
        # mask contiguous channel runs, all their patches
        bs = max(1, cfg.block_size)
        n_blocks = (C + bs - 1) // bs
        for b in range(B):
            block_scores = torch.rand(n_blocks, generator=rng)
            for bi in range(n_blocks):
                if block_scores[bi] < cfg.ratio:
                    masked[b, bi * bs : (bi + 1) * bs, :] = True
        masked &= valid
    elif cfg.strategy == "spatiotemporal":
        # mask contiguous (channel-block x patch-block) tiles
        bs = max(1, cfg.block_size)
        nb_c = (C + bs - 1) // bs
        nb_p = (P + bs - 1) // bs
        for b in range(B):
            scores = torch.rand(nb_c, nb_p, generator=rng)
            for i in range(nb_c):
                for j in range(nb_p):
                    if scores[i, j] < cfg.ratio:
                        masked[b, i * bs : (i + 1) * bs, j * bs : (j + 1) * bs] = True
        masked &= valid
    else:
        raise ValueError(f"unknown masking strategy {cfg.strategy!r}")

    # guarantee at least one masked and one visible token when possible
    for b in range(B):
        v = valid[b]
        m = masked[b] & v
        if m.any() and (~m & v).any():
            continue
        if v.any():
            # fall back to random on valid tokens
            idx = torch.randperm(int(v.sum()), generator=rng)[: max(1, int(cfg.ratio * v.sum()))]
            flat = v.reshape(-1)
            masked[b] = torch.zeros_like(v)
            masked[b].reshape(-1)[idx] = True
    return masked.reshape(B, N).to(device)


def reconstruction_loss(
    recon: torch.Tensor,          # (B, N, S)
    target_patches: torch.Tensor, # (B, N, S) normalised targets (0 where invalid)
    masked_positions: torch.Tensor,  # (B, N) bool
    token_mask: torch.Tensor,     # (B, N) bool valid
    loss: str = "mse",            # mse | l1 | mse+cosine
) -> tuple[torch.Tensor, dict]:
    """Masked-only normalised reconstruction loss."""
    sel = masked_positions & token_mask
    if not sel.any():
        return recon.sum() * 0.0, {"n_masked": 0}
    r = recon[sel]
    t = target_patches[sel]
    if loss == "mse":
        l = F.mse_loss(r, t)
    elif loss == "l1":
        l = F.l1_loss(r, t)
    elif loss == "huber":
        l = F.huber_loss(r, t)
    else:
        raise ValueError(loss)
    with torch.no_grad():
        cos = F.cosine_similarity(r, t, dim=-1).mean()
        n = int(sel.sum())
    return l, {"loss": float(l.detach()), "cosine": float(cos), "n_masked": n}


def normalise_targets(patches: torch.Tensor) -> torch.Tensor:
    """Per-(channel,patch) robust normalisation of reconstruction targets:
    subtract median, divide by IQR — matching the MAE normalised-target
    methodology on already-normalised model inputs this is near-identity
    but keeps the contract explicit."""
    med = patches.median(dim=-1, keepdim=True).values
    q75 = patches.quantile(0.75, dim=-1, keepdim=True)
    q25 = patches.quantile(0.25, dim=-1, keepdim=True)
    iqr = (q75 - q25).clamp_min(1e-6)
    return (patches - med) / iqr
