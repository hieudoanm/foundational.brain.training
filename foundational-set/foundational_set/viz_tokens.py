"""Visualise how a real OPM recording becomes spatial-temporal tokens.

Usage:
    .venv/bin/python -m foundational_set.viz_tokens \
        data/ucl_opm_auditory/preprocessed/run-001 \
        --window 0 --out data/ucl_opm_auditory/tokenizer_viz.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import zarr

from .masking import collate
from .opm_meg import OPMMegTokenizer, build_vocab, encode_sample, sample_from_meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("preprocessed_dir", type=Path)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("tokenizer_viz.png"))
    p.add_argument("--d-model", type=int, default=128)
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads((args.preprocessed_dir / "meta.json").read_text())
    data = zarr.open_group(str(args.preprocessed_dir / "signals.zarr"))["data"]
    sfreq = meta["output_sfreq"]
    win_n = int(meta["windows"]["samples_per_window"])
    patch_n = int(meta["windows"]["samples_per_patch"])
    n_ch = meta["n_output_channels"]

    w0 = args.window * win_n
    sig = torch.from_numpy(np.asarray(data[:, w0 : w0 + win_n], dtype=np.float32))
    sample = sample_from_meta(sig, meta["channels"][:n_ch], window_idx=args.window)

    tok = OPMMegTokenizer(
        patch_samples=patch_n, d_model=args.d_model,
        type_vocab=build_vocab([c.get("type", "unknown") for c in meta["channels"][:n_ch]]),
        axis_vocab=build_vocab([c.get("measurement_axis") or "unknown" for c in meta["channels"][:n_ch]]),
    )
    batch = collate([encode_sample(sample, tok)])
    tokens, mask = tok(batch)  # (1, C*P, d)

    C, P = n_ch, win_n // patch_n
    tok_grid = tokens[0].reshape(C, P, -1)
    # token "energy" per (channel, patch) for the heatmap
    energy = tok_grid.norm(dim=-1).detach().numpy()
    valid = mask[0].reshape(C, P).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # A: sensor positions (first 3 loc coords), coloured by channel type
    pos = sample["positions"].numpy()
    types = [c.get("type", "?") for c in meta["channels"][:n_ch]]
    colours = {"mag": "tab:blue", "grad": "tab:orange", "ref_meg": "tab:red",
               "stim": "tab:green"}
    for t in set(types):
        idx = [i for i, x in enumerate(types) if x == t]
        axes[0].scatter(pos[idx, 0], pos[idx, 1], c=colours.get(t, "k"),
                        label=f"{t} ({len(idx)})", s=12)
    axes[0].set_title("Sensor positions (head frame, m)")
    axes[0].legend(fontsize=7); axes[0].set_aspect("equal")

    # B: token energy grid channel x patch
    im = axes[1].imshow(np.where(valid, energy, np.nan), aspect="auto",
                        cmap="viridis", origin="lower")
    axes[1].set_title(f"Token norm — {C} ch x {P} patches (0.5 s each)")
    axes[1].set_xlabel("temporal patch"); axes[1].set_ylabel("channel")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    # C: example signal patch vs its token
    ch = int(np.argmax(valid.sum(axis=1)))
    p0 = 0
    seg = sig[ch, p0 * patch_n : (p0 + 1) * patch_n].numpy()
    axes[2].plot(np.arange(patch_n) / sfreq * 1000, seg, lw=0.8)
    axes[2].set_title(f"Example patch: ch {meta['channel_names'][ch]} "
                      f"(token idx {ch * P + p0})")
    axes[2].set_xlabel("ms within patch")

    fig.suptitle(f"OPM-MEG tokenisation — {meta['ids'].get('participant_id','?')} "
                 f"window {args.window}: {tokens.shape[1]} tokens x d={args.d_model}")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"tokens: {tuple(tokens.shape)}, valid: {int(mask.sum())}/{mask.numel()}")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
