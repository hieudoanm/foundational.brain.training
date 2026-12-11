"""Tests for the OPM-MEG tokeniser."""

from __future__ import annotations

import torch
import pytest

from foundational_set.masking import collate
from foundational_set.opm_meg import OPMMegTokenizer, build_vocab, encode_sample, sample_from_meta
from foundational_set.temporal import patchify


def _sample(C=6, T=400, sfreq_patch=100, seed=0, missing_geom=False):
    g = torch.Generator().manual_seed(seed)
    signals = torch.randn(C, T, generator=g) * 0.1
    pos = torch.randn(C, 3, generator=g) * 0.1
    ori = torch.eye(3).repeat(C, 1, 1) + 0.01 * torch.randn(C, 3, 3, generator=g)
    if missing_geom:
        pos[0] = float("nan")
    return {
        "signals": signals,
        "positions": pos,
        "orientations": ori,
        "geom_missing": torch.tensor([missing_geom] + [False] * (C - 1)),
        "channel_types": ["mag"] * C,
        "axes": ["TAN" if i % 2 == 0 else "RAD" for i in range(C)],
        "channel_mask": torch.ones(C, dtype=torch.bool),
        "modality": 0,
        "n_times": T,
        "window_idx": 0,
    }


def _tok(**kw):
    return OPMMegTokenizer(patch_samples=100, d_model=32,
                           type_vocab=build_vocab(["mag", "grad", "ref_meg", "stim"]),
                           axis_vocab=build_vocab(["TAN", "RAD", "XYZ"]), **kw)


def test_token_count_and_shape():
    tok = _tok()
    batch = collate([encode_sample(_sample(C=6, T=400), tok)])
    tokens, mask = tok(batch)
    # T=400 -> P=4 patches; tokens = C*P = 24
    assert tokens.shape == (1, 24, 32)
    assert mask.shape == (1, 24) and mask.all()


def test_patch_boundaries():
    patches, _ = patchify(torch.randn(2, 3, 250), 100)
    assert patches.shape == (2, 3, 2, 100)  # trailing 50 dropped


def test_variable_channel_counts():
    tok = _tok()
    s1 = encode_sample(_sample(C=4, T=200, seed=1), tok)
    s2 = encode_sample(_sample(C=9, T=300, seed=2), tok)
    batch = collate([s1, s2])
    tokens, mask = tok(batch)
    assert tokens.shape[0] == 2 and tokens.shape[2] == 32
    # sample1: C=4 -> 8 tokens valid (P=2); sample2: C=9,T=300->P=3 ->27
    assert mask[0].sum().item() == 8 and mask[1].sum().item() == 27
    # channel-major layout (c*P+p), P=3: padded channels c>=4 -> idx>=12
    assert mask[0, 12:].sum().item() == 0
    # sample1's 3rd patch (p=2, beyond n_times=200) invalid for its 4 channels
    assert mask[0, [2, 5, 8, 11]].sum().item() == 0


def test_variable_sfreq_patch_config():
    tok = OPMMegTokenizer(patch_samples=50, d_model=16,
                          type_vocab={"unknown": 0, "mag": 1},
                          axis_vocab={"unknown": 0, "TAN": 1})
    s = _sample(C=2, T=200)
    batch = collate([encode_sample(s, tok)])
    tokens, mask = tok(batch)
    assert tokens.shape[1] == 2 * 4  # 200/50 = 4 patches


def test_missing_geometry_explicit():
    tok = _tok()
    s = encode_sample(_sample(C=4, T=200, missing_geom=True), tok)
    batch = collate([s])
    tokens, mask = tok(batch)
    # NaN-position channel still yields a token (flagged, not dropped)
    assert tokens.shape[1] == 4 * 2
    # geometry differs from all-valid run -> missing embedding applied
    s2 = encode_sample(_sample(C=4, T=200, missing_geom=False, seed=3), tok)
    tok2 = _tok()
    tok2.load_state_dict(tok.state_dict())
    t_missing, _ = tok(collate([s]))
    t_full, _ = tok2(collate([encode_sample(_sample(C=4, T=200, seed=3), tok2)]))
    assert not torch.allclose(t_missing[:, :2], t_full[:, :2])


def test_time_varying_geometry():
    tok = _tok()
    s = encode_sample(_sample(C=3, T=400), tok)
    batch = collate([s])
    B, C, T = batch["signals"].shape
    P = T // tok.patch_samples
    # per-patch positions drifting over time
    pos_t = torch.randn(B, C, P, 3) * 0.05
    ori_t = torch.eye(3).repeat(B, C, P, 1, 1)
    batch["positions_t"] = pos_t
    batch["orientations_t"] = ori_t
    batch["geom_missing_t"] = torch.zeros(B, C, P, dtype=torch.bool)
    tokens_static, _ = tok({k: v for k, v in batch.items() if not k.endswith("_t")})
    tokens_dyn, _ = tok(batch)
    assert tokens_dyn.shape == tokens_static.shape
    assert not torch.allclose(tokens_dyn, tokens_static)


def test_padding_mask_variable_lengths():
    tok = _tok()
    s_short = encode_sample(_sample(C=3, T=200), tok)
    s_short["n_times"] = 150  # only 1 full patch valid
    s_long = encode_sample(_sample(C=3, T=400), tok)
    tokens, mask = tok(collate([s_short, s_long]))
    assert mask[0].sum().item() == 3 * 1
    assert mask[1].sum().item() == 3 * 4


def test_backprop():
    tok = _tok()
    batch = collate([encode_sample(_sample(C=4, T=200), tok)])
    tokens, mask = tok(batch)
    loss = (tokens * mask.unsqueeze(-1)).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in tok.parameters() if p.grad is not None]
    assert len(grads) > 10 and all(torch.isfinite(g).all() for g in grads)


def test_sample_from_meta():
    meta_channels = [
        {"name": "G2-A6-TAN", "type": "mag", "measurement_axis": "TAN",
         "loc": [0.01, 0.02, 0.1, 1, 0, 0, 0, 1, 0, 0, 0, 1]},
        {"name": "STI 014", "type": "stim", "loc": None},
    ]
    s = sample_from_meta(torch.randn(2, 200), meta_channels)
    assert s["positions"][0].tolist() == pytest.approx([0.01, 0.02, 0.1])
    assert s["geom_missing"][0].item() is False
    assert s["geom_missing"][1].item() is True  # stim: no loc -> missing
    assert s["channel_types"] == ["mag", "stim"]
