"""neuralbench / neuroai adapter — run release OPM checkpoints on NeuralBench.

Model contract (``neuralbench.evaluate_model``): an ``nn.Module`` whose
``forward`` accepts ``(x, channel_positions, ...)`` with ``x`` of shape
``(B, C, T)`` at any channel count and window length, returning
``(B, tokens, d_model)``. NeuralBench wraps it in its own probe, so no
classifier head is needed.

Dataset side: neuralset's ``MneRaw`` extractor consumes ``mne.io.Raw``;
``load_run_as_raw`` rebuilds one from a preprocessed run
(``meta.json`` + ``signals.zarr``) so a neuralset study can be defined
over our Zarr runs without a new extractor class.

Only torch is required at runtime. ``mne`` is imported lazily inside
``load_run_as_raw``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from foundational_train.inference.api import OPMModel

MEG_TYPES = {"mag", "grad", "ref_meg"}
NATIVE_SFREQ = 200.0          # tokenizer trained at 200 Hz, 0.5 s patches
INVALID_POS_VALUE = -0.1      # neuraltrain.models.common / neuralset sentinel

# neuralset ChannelTypes.CH_TYPES order — channel_types arrives as these ids.
NB_CH_TYPES = ("eeg", "ecog", "seeg", "dbs", "mag", "grad",
               "eog", "ecg", "emg", "misc")

_MNE_CH_TYPES = {"mag", "grad", "ref_meg", "eeg", "ecog", "seeg", "dbs",
                 "eog", "ecg", "emg", "misc", "stim", "csd", "chpi"}


class OPMNeuroBenchModel(nn.Module):
    """Release OPM checkpoint behind the neuralbench forward contract.

    Parameters
    ----------
    checkpoint_path:
        Path to a release checkpoint (``inference.export`` / model repo).
    sfreq:
        Sampling rate of the incoming ``x``, Hz. neuralbench's MEG default
        preprocessing resamples to 120 Hz; override per device/task if a
        dataset config says otherwise.
    device:
        Torch device for the wrapped model.
    """

    def __init__(self, checkpoint_path: str | Path, sfreq: float = 120.0,
                 device: str | None = None):
        super().__init__()
        self.checkpoint_path = str(checkpoint_path)
        self.sfreq = float(sfreq)
        api = OPMModel.from_checkpoint(self.checkpoint_path, device=device)
        self.model = api.model
        self.tokenizer = api.tokenizer
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    # --------------------------------------------------------- forward

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor,
                ch_names: list[str] | None = None,
                channel_types: torch.Tensor | None = None,
                sample_times: torch.Tensor | None = None) -> torch.Tensor:
        """x (B,C,T) -> patch embeddings (B,P,d_model).

        ``sample_times`` is accepted for signature compatibility but unused:
        patch duration is fixed at 0.5 s, enforced by resampling ``x`` to
        the tokenizer's native 200 Hz.
        """
        if self.sfreq != NATIVE_SFREQ:
            t_new = max(int(round(x.shape[-1] * NATIVE_SFREQ / self.sfreq)),
                        self.tokenizer.patch_samples)
            x = F.interpolate(x, size=t_new, mode="linear",
                              align_corners=False)
        B, C, T = x.shape
        P = T // self.tokenizer.patch_samples
        if P < 1:
            raise ValueError(f"window too short: T={T} < patch_samples")

        samples = []
        for b in range(B):
            pos = channel_positions[b].detach().float().cpu()
            valid = torch.isfinite(pos).all(-1) & \
                ~((pos == INVALID_POS_VALUE).all(-1))
            positions = pos.masked_fill(~valid.unsqueeze(-1), float("nan"))
            geom_missing = ~valid                       # no orientations supplied
            if channel_types is not None:
                ct = channel_types[b] if channel_types.dim() > 1 \
                    else channel_types
                types = [self._type_id(int(t)) for t in ct.tolist()]
            else:
                types = [self.tokenizer.type_vocab.get("mag", 0)] * C
            samples.append({
                "signals": x[b].detach().float().cpu(),
                "positions": positions,
                "orientations": torch.zeros(C, 9),
                "geom_missing": geom_missing,
                "channel_types": torch.tensor(types, dtype=torch.long),
                "axes": torch.zeros(C, dtype=torch.long),
                "channel_mask": valid,
                "modality": 0,
                "n_times": T,
            })

        from foundational_set.masking import collate
        batch = collate(samples)
        device = next(self.model.parameters()).device
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            tokens, tmask = self.tokenizer(batch)
            enc = self.model.encode_tokens(tokens, tmask)   # (B, C*P, d)
        d = enc.shape[-1]
        enc = enc.view(B, C, P, d)
        m = tmask.view(B, C, P, 1).float()
        per_patch = (enc * m).sum(1) / m.sum(1).clamp(min=1)  # (B,P,d)
        return per_patch

    def _type_id(self, nb_type_id: int) -> int:
        """neuralset ChannelType id -> our type_vocab id."""
        if nb_type_id < 0 or nb_type_id >= len(NB_CH_TYPES):
            return self.tokenizer.type_vocab.get("unknown", 0)
        return self.tokenizer.type_vocab.get(NB_CH_TYPES[nb_type_id], 0)


# ------------------------------------------------------- neuralset bridge

def load_run_as_raw(recording_dir: str | Path):
    """Rebuild ``mne.io.RawArray`` from a preprocessed run (meta.json +
    signals.zarr) so neuralset's ``MneRaw`` extractor can consume it.

    Channel ``loc`` triplets become ``info['loc']``; measurement axes and
    types map onto MNE conventions. Requires ``mne``.
    """
    import mne

    d = Path(recording_dir)
    meta = json.loads((d / "meta.json").read_text())
    import zarr
    data = np.asarray(zarr.open_group(str(d / "signals.zarr"))["data"])

    ch_names, ch_types, locs = [], [], []
    for c in meta["channels"]:
        ch_names.append(c.get("name") or f"CH{c.get('index', len(ch_names))}")
        t = c.get("type") or "misc"
        ch_types.append(t if t in _MNE_CH_TYPES else "misc")
        loc = c.get("loc") or []
        locs.append(np.pad(np.asarray(loc[:12], dtype=float),
                           (0, 12 - min(len(loc), 12))) if loc else
                    np.full(12, np.nan))
    sfreq = float(meta.get("sfreq") or meta.get("output_sfreq"))
    info = mne.create_info(ch_names, sfreq, ch_types)
    loc_arr = np.stack(locs)
    for i, ch in enumerate(info["chs"]):
        ch["loc"] = loc_arr[i]
    raw = mne.io.RawArray(data, info, verbose=False)  # RawArray is (C, T)
    return raw
