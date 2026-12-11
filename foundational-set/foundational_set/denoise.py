"""Optional denoising: reference-sensor regression and HFC.

Both are opt-in (``PreprocessConfig.denoise``) and their assumptions are
checked before running — see docs/OPM_PREPROCESSING.md. They modify the
MNE ``raw`` object in place and return a provenance record.
"""

from __future__ import annotations

import typing as tp

import mne


def apply_reference_regression(
    raw: mne.io.BaseRaw, picks_meg: str = "meg", ref_fmax_hz: float = 5.0
) -> dict[str, tp.Any]:
    """Regress reference magnetometers onto MEG channels.

    Assumes: (a) reference sensors exist and are good; (b) interference is
    spatially stable enough for a single linear regression — verified
    empirically per recording, not assumed. Only low-frequency
    (< ref_fmax_hz) reference content drives the weights, matching the
    MNE OPM tutorial.
    """
    picks_ref = mne.pick_types(raw.info, meg=False, ref_meg=True, exclude="bads")
    if len(picks_ref) == 0:
        raise ValueError("reference regression requested but no good ref_meg channels")
    picks_data = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude="bads")
    if len(picks_data) == 0:
        raise ValueError("reference regression requested but no good meg channels")
    # low-pass the references in place before fitting weights (tutorial recipe)
    raw.filter(None, ref_fmax_hz, picks=picks_ref, verbose="error")
    reg = mne.preprocessing.EOGRegression(picks_data, picks_artifact=picks_ref)
    reg.fit(raw)
    reg.apply(raw, copy=False)
    return {
        "method": "reference_regression",
        "n_ref_channels": int(len(picks_ref)),
        "n_data_channels": int(len(picks_data)),
        "ref_fmax_hz": ref_fmax_hz,
        "assumption": "stable spatial interference profile; refs low-passed",
    }


def apply_hfc(raw: mne.io.BaseRaw, order: int = 2, accuracy: str = "accurate") -> dict[str, tp.Any]:
    """Homogeneous Field Correction via SSP projectors.

    Assumes: sensor array is rigid relative to the helmet (true for a
    well-fitted OPM array; false if sensors move independently) and sensor
    geometry in ``info['chs'][*]['loc']`` is accurate. Opt-in only.
    """
    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude="bads")
    if len(picks) < order + 2:
        raise ValueError(f"HFC needs >= {order + 2} good meg channels, have {len(picks)}")
    projs = mne.preprocessing.compute_proj_hfc(raw.info, order=order, picks="meg", accuracy=accuracy)
    raw.add_proj(projs)
    raw.apply_proj(verbose="error")
    return {
        "method": "hfc",
        "order": order,
        "accuracy": accuracy,
        "n_projectors": len(projs),
        "assumption": "rigid sensor helmet + accurate coil geometry",
    }
