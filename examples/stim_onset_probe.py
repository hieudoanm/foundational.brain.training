"""Stimulus-onset detection probe — first model-vs-baseline number.

Task: given a 0.5 s patch of OPM-MEG, does it contain a stimulus-event
onset? Frozen per-patch encoder embeddings vs classical per-patch PSD
features, same linear probe, time-block split (first 70% windows train,
last 30% val — no window appears in both).

Run from repo root:
    .venv/bin/python examples/stim_onset_probe.py

Writes eval_runs/ucl-stim-onset-probe/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("foundational-train", "foundational-set", "foundational-bench"):
    sys.path.insert(0, str(ROOT / pkg))

from foundational_train.inference.api import OPMModel  # noqa: E402
from foundational_bench.baselines import classical_features_multi  # noqa: E402
from foundational_bench.metrics import accuracy, auroc, balanced_accuracy  # noqa: E402
from foundational_bench.probes import train_linear_probe  # noqa: E402

RUN = ROOT / "data/ucl_opm_auditory/preprocessed/run-001"
CKPT = ROOT / "artifacts/ucl-xtiny-release.pt"
OUT = ROOT / "eval_runs/ucl-stim-onset-probe"

MEG_TYPES = {"mag", "grad", "ref_meg"}


def patch_labels(meta, w, p, meg_n_ch):
    """y_onset[w,p]=1 if an event onset lands inside the patch;
    y_evoked also marks the patch before/after (response latency)."""
    W = w["n_windows"]
    P = w["samples_per_window"] // w["samples_per_patch"]
    n = w["samples_per_window"]
    sp = w["samples_per_patch"]
    y_on = np.zeros((W, P), dtype=np.int64)
    y_ev = np.zeros((W, P), dtype=np.int64)
    for e in meta["events"]["stim_events"]:
        s = int(e["sample"])
        wi, rem = divmod(s, n)
        if wi >= W:
            continue
        pj = rem // sp
        if pj < P:
            y_on[wi, pj] = 1
            for dp in (-1, 0, 1):
                q = pj + dp
                if 0 <= q < P:
                    y_ev[wi, q] = 1
    return y_on.reshape(-1), y_ev.reshape(-1), W, P


def probe_scores(Xtr, ytr, Xva, yva, seed=0):
    model, _ = train_linear_probe(
        Xtr, ytr, X_val=Xva, y_val=yva,
        task="classification", n_classes=2, epochs=50, seed=seed)
    with torch.no_grad():
        logits = model(torch.as_tensor(Xva, dtype=torch.float32))
        prob = torch.softmax(logits, dim=-1)[:, 1].numpy()
        pred = logits.argmax(-1).numpy()
    return {
        "auroc": float(auroc(yva, prob)),
        "balanced_accuracy": float(balanced_accuracy(yva, pred)),
        "accuracy": float(accuracy(yva, pred)),
        "n_val": int(len(yva)),
        "pos_rate_val": float(yva.mean()),
    }


def main():
    meta = json.loads((RUN / "meta.json").read_text())
    w = meta["windows"]
    keep = [i for i, c in enumerate(meta["channels"])
            if c.get("type") in MEG_TYPES]
    C = len(keep)
    P = w["samples_per_window"] // w["samples_per_patch"]
    W = w["n_windows"]
    n, sp = w["samples_per_window"], w["samples_per_patch"]
    fs = float(meta.get("sfreq") or meta.get("output_sfreq"))

    y_on, y_ev, _, _ = patch_labels(meta, w, P, C)

    # --- encoder patch embeddings ---
    api = OPMModel.from_checkpoint(CKPT)
    emb = api.encode(RUN)
    d = emb.per_token.shape[1]
    N = emb.per_token.shape[0] // W
    assert N == C * P, f"token layout mismatch: N={N}, C*P={C*P}"
    tok = emb.per_token.view(W, C, P, d)
    m = emb.token_mask.view(W, C, P, 1).float()
    patch_emb = (tok * m).sum(1) / m.sum(1).clamp(min=1)  # (W,P,d)
    X_emb = patch_emb.reshape(W * P, d).numpy()

    # --- classical per-patch PSD features ---
    data = zarr.open_group(str(RUN / "signals.zarr"))["data"]
    patches = [np.asarray(data[keep, wi * n + pj * sp: wi * n + (pj + 1) * sp])
               for wi in range(W) for pj in range(P)]
    X_psd = classical_features_multi(patches, fs=fs)

    # two splits: all windows (block-confounded) and task-block windows only
    # (windows containing >=1 event; removes rest/task block structure)
    win_ids = np.repeat(np.arange(W), P)
    ev_per_win = np.zeros(W, dtype=int)
    for e in meta["events"]["stim_events"]:
        wi = int(e["sample"]) // n
        if wi < W:
            ev_per_win[wi] += 1
    task_ws = np.flatnonzero(ev_per_win > 0)
    splits = {
        "all_windows": np.arange(W),
        "task_blocks_only": task_ws,
    }

    results = {"run": str(RUN.relative_to(ROOT)), "checkpoint": str(CKPT.relative_to(ROOT)),
               "task": "stimulus-onset patch detection (0.5 s patches)",
               "n_patches": int(W * P), "n_channels": C,
               "events_per_window": ev_per_win.tolist(),
               "splits": {}, "backends": {}}
    for sname, ws in splits.items():
        cut = int(len(ws) * 0.7)
        tr_ws, va_ws = ws[:cut], ws[cut:]
        tr_w = np.isin(win_ids, tr_ws)
        va_w = np.isin(win_ids, va_ws)
        results["splits"][sname] = {
            "train_windows": [int(x) for x in tr_ws],
            "val_windows": [int(x) for x in va_ws]}
        for name, X in (("encoder_xtiny", X_emb), ("classical_psd", X_psd)):
            for tname, y in (("onset", y_on), ("evoked_window", y_ev)):
                key = f"{sname}/{name}/{tname}"
                results["backends"][key] = probe_scores(
                    X[tr_w], y[tr_w], X[va_w], y[va_w])
                r = results["backends"][key]
                print(f"{key:52s} AUROC={r['auroc']:.3f} "
                      f"bal_acc={r['balanced_accuracy']:.3f} "
                      f"acc={r['accuracy']:.3f} (n={r['n_val']}, "
                      f"pos={r['pos_rate_val']:.2f})")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
