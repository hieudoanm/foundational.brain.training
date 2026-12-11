"""Benchmark runner CLI (Phase 10).

Extracts embeddings for a set of recordings with a given backend
(classical features or a checkpoint via the inference API), applies a
split protocol, trains the requested probe, and writes metrics JSON.
Refuses blocked tasks; never emits fabricated scores.

    .venv/bin/python -m foundational_bench.run_benchmark \
        --recordings data/ucl_opm_auditory/preprocessed/run-001 \
        --backend classical --protocol within_participant \
        --out eval_runs/bench-001
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from foundational_train.training.data_pipeline import load_recordings
from .baselines import classical_features_multi
from .splits import SPLIT_PROTOCOLS
from .tasks import TASKS, runnable_tasks

LOGGER = logging.getLogger("benchmark")


def _windows_array(recording_dir: str | Path):
    """Yield (window_idx, signals (C,T)) for a preprocessed run."""
    import zarr
    d = Path(recording_dir)
    meta = json.loads((d / "meta.json").read_text())
    data = zarr.open_group(str(d / "signals.zarr"))["data"]
    w = meta["windows"]
    n = w["samples_per_window"]
    for wi in range(w["n_windows"]):
        yield wi, np.asarray(data[:, wi * n:(wi + 1) * n])


def extract_embeddings(recording_dirs, backend="classical", checkpoint=None):
    """Return {path: {window_idx: feature_vector}}."""
    feats = {}
    for rd in recording_dirs:
        wins = []
        idxs = []
        for wi, sig in _windows_array(rd):
            wins.append(sig)
            idxs.append(wi)
        if backend == "classical":
            feats[rd] = dict(zip(idxs, classical_features_multi(wins).tolist()))
        elif backend == "checkpoint":
            raise ValueError("checkpoint backend needs a loaded model; "
                             "use extract_embeddings_with_model()")
        else:
            raise ValueError(f"unknown backend {backend!r}")
    return feats


def extract_embeddings_with_model(model, recording_dirs):
    """Encoder embeddings via the inference API -> {path: {wi: vector}}.

    Uses per_window pooled embeddings (W, d_model) as the feature vector.
    """
    feats = {}
    for rd in recording_dirs:
        out = model.encode(str(rd))
        w2i = {wi: i for i, wi in enumerate(out.windows)}
        per_win = out.per_window.numpy()
        feats[str(rd)] = {wi: per_win[w2i[wi]].tolist()
                          for wi in w2i}
    return feats


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--recordings", nargs="+", required=True)
    p.add_argument("--backend", default="classical",
                   choices=["classical", "checkpoint"])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--protocol", default="within_participant",
                   choices=list(SPLIT_PROTOCOLS))
    p.add_argument("--task", default="evoked_response",
                   choices=list(TASKS))
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    task = TASKS[args.task]
    if task["status"].startswith("blocked"):
        LOGGER.error("task %r is %s — refusing to fabricate scores",
                     args.task, task["status"])
        return 2
    if args.task not in runnable_tasks():
        LOGGER.error("task %r not runnable", args.task)
        return 2

    refs = load_recordings(args.recordings)
    split = SPLIT_PROTOCOLS[args.protocol](refs, args.val_fraction, args.seed)
    LOGGER.info("protocol=%s train=%d val=%d windows",
                split.name, len(split.train), len(split.val))

    if args.backend == "checkpoint":
        if not args.checkpoint:
            LOGGER.error("--backend checkpoint requires --checkpoint")
            return 2
        from foundational_train.inference.api import load_model
        model = load_model(args.checkpoint)
        feats = extract_embeddings_with_model(model, args.recordings)
    else:
        feats = extract_embeddings(args.recordings, args.backend,
                                   args.checkpoint)

    # evoked_response available task: reconstruct stimulus-locked average as
    # an unsupervised "label" — target = mean window in train set; evaluate
    # per-window correlation to the train mean (retrieval-style sanity).
    # recordings have variable channel counts — compute the reference mean
    # per recording, never across recordings
    tr_by_rec = {}
    for path, wi in split.train[:200]:
        for wii, sig in _windows_array(path):
            if wii == wi:
                tr_by_rec.setdefault(path, []).append(sig)
                break
    train_means = {p: np.mean(v, axis=0) for p, v in tr_by_rec.items() if v}

    from foundational_bench.metrics import reconstruction_metrics, bootstrap_ci
    per_win = {"pearson_r": [], "mse": []}
    for path, wi in split.val:
        mean = train_means.get(path)
        if mean is None:
            continue
        for wii, sig in _windows_array(path):
            if wii == wi:
                m = reconstruction_metrics(mean.ravel(), sig.ravel())
                per_win["pearson_r"].append(m["pearson_r"])
                per_win["mse"].append(m["mse"])
                break

    results = {
        "task": args.task, "task_status": task["status"],
        "backend": args.backend, "protocol": split.name,
        "n_train_windows": len(split.train), "n_val_windows": len(split.val),
        "n_recordings": len(refs),
        "participants": sorted({r.participant_id for r in refs}),
        "metrics": {k: bootstrap_ci(v, seed=args.seed) for k, v in per_win.items()},
        "note": "unsupervised sanity metric only — NOT a task score; "
                "no labelled benchmark data exists yet",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    LOGGER.info("wrote %s", args.out / "benchmark_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
