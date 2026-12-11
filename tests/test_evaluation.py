"""Phase 10 tests: metrics correctness, splits, probe, task gating."""

from __future__ import annotations

import numpy as np
import pytest

from foundational_bench.metrics import (
    accuracy, auroc, balanced_accuracy, macro_f1, recall_at_k,
    regression_metrics, reconstruction_metrics, bootstrap_ci,
    aggregate_by_participant, wilcoxon_paired)
from foundational_bench.splits import SPLIT_PROTOCOLS
from foundational_bench.tasks import TASKS, runnable_tasks
from foundational_bench.probes import train_linear_probe, evaluate_probe
from foundational_bench.baselines import classical_features
from foundational_train.training.data_pipeline import RecordingRef


def test_classification_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    assert accuracy(y, p) == 0.75
    assert balanced_accuracy(y, p) == pytest.approx(0.75)
    assert 0 < macro_f1(y, p) < 1
    assert auroc(y, np.array([0.1, 0.4, 0.6, 0.9])) == 1.0


def test_regression_and_recon():
    y = np.linspace(0, 1, 50)
    m = regression_metrics(y, y + 0.01 * np.random.default_rng(0).normal(size=50))
    assert m["pearson_r"] > 0.99 and m["mae"] < 0.02
    r = reconstruction_metrics(y, y * 0.5)
    assert r["pearson_r"] == pytest.approx(1.0)
    assert r["spectral_rel_l2"] > 0


def test_recall_at_k():
    emb = np.array([[1, 0], [0, 1], [1, 0.1], [0, 1.1]])
    labels = np.array([0, 1, 0, 1])
    out = recall_at_k(emb, emb, labels, k=1, exclude_self=True)
    assert out["recall@1"] == 1.0


def test_bootstrap_and_participant_agg():
    v = np.random.default_rng(0).normal(size=100)
    ci = bootstrap_ci(v, n_boot=500)
    assert ci["ci_lo"] < ci["mean"] < ci["ci_hi"] and ci["n"] == 100
    pid = np.array(["a"] * 50 + ["b"] * 50)
    agg = aggregate_by_participant({"x": v}, pid)
    assert len(agg["values"]["x"]) == 2


def _ref(path, pid, study, nw):
    return RecordingRef(path=path, study_id=study, participant_id=pid,
                        n_windows=nw, duration_s=0, channels=10)


def test_split_protocols_no_leak():
    refs = [_ref(f"/r{i}", f"p{i}", f"s{i}", 10) for i in range(6)]
    for name, fn in SPLIT_PROTOCOLS.items():
        sp = fn(refs, 0.34, 0)
        tr_pairs = set(sp.train); va_pairs = set(sp.val)
        assert not (tr_pairs & va_pairs), name  # no window crosses boundary
        assert len(sp.train) + len(sp.val) == len(tr_pairs) + len(va_pairs)
        assert len(sp.train) + len(sp.val) == sum(r.n_windows for r in refs)
        if name != "within_participant":
            # recording-level protocols must not share a recording
            assert not ({p for p, _ in sp.train} & {p for p, _ in sp.val}), name


def test_probe_learns_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model, hist = train_linear_probe(X[:150], y[:150], task="classification",
                                    n_classes=2, epochs=300, lr=0.05)
    m = evaluate_probe(model, X[150:], y[150:], task="classification", n_classes=2)
    assert m["accuracy"] > 0.9


def test_task_gating():
    assert "auditory_evoked" in TASKS
    assert TASKS["auditory_evoked"]["status"] == "blocked_no_labels"
    assert "evoked_response" in runnable_tasks()


def test_classical_features_shape():
    sig = np.random.default_rng(0).normal(size=(10, 1600))
    f = classical_features(sig)
    assert f.ndim == 1 and f.size == 10 * 8
