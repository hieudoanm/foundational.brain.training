"""Benchmark metrics — numpy-only (no scipy/sklearn dependency)."""

from __future__ import annotations

import math

import numpy as np


def _safe_div(a, b):
    return float(a / b) if b else 0.0


# ---------- classification ----------

def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return _safe_div((y_true == y_pred).sum(), len(y_true))


def balanced_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true)
    if len(classes) == 0:
        return 0.0
    recs = []
    for c in classes:
        m = y_true == c
        recs.append(_safe_div((y_pred[m] == c).sum(), m.sum()))
    return float(np.mean(recs))


def macro_f1(y_true, y_pred, labels=None) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true) if labels is None else np.asarray(labels)
    f1s = []
    for c in classes:
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        p = _safe_div(tp, tp + fp); r = _safe_div(tp, tp + fn)
        f1s.append(_safe_div(2 * p * r, p + r))
    return float(np.mean(f1s)) if f1s else 0.0


def auroc(y_true, y_score) -> float:
    """Rank-statistic AUROC for binary labels (Mann-Whitney U)."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    pos, neg = y_score[y_true == 1], y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # average ranks for ties
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[y_true == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---------- regression ----------

def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    if y_true.std() > 0 and y_pred.std() > 0:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = float("nan")
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "pearson_r": r, "r2": r2}


# ---------- reconstruction ----------

def reconstruction_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = float(((y_pred - y_true) ** 2).mean())
    if y_true.std() > 0 and y_pred.std() > 0:
        r = float(np.corrcoef(y_true.ravel(), y_pred.ravel())[0, 1])
    else:
        r = float("nan")
    # spectral reconstruction error: relative L2 in rfft magnitude domain
    Y = np.abs(np.fft.rfft(y_true, axis=-1))
    P = np.abs(np.fft.rfft(y_pred, axis=-1))
    spec = float(np.sqrt(((P - Y) ** 2).mean() / (Y ** 2).mean()))
    return {"mse": mse, "pearson_r": r, "spectral_rel_l2": spec}


# ---------- retrieval ----------

def recall_at_k(query_emb, gallery_emb, labels, k: int = 5,
                exclude_self: bool = True) -> dict:
    """query/gallery embeddings (N,D), integer labels. Returns recall@1..k."""
    q = np.asarray(query_emb, dtype=np.float64)
    g = np.asarray(gallery_emb, dtype=np.float64)
    labels = np.asarray(labels)
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    sims = qn @ gn.T
    out = {}
    for kk in (1, 5, 10):
        if kk > k:
            continue
        hits = 0
        for i in range(len(q)):
            order = np.argsort(-sims[i])
            if exclude_self and len(g) == len(q):
                order = order[order != i]
            top = order[:kk]
            hits += int(np.any(labels[top] == labels[i]))
        out[f"recall@{kk}"] = _safe_div(hits, len(q))
    return out


# ---------- statistics ----------

def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0, unit: str = "window") -> dict:
    """Bootstrap CI over the given 1-D array.

    NOTE: this resamples the provided array. For participant-level
    inference, pass participant-level aggregates (see
    aggregate_by_participant) — resampling windows overstates n.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "n": 0, "unit": unit}
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(v.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n": int(len(v)), "unit": unit}


def aggregate_by_participant(per_window: dict[str, np.ndarray],
                             window_pid: np.ndarray) -> dict[str, np.ndarray]:
    """Collapse per-window metric arrays to per-participant means — the
    correct unit for inference when windows of one participant are
    correlated."""
    out = {}
    pids = np.unique(window_pid)
    for key, vals in per_window.items():
        vals = np.asarray(vals, dtype=np.float64)
        per_p = [np.nanmean(vals[window_pid == p]) for p in pids]
        out[key] = np.asarray(per_p)
    return {"values": out, "participant_ids": pids}


def wilcoxon_paired(a, b) -> dict:
    """Wilcoxon signed-rank test on paired samples (numpy implementation)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d = d[np.isfinite(d) & (d != 0)]
    n = len(d)
    if n < 5:
        return {"statistic": float("nan"), "p_value": float("nan"),
                "note": "too few pairs for Wilcoxon"}
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    w = min(w_pos, w_neg)
    # normal approx with continuity correction
    mu = n * (n + 1) / 4
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w - mu - 0.5 * np.sign(w - mu)) / sigma
    # two-sided normal p (erf approximation)
    p = float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / np.sqrt(2)))))
    return {"statistic": w, "p_value": p, "n_pairs": n,
            "note": "normal approximation; use exact for n<25"}
