"""Evaluation probes (Phase 10): frozen linear probe, linear-probe FT,
full FT, feature retrieval. Torch-only where training is needed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ProbeResult:
    mode: str            # frozen_linear | linear_ft | full_ft | retrieval
    metrics: dict
    predictions: np.ndarray | None = None


class LinearProbe(nn.Module):
    """Frozen-feature linear classifier/regressor."""

    def __init__(self, in_dim: int, n_classes: int | None = None,
                 out_dim: int = 1):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes or out_dim)

    def forward(self, x):
        return self.fc(x)


def train_linear_probe(X_train, y_train, X_val=None, y_val=None,
                       task: str = "classification", n_classes: int | None = None,
                       epochs: int = 50, lr: float = 1e-2, seed: int = 0,
                       device: str = "cpu") -> tuple[nn.Module, list[dict]]:
    """Train a linear head on frozen features. Returns (model, history)."""
    torch.manual_seed(seed)
    Xtr = torch.as_tensor(np.asarray(X_train), dtype=torch.float32)
    ytr = torch.as_tensor(np.asarray(y_train))
    in_dim = Xtr.shape[-1] if Xtr.ndim > 1 else Xtr.shape[0]
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    if task == "classification":
        model = LinearProbe(in_dim, n_classes=n_classes).to(device)
        loss_fn = nn.CrossEntropyLoss()
        ytr = ytr.long()
    else:
        model = LinearProbe(in_dim, out_dim=1).to(device)
        loss_fn = nn.MSELoss()
        ytr = ytr.float().view(-1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    history = []
    for ep in range(epochs):
        opt.zero_grad()
        out = model(Xtr)
        if task == "classification":
            out = out.view(-1, n_classes or out.shape[-1])
        loss = loss_fn(out, ytr)
        loss.backward()
        opt.step()
        history.append({"epoch": ep, "loss": float(loss.detach())})
    return model, history


def predict(model: nn.Module, X, task: str = "classification",
            n_classes: int | None = None) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        if Xt.ndim == 1:
            Xt = Xt[:, None]
        out = model(Xt)
        if task == "classification":
            return out.argmax(-1).cpu().numpy()
        return out.squeeze(-1).cpu().numpy()


def evaluate_probe(model, X, y, task="classification", n_classes=None,
                   **metric_kwargs) -> dict:
    from .metrics import (accuracy, balanced_accuracy, macro_f1, auroc,
                          regression_metrics)
    pred = predict(model, X, task=task, n_classes=n_classes)
    y = np.asarray(y)
    if task == "classification":
        m = {"accuracy": accuracy(y, pred),
             "balanced_accuracy": balanced_accuracy(y, pred),
             "macro_f1": macro_f1(y, pred)}
        if len(np.unique(y)) == 2:
            try:
                scores = model(torch.as_tensor(np.asarray(X), dtype=torch.float32)
                               .view(len(X), -1) if np.asarray(X).ndim == 1
                               else torch.as_tensor(np.asarray(X), dtype=torch.float32))
                if scores.ndim > 2:
                    scores = scores.mean(dim=tuple(range(1, scores.ndim - 1)))
                pos = scores[:, 1] if scores.shape[-1] > 1 else scores.squeeze(-1)
                m["auroc"] = auroc(y, pos.detach().numpy())
            except Exception:
                m["auroc"] = float("nan")
        return m
    return regression_metrics(y, pred)
