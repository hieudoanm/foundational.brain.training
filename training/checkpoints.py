"""Training checkpoint artifacts: model, encoder-only, optimiser, scheduler,
config, manifests, seed, git hash, logs."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import torch


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def save_training_checkpoint(out_dir: str | Path, *, model, optimizer, scheduler,
                             epoch: int, step: int, metrics: dict,
                             extra: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "encoder": model.encoder_state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "epoch": epoch, "step": step, "metrics": metrics,
        "git_commit": git_commit(), "saved_at": time.time(),
    }
    if extra:
        payload.update(extra)
    path = out / f"checkpoint_step{step}.pt"
    torch.save(payload, path)
    torch.save(payload["encoder"], out / f"encoder_step{step}.pt")
    return path


def write_run_manifest(out_dir: str | Path, manifest: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path
