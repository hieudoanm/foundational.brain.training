"""Export a training run directory to a release-grade checkpoint.

Training runs save ``checkpoint_step<N>.pt`` (full model+optimizer) without
release metadata. This rebuilds the model from the run manifest's config,
loads the latest step, and writes a ``save_release_checkpoint`` payload that
``inference.api.load_model`` accepts.

    .venv/bin/python -m foundational_train.inference.export RUN_DIR --out model.pt
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


def _latest_checkpoint(run_dir: Path) -> Path:
    ckpts = [p for p in run_dir.glob("checkpoint_step*.pt")
             if re.search(r"step(\d+)", p.name)]
    if not ckpts:
        raise SystemExit(f"no checkpoint_step*.pt in {run_dir}")
    return max(ckpts, key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))


def _build_tokenizer(manifest: dict, run_dir: Path, recording_root: Path):
    """Rebuild the training tokenizer: manifest vocabs first, else the
    recording's meta.json channel metadata."""
    from foundational_set.opm_meg import OPMMegTokenizer, build_vocab
    vocabs = manifest.get("tokenizer_vocabs") or {}
    if vocabs.get("type_vocab"):
        return OPMMegTokenizer(
            patch_samples=vocabs.get("patch_samples", 100),
            d_model=vocabs.get("d_model", 128),
            type_vocab=vocabs["type_vocab"],
            axis_vocab=vocabs.get("axis_vocab") or {"unknown": 0},
            modality_vocab=vocabs.get("modality_vocab") or {"unknown": 0})
    rec = manifest.get("recording")
    meta_path = recording_root / rec / "meta.json" if rec else None
    if not meta_path or not meta_path.exists():
        raise SystemExit(
            "cannot rebuild tokenizer: manifest has no tokenizer_vocabs and "
            f"recording meta not found at {meta_path} — pass --recording-root")
    meta = json.loads(meta_path.read_text())
    tok_cfg = manifest.get("config", {}).get("tokenizer", {})
    chans = [c for c in meta.get("channels", [])
             if c.get("type") in ("mag", "ref_meg", "eeg", "eog", "ecg", "emg")]
    return OPMMegTokenizer(
        patch_samples=int(tok_cfg.get("patch_samples", 100)),
        d_model=int(tok_cfg.get("d_model", 128)),
        type_vocab=build_vocab([c.get("type", "unknown") for c in chans]),
        axis_vocab=build_vocab(
            [c.get("measurement_axis") or "unknown" for c in chans]))


def export_run(run_dir: str | Path, out: str | Path,
               recording_root: str | Path = ".") -> Path:
    run_dir = Path(run_dir)
    recording_root = Path(recording_root)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    cfg = manifest.get("config", {})
    tok_cfg = cfg.get("tokenizer", {})
    preset = cfg.get("model", {}).get("preset", "tiny")

    ckpt_path = _latest_checkpoint(run_dir)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    tokenizer = _build_tokenizer(manifest, run_dir, recording_root)
    from foundational_train.models.foundation_model import FoundationModel
    model = FoundationModel.from_preset(
        preset, token_dim=tokenizer.d_model,
        patch_samples=tokenizer.patch_samples, tokenizer=tokenizer)
    model.load_state_dict(ck["model"])
    model.eval()

    from foundational_train.inference.checkpoints import (
        build_metadata, save_release_checkpoint)
    meta = build_metadata(
        model_size=preset,
        training_objective=cfg.get("loss", "masked_reconstruction"),
        dataset_manifest={
            "run_dir": str(run_dir),
            "recording": manifest.get("recording"),
            "data_config": manifest.get("data_config"),
            "n_params": manifest.get("n_params"),
        },
        dataset_licences={},
        training_config=cfg,
        preprocessing_config={},
        tokenizer_config=tok_cfg,
        git_commit=ck.get("git_commit", "unknown"),
        training_duration_s=manifest.get("training_duration_s") or 0.0,
        seed=manifest.get("seed", 0),
        evaluation_results={},
    )
    return save_release_checkpoint(model, tokenizer, out, meta)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="foundational_train.inference.export")
    p.add_argument("run_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--recording-root", default=".",
                   help="root that manifest['recording'] paths resolve against")
    args = p.parse_args(argv)
    path = export_run(args.run_dir, args.out, args.recording_root)
    print(f"exported {args.run_dir} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
