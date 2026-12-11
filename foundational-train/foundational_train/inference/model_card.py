"""Generate a model-card markdown from a training run manifest + eval JSONs.

Used by the release workflow as the GitHub release body — the card IS
the release notes. HF universal-brain style: one-line summary, spec
table, usage, eval numbers, honest limitations, provenance.

    .venv/bin/python -m foundational_train.inference.model_card \
        runs/multi-x/run_manifest.json --eval bench_results.json ... \
        --out MODEL_CARD.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(p: str | Path) -> dict:
    return json.loads(Path(p).read_text())


def render_card(manifest: dict, evals: list[dict], name: str) -> str:
    cfg = manifest.get("config", {})
    model = cfg.get("model", {})
    tok = cfg.get("tokenizer", {})
    stim = cfg.get("stimulus") or {}
    n_params = manifest.get("n_params")
    participants = manifest.get("participants") or []
    split = manifest.get("split", {})

    lines = [
        f"# {name}",
        "",
        "**OPM-MEG foundation model checkpoint** — masked-autoencoder "
        "encoder trained on public OPM-MEG recordings"
        + (", with stimulus-conditioned distillation" if stim else "")
        + ".",
        "",
        "## Specs",
        "",
        "| | |",
        "|---|---|",
        f"| Preset | `{model.get('preset', '?')}` |",
        f"| Parameters | {n_params:,} |" if n_params else "| Parameters | ? |",
        f"| Tokenizer | patch={tok.get('patch_samples', '?')} samples, "
        f"d_model={tok.get('d_model', '?')} |",
        f"| Objective | masked reconstruction"
        + (f" + stimulus ({stim.get('metric', '?')}, "
           f"w={stim.get('weight', '?')})" if stim else "") + " |",
        f"| Recordings | {manifest.get('n_train_windows', '?')} train / "
        f"{manifest.get('n_val_windows', '?')} val windows |",
        f"| Participants | {len(participants) or 'single-subject'} |",
        f"| Split | {split.get('mode', '?')} holdout |",
        f"| Git commit | `{manifest.get('git_commit', '?')}` |",
        "",
        "## Usage",
        "",
        "```python",
        "from foundational_train.inference.api import load_model",
        "",
        f"model = load_model('{name}.pt')",
        "out = model.encode('path/to/preprocessed/run')   # per_window (W,d)",
        "```",
        "",
    ]

    if evals:
        lines += ["## Evaluation", ""]
        for e in evals:
            label = e.get("label") or e.get("task") or e.get("backend", "eval")
            lines.append(f"### {label}")
            lines.append("")
            metrics = e.get("metrics") or {}
            if metrics:
                lines += ["| metric | mean | 95% CI | n |", "|---|---|---|---|"]
                for k, v in metrics.items():
                    if isinstance(v, dict) and "mean" in v:
                        lines.append(
                            f"| {k} | {v['mean']:.3f} | "
                            f"[{v.get('ci_lo', float('nan')):.3f}, "
                            f"{v.get('ci_hi', float('nan')):.3f}] | "
                            f"{v.get('n', '?')} |")
                    else:
                        lines.append(f"| {k} | {v} | | |")
                lines.append("")
            for k in ("note", "task_status"):
                if e.get(k):
                    lines.append(f"*{e[k]}*")
                    lines.append("")

    lines += [
        "## Limitations",
        "",
        "- Pipeline-validation scale: hundreds of hours at most, single "
        "modality (OPM-MEG), no cross-device pretraining yet.",
        "- Checkpoint encodes 200 Hz / 0.5 s patches over up to ~170 "
        "channels; other montages need the recorded channel vocabulary.",
        "- Stimulus-conditioned runs depend on the feature extractor "
        "and clock alignment used at training time.",
        "",
        "## Provenance",
        "",
        f"- Trained by `foundational.brain.training` @ `{manifest.get('git_commit', '?')}`",
        f"- Data: {manifest.get('data_config') or manifest.get('recording') or '?'}",
        "- License: same as this repository (MIT)",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--eval", type=Path, action="append", default=[],
                   help="benchmark_results.json / neuralbench summary.json")
    p.add_argument("--name", required=True, help="release/model name")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    manifest = _load(args.manifest)
    evals = []
    for ep in args.eval:
        d = _load(ep)
        d.setdefault("label", Path(ep).stem)
        evals.append(d)
    card = render_card(manifest, evals, args.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(card)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
