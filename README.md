# foundational.brain.training

OPM-first brain foundation model — self-supervised pretraining on
optically-pumped-magnetometer MEG. Adapted from Meta's Universal Brain
architecture (audited in `docs/META_*.md`), rebuilt for OPM sensor
geometry and the small public OPM-MEG data regime.

[![tests](https://github.com/hieudoanm/foundational.brain.training/actions/workflows/ci.yml/badge.svg)](https://github.com/hieudoanm/foundational.brain.training/actions)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Status
Phases 00–13 complete: dataset registry → preprocessing → recording
schema → geometry-aware tokeniser → model → masked-reconstruction
pretraining → stimulus-conditioning machinery → multi-study pipeline →
benchmark suite → multimodal tokenisers → inference/release packaging →
manuscript draft. **82 tests passing.** No trained release checkpoint
yet — see `docs/RELEASE.md` for blockers (data licence, stimulus media).

## Layout
- `datasets/` — registry, downloaders, validators (Phase 02)
- `preprocessing/` — ingest→QC→denoise→Zarr pipeline (Phase 03)
- `datasets/schema/` — versioned recording schema (Phase 04)
- `tokenizers/` — OPM + multimodal tokenisers (Phases 05, 11)
- `models/`, `objectives/`, `training/` — architecture + pretraining (06–09)
- `stimuli/` — stimulus feature extraction/alignment (08)
- `evaluation/` — OPM NeuralBench (10)
- `inference/`, `adapters/` — standalone inference + UBE adapter (12)
- `research/` — manuscript draft, figures, tables, references (13)
- `docs/` — all design/audit docs; `prompts/` kept local (gitignored)

## Repo layout
Per-package READMEs live in each top-level package directory (neuroai-style
monorepo hygiene). See `CHANGELOG.md`, `CONTRIBUTING.md`, `THIRD_PARTY.md`,
`examples/`.

## Quickstart
```bash
uv sync
.venv/bin/python -m pytest tests/
```
See `docs/REPRODUCIBILITY.md` for the full pipeline commands.

## Honesty policy
No fabricated results: blocked experiments are marked blocked, failed
experiments (denoise) are reported, and every published number traces to
an experiment log.
