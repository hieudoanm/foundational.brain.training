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


## Layout (neuroai-style monorepo)
- `foundational-fetch/` — dataset registry, downloaders, validators
- `foundational-set/` — preprocessing→Zarr pipeline, tokenisers, recording schema
- `foundational-train/` — models, objectives, training, stimuli, inference, UBE adapter
- `foundational-bench/` — OPM NeuralBench evaluation suite
- `foundational-report/` — run QC + event alignment + HTML/JSON reports
- `research/` — manuscript draft, figures, tables, references
- `docs/` — all design/audit docs; `prompts/` kept local (gitignored)
- `configs/`, `tests/`, `examples/` — shared configs, test suite, examples

Each `foundational-*` dir is a self-contained subproject (README inside).
Packages are imported as `foundational_fetch`, `foundational_set`, ... —
add the subproject dirs to `PYTHONPATH` (pytest does this automatically).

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
