# Model Card — opm-foundation (v0.1.0, scaffold)

## Summary
Self-supervised OPM-MEG foundation model: channel×patch tokens with
geometry-aware embeddings, Transformer encoder, masked-patch
reconstruction decoder. Status: **pipeline-validated, not yet a trained
release** — no release checkpoint exists yet; the CI 200-step run
(`.github/workflows/pretrain.yml`) produces the first candidate.

## Architecture
- Presets: xtiny 1.19M / tiny 5.36M / small 21.3M / base 85.2M encoder
  params (verified vs upstream Meta Universal Brain sizes).
- Token = channel × 0.5 s patch (patch_samples configurable).
- Embeddings: patch projection + Fourier-feature coords + orientation +
  channel type + measurement axis + temporal position + modality.

## Intended use
Research on OPM-MEG representation learning; embedding extraction for
downstream probes (evaluation/). NOT for clinical diagnosis, NOT for
claiming interpretability of embeddings as brain maps.

## Training data
UCL auditory OPM dataset (sub-002 run-001 only so far, ~400 s).
Licence: **unknown — unresolved**; weights trained on it cannot be
redistributed until licensing is clarified. See DATASET_LICENSING.md.

## Known limitations / failure cases
- Single participant, single session, single task → no generalisation
  claims possible.
- Denoise experiment showed ref-regression+HFC hurt UCL data; only
  notch-filtered baseline is trustworthy.
- No stimulus supervision yet (no stimulus media in registry).
- CPU inference verified for xtiny; larger presets untested on CPU.

## Checkpoint metadata
`inference/checkpoints.py` enforces 13 required fields (family, size,
architecture version, objective, dataset manifest+licences, train/preproc/
tokenizer configs, git commit, duration, seed, eval results).
`save_release_checkpoint` refuses incomplete metadata.

## Citation
Cite this repo + dataset papers (see research/references/). Meta
Universal Brain methods are reproduced/adapted, not original.
