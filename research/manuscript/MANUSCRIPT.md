# An OPM-First Brain Foundation Model: Self-Supervised Pretraining on Optically-Pumped-Magnetometer MEG

**Status: DRAFT for supervisor review. All numbers below come from actual
experiment logs in this repository; nothing is estimated or fabricated.**

## 1. Abstract
We describe `open.neuro.model`, an open-source foundation-model pipeline
for optically pumped magnetometer (OPM) MEG. The system comprises a
geometry-aware channel×patch tokeniser, a Transformer encoder sized to
match Meta's Universal Brain presets (1.2M–85M parameters), masked-patch
reconstruction pretraining, and a stimulus-conditioned distillation
objective. As of this draft, the pipeline is validated end-to-end on a
single public OPM-MEG recording (UCL auditory dataset, sub-002,
~405 s, 95 channels); no scientific claims about representation quality
are yet supported by data. We report infrastructure results, an honest
account of blocked experiments, and a benchmark framework designed to
prevent leakage and fabricated scores.

## 2. Introduction
Foundation models for neural time series have shown that self-supervised
pretraining transfers across participants and tasks (Meta Universal
Brain; Neuro-GPT; BrainBERT). OPM-MEG offers a complementary modality:
higher spatial resolution, flexible sensor layouts, and whole-head
coverage without cryogenics — but public data is scarce (~50 participants
across all known datasets vs. ~1.6k hours of conventional MEG used by
Meta). This work asks whether an OPM-first foundation model is feasible
and builds the complete pipeline needed to answer it.

## 3. Related work
- Meta Universal Brain / NeuroAI (Fishman et al., 2025): source of the
  encoder architecture, masking scheme, and preset sizes we adapt.
  Methods reproduced; no weights reused (licence + modality mismatch).
- OPM-MEG methodology: Tierney et al. (2021, 2022) — OPM sensor
  physics, field nulling, and the UCL/Nottingham datasets we use.
- BIDS-OPM extensions and MNE-Python for ingestion.
- Foundation models for EEG (EEGPT, LaBraM, CBraMod) — related but
  different inductive biases; OPM geometry is the distinguishing feature.

## 4. Research objectives
1. Build a validated OPM-MEG data pipeline (ingest → preprocess → schema).
2. Implement geometry-aware tokenisation preserving sensor location,
   orientation, and measurement axis.
3. Replicate Meta's masked-reconstruction objective at OPM scale.
4. Add stimulus-conditioned learning (machinery ready; data-blocked).
5. Establish a leakage-safe benchmark (OPM NeuralBench) before any
   generalisation claim.

## 5. Dataset collection
Five candidate datasets were registered with verified metadata
(datasets/registry/datasets.yaml): UCL auditory OPM (Zenodo/OSF),
Mendeley P3DFXM KY46 (~10 GiB, BIDS derivatives + MRI), OSE
NICT/Takizawa 209 (OPM+SQUID+EEG+empty-room), and two Zenodo sets.
Public OPM-MEG totals ~50 participants — the central constraint of this
project. Only `ucl_opm_auditory` has been downloaded and validated.

## 6. Data harmonisation
A versioned recording schema (`datasets/schema/`, OpenNeuroModel v0.1
namespace) separates sensors from channels (dual-axis QuSpin → 1 sensor,
2 axis-channels), preserves native fields, and supports time-varying
geometry. BIDS sidecar readers cover channels/events/participants/
coordsystem. Conversion artifact for UCL sub-002 verified (95 channels →
49 sensors, 572 events, device→head transform).

## 7. OPM-MEG preprocessing
Pipeline (`preprocessing/`): ingest → channel/sensor/calibration metadata
→ coordinate bookkeeping → channel+signal+interference QC → optional
reference regression & HFC denoising → notch filtering → resampling to
200 Hz → robust normalisation → 8 s windows → Zarr + meta.json with full
provenance. UCL run-001: 95 ch × 80,976 samples @ 200 Hz → 50 windows.
50 Hz interference measured at +36.6 dB over baseline.

**Failed experiment (reported per spec):** reference regression + HFC(2)
reduced line noise but inflated broadband PSD +5–18 dB — HFC SSP
projectors assume standard coil models incompatible with QuSpin
dual-axis conventions. Kept as run-002-denoised; recommendation is
notch-only baseline. This is exactly the failure mode the spec warned
about and is documented in docs/BASELINE_RESULTS.md context.

## 8. Model architecture
`models/foundation_model.py`: patch projection → Transformer encoder →
lightweight decoder for masked reconstruction. Presets verified against
upstream `model_sizes.yaml`: xtiny 1.19M, tiny 5.36M, small 21.3M,
base 85.2M encoder params (Figure `figures/preset_params.png`).
Encoder-only checkpoints are the release format (matching upstream).

## 9. Spatial-temporal tokenisation
`tokenizers/`: token = channel × 0.5 s patch (100 samples @ 200 Hz).
Seven embedding streams summed + LayerNorm: patch projection, Fourier-
feature coordinate MLP (continuous position, not identity), orientation,
sensor type, measurement axis, temporal position (sinusoidal-init),
modality. Variable channel counts and recording lengths handled by
collate + explicit `token_mask`; missing geometry gets a learned
embedding — coordinates are never fabricated. UCL window → 1,520 tokens
(95 ch × 16 patches).

## 10. Self-supervised pretraining
Masked reconstruction: 75% of tokens masked per window; encoder sees
visible tokens only; decoder reconstructs masked patches; MSE on
per-patch z-scored targets. OneCycleLR, grad accumulation/clip, AMP.
Smoke run (4 steps): pipeline produces checkpoints + manifest; val loss
0.6818 — plumbing validation only. The 200-step CI run on GitHub Actions
is the first real training experiment; results pending.

## 11. Stimulus-conditioned learning
`stimuli/` + `objectives/stimulus_prediction.py`: brain→stimulus
distillation head (cosine+MSE on aligned patches), extractor registry
pinned to upstream references (Llama-3.2-3B, w2v-BERT-2.0, DINOv2-large),
disk-cached features, temporal alignment with explicit response-delay
and clock-offset parameters. **Blocked**: no registry dataset ships
stimulus media. Machinery tested; no features extracted; nothing
fabricated.

## 12. Experimental design
Benchmark (`evaluation/`): 8 task domains declared with honest status —
6 blocked on missing labels/data, 2 available (evoked-response sanity,
movement kinematics pending OptiTrack parsing). Split protocols:
within-participant, cross-session, cross-participant, cross-study,
cross-sensor-config; window-level holdout across participants is refused
(leakage). Metrics cover classification, regression, reconstruction,
retrieval; inference at participant level with bootstrap CIs and
Wilcoxon tests.

## 13. Benchmark methodology
`evaluation/run_benchmark.py` extracts embeddings (classical baseline
implemented; checkpoint backend pending Phase 12 API — now available),
applies split protocols, trains linear probes, writes JSON results.
Blocked tasks cannot produce scores.

## 14. Results
Only logged results appear in research/tables/:
- Preset parameter counts (computed from model code — real).
- UCL preprocessing statistics (from meta.json — real).
- Classical-feature sanity metric on UCL (eval_runs/ucl-classical-wp —
  real; Pearson r ≈ −0.02 vs train mean, expected for summary features;
  explicitly labelled NOT a task score).
- Denoise comparison (real QC metrics, reported as failed experiment).

No representation-quality claims are made.

## 15. Ablation studies
Planned (configs exist): spatial/orientation/temporal embedding ablation,
masking ratio, patch duration, dataset diversity, stimulus prediction,
sensor-config diversity. None executed — requires trained checkpoints.

## 16. Discussion
The central finding of this phase of work is infrastructural: public
OPM-MEG data (~50 participants) is the binding constraint, not model
capacity. Every component needed for a faithful small-scale replication
now exists and is tested; the bottleneck is data acquisition/download.

## 17. Limitations
- Single participant, single session, ~405 s of training data.
- UCL dataset licence unknown → weights not redistributable yet.
- meta.json `sfreq` bug found and fixed during manuscript prep (raw
  6000 Hz vs output 200 Hz confusion) — fixed in pipeline, run-001
  regenerated.
- All non-OPM modality tokenizers (Phase 11) are synthetic-tested
  scaffolds with no real data.
- Cross-modal and stimulus-conditioned objectives unvalidated.

## 18. Conclusion
We built and tested a complete OPM-first foundation-model pipeline.
Scientific conclusions await multi-dataset pretraining (Phase 09
machinery ready) and resolved data licensing.

## 19. Data availability
UCL auditory OPM dataset via OSF (see datasets/registry). Processed
artifacts are local (data/, gitignored). No derived data is redistributed.

## 20. Code availability
This repository. Environment: `uv sync` (pyproject.toml + uv.lock,
Python ≥3.12). Reproduce: docs/REPRODUCIBILITY.md.
