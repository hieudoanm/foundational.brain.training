# Multimodal Architecture (Phase 11)

Shared Transformer encoder + modality-specific tokenizers/adapters.
Nothing is forced into an identical raw representation: each modality
keeps its own sampling grid, channel semantics, and geometry convention.

| modality | file | tokens | geometry | special handling |
|---|---|---|---|---|
| OPM-MEG | `opm_meg.py` (Phase 05) | sensor-axis × 0.5 s patch | loc + orientation + cal | dual-axis QuSpin |
| SQUID-MEG | `meg.py` | channel × patch | position + coil orientation | mag/grad/planar axes; planar gradiometer = 2 axis-channels |
| EEG | `eeg.py` | electrode × patch | position only (scalar potential) | `EEGReferenceEmbed` for reference config; variable montages via geometry |
| iEEG | `ieeg.py` | contact × patch | MNI/native position | sEEG/ECoG/DBS types; region label recommended |
| fMRI | `fmri.py` | ROI/vertex × TR-window | centroid (MNI/surface) | BOLD has no orientation; requires regular TR grid |
| fNIRS | `fnirs.py` | source-detector pair × patch | midpoint + SD axis | HbO/HbR as two axes |
| structural MRI | `structural_mri.py` | region/anatomy token | atlas centroid | NOT time-series; anatomy encoder, status: scaffold |

## Design rules enforced
- Missing geometry → explicit missing flag + learned embedding, never
  fabricated coordinates (shared `GeometryEmbed`).
- Channel types/axes/modalities are vocab embeddings per modality —
  `unknown` bucket always present.
- Each tokenizer exposes a `validate_*` function returning problems;
  modalities must pass before joint training (per spec).
- modality_vocab isolates modalities in embedding space; joint training
  adds a modality token per stream.

## Status
All 6 new tokenizers pass synthetic-input tests (8 tests). NO real
non-OPM data has been ingested — modality loaders are Phase 12+
scope; treat all non-OPM paths as unvalidated scaffolds.
