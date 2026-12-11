# Cross-Modal Training (Phase 11)

## Pairing policy (hard rule)
Positive pairs ONLY from simultaneous/paired recordings of the SAME
participant doing the SAME task (e.g. OSE dataset's OPM+SQUID+EEG
simultaneous capture). Recordings from different participants or
different tasks are NEVER positive pairs — enforced by requiring
`pair_id` metadata at data-pipeline level before any contrastive loss
is enabled.

## Candidate objectives (investigated, not yet implemented)
1. **Paired-modality training** — shared encoder, modality-specific
   input projections; losses summed per modality. Lowest risk; needs
   paired data (only OSE candidate, unvalidated).
2. **Contrastive alignment** — InfoNCE between modality embeddings of
   the same window. Needs paired data + careful negative mining
   (same participant different task = hard negative, not positive).
3. **Masked cross-modal reconstruction** — mask modality A tokens,
   reconstruct from modality B context. Needs paired data.
4. **Shared latent space** — modality-invariant bottleneck. Highest
   risk of collapsing modality-specific information; defer.

## Missing-modality handling
Token masks already support per-channel validity; extend to per-modality
streams: a batch may contain {opm, eeg} subsets; absent modalities
contribute zero tokens, never imputed signals.

## Current claim status
NO cross-modal generalisation is claimed. All non-OPM tokenizers are
synthetic-tested scaffolds; the only real multimodal dataset candidate
(OSE NICT/Takizawa 209) is registered but not downloaded/validated.
