"""Data layer: OPM-MEG preprocessing + geometry-aware tokenisers.

OPM-MEG ingestion and foundational_set.

Converts heterogeneous OPM recordings into a common internal representation
(Zarr signals + JSON metadata) with full provenance. Filtering, denoising
(reference regression / HFC) and normalisation are all opt-in via config.
"""
