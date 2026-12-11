"""OPM-MEG ingestion and preprocessing.

Converts heterogeneous OPM recordings into a common internal representation
(Zarr signals + JSON metadata) with full provenance. Filtering, denoising
(reference regression / HFC) and normalisation are all opt-in via config.
"""
