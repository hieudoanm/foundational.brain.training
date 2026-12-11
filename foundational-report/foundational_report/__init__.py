"""Data-quality and event-alignment reporting for preprocessed runs.

Inspired by Meta's neuralreport: inspects a foundational_set output
directory (``signals.zarr`` + ``meta.json``), checks signal QC and
event alignment, runs a simple evoked-response probe, and emits a
self-contained HTML report plus a machine-readable JSON record.
"""
