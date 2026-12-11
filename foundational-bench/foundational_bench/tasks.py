"""Benchmark task registry (Phase 10).

Tasks are declared only where labelled data plausibly exists; each entry
records data requirements. ``status`` is honest: blocked tasks cannot
produce scores and the runner refuses to emit fabricated numbers.
"""

from __future__ import annotations

TASKS: dict[str, dict] = {
    "auditory_evoked": {
        "kind": "classification|regression",
        "requires": "stimulus-class or response labels per window",
        "data": "ucl_opm_auditory has 572 stim events (onsets only, no classes)",
        "status": "blocked_no_labels",
    },
    "somatosensory": {
        "kind": "classification",
        "requires": "stimulus modality labels",
        "data": "no registry dataset has labelled somatosensory trials",
        "status": "blocked_no_data",
    },
    "motor": {
        "kind": "regression",
        "requires": "kinematic labels (EMG/pose/accelerometer)",
        "data": "zenodo_8161058 has video+MEG (unvalidated)",
        "status": "blocked_unvalidated",
    },
    "oscillatory": {
        "kind": "regression|classification",
        "requires": "band-power or oscillation labels",
        "data": "derivable unsupervised; no ground truth in registry",
        "status": "blocked_no_labels",
    },
    "evoked_response": {
        "kind": "regression",
        "requires": "ERP/ERF templates or stimulus-locked averages",
        "data": "ucl events allow stimulus-locked averaging (unsupervised labels)",
        "status": "available_unsupervised",
    },
    "movement_kinematics": {
        "kind": "regression",
        "requires": "motion capture / IMU labels",
        "data": "ucl has OptiTrack head-motion trajectories",
        "status": "available_unvalidated",
    },
    "spatial_representation": {
 "kind": "retrieval",
        "requires": "source-localisation or spatial labels",
        "data": "none in registry",
        "status": "blocked_no_labels",
    },
    "cross_device_transfer": {
        "kind": "all",
        "requires": "paired OPM/SQUID recordings",
        "data": "ose_nictitaku209 pairs OPM+SQUID+EEG (not downloaded)",
        "status": "blocked_unvalidated",
    },
}


def runnable_tasks() -> dict[str, dict]:
    return {k: v for k, v in TASKS.items() if not v["status"].startswith("blocked")}
