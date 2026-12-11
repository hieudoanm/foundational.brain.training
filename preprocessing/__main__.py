"""CLI: python -m preprocessing <recording_or_dir> <out_dir> [--config cfg.yaml]

Reproducible example (UCL OPM auditory):

    .venv/bin/python -m preprocessing \
        data/ucl_opm_auditory/extracted/auditory_OPM_stationary/sub-002/ses-001/meg \
        data/ucl_opm_auditory/preprocessed/run-001 \
        --config preprocessing/configs/ucl_baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PreprocessConfig
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="preprocessing")
    p.add_argument("recording", type=Path, help="recording file or session dir")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--reference-regression", action="store_true",
                   help="enable ref-sensor regression (check assumptions first)")
    p.add_argument("--hfc", type=int, default=0, metavar="ORDER",
                   help="enable HFC with given order (1 or 2)")
    args = p.parse_args(argv)

    cfg = PreprocessConfig.from_yaml(args.config) if args.config else PreprocessConfig()
    if args.reference_regression:
        cfg.denoise.reference_regression = True
    if args.hfc:
        cfg.denoise.hfc = True
        cfg.denoise.hfc_order = args.hfc

    result = run_pipeline(args.recording, args.out_dir, cfg)
    print(json.dumps({k: v for k, v in result.items() if k != "meta"}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
