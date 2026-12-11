"""Run a release OPM checkpoint through neuralbench.evaluate_model.

    .venv/bin/python examples/neuralbench_eval.py \
        --checkpoint artifacts/ucl-xtiny-release.pt --task p3

Requires the optional ``neuralbench`` package (not a project dep):
``uv pip install neuralbench`` and a NEURALBENCH_CONFIG json — see
.github/workflows/eval-neuralbench.yml for a working non-interactive setup.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default="p3")
    p.add_argument("--name", default="opm-checkpoint")
    p.add_argument("--sfreq", type=float, default=120.0,
                   help="neuralbench MEG resample rate the wrapper expects")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--debug", action="store_true",
                   help="neuralbench debug mode: tiny experiments, sanity check only")
    p.add_argument("--quiet", action="store_true",
                   help="only warnings and above from neural* loggers")
    args = p.parse_args(argv)

    if not os.environ.get("NEURALBENCH_CONFIG"):
        raise SystemExit("NEURALBENCH_CONFIG must point to a config json "
                         "(USER/ENTITY_NAME/DATA_DIR/...); see eval-neuralbench.yml")

    # neuralbench/neuralset log phases (download, cache warm-up, per-epoch
    # probe training) at INFO but never configure logging themselves —
    # without this the eval is silent for its whole runtime on CI.
    import logging
    import sys
    level = logging.WARNING if args.quiet else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in ("neuralbench", "neuralset", "neuralfetch",
                 "neuraltrain", "datalad"):
        lg = logging.getLogger(name)
        lg.setLevel(level)
        lg.addHandler(handler)

    from neuralbench import evaluate_model
    from foundational_bench.neuroai import OPMNeuroBenchModel

    model = OPMNeuroBenchModel(args.checkpoint, sfreq=args.sfreq)
    df = evaluate_model(model, "meg", task=args.task, name=args.name,
                        debug=args.debug)
    print(df.to_string())

    out = args.out or Path("eval_runs") / f"neuralbench-meg-{args.task}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "task": args.task, "name": args.name,
        "checkpoint": args.checkpoint, "sfreq": args.sfreq,
        "columns": list(df.columns),
        "rows": df.astype(str).to_dict("records"),
    }, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
