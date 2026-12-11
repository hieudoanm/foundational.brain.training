"""Extract stimulus features for every preprocessed run of a dataset.

Discovers video files under the dataset root, matches them to run dirs
(``sub-*_ses-*_task-*_run-*``) by shared entity labels, extracts frame
features, and writes ``stimulus_features.npz`` into each run dir plus a
copy under ``--out`` for artifact upload.

    .venv/bin/python -m foundational_train.stimuli.run_features \
        --dataset-root data/zenodo_8161058 \
        --preprocessed data/zenodo_8161058/preprocessed \
        --out features_out --extractor dinov2-base --sample-fps 3
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np

from .runtime import save_feature_series
from .video_features import extract_video_features

LOGGER = logging.getLogger("run_features")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
_ENTITY = re.compile(r"((?:sub|ses|task|acq)-[A-Za-z0-9]+|run-\d+)")


def run_entities(run_name: str) -> dict[str, str]:
    return {m.group(1).split("-")[0]: m.group(1) for m in _ENTITY.finditer(run_name)}


def match_video(run_name: str, videos: list[Path]) -> tuple[Path | None, int]:
    """-> (video, shared_entity_count); (None, 0) if ambiguous/none."""
    ents = run_entities(run_name)
    scored = []
    for v in videos:
        vent = run_entities(v.stem)
        shared = sum(1 for k, val in ents.items()
                     if vent.get(k) == val)
        # a video naming a *different* run/session for the same task is a mismatch
        conflicts = sum(1 for k in ("run", "ses")
                        if k in ents and k in vent and ents[k] != vent[k])
        if shared and not conflicts:
            scored.append((shared, v))
    if not scored:
        return None, 0
    scored.sort(key=lambda t: -t[0])
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        LOGGER.warning("ambiguous video for %s: %s", run_name,
                       [v.name for _, v in scored[:2]])
        return None, 0
    # subject must agree when present — ses/task/run repeat across subjects;
    # otherwise require >=3 shared entities to avoid cross-recording matches
    top = scored[0]
    vent = run_entities(top[1].stem)
    ents = run_entities(run_name)
    ok = ("sub" in ents and "sub" in vent and ents["sub"] == vent["sub"]
          and top[0] >= 2) or ("sub" not in ents and top[0] >= 3)
    return (top[1], top[0]) if ok else (None, 0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--preprocessed", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extractor", default="dinov2-base")
    p.add_argument("--sample-fps", type=float, default=3.0)
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="feature cache (default <dataset-root>/features)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    videos = [v for v in args.dataset_root.rglob("*")
              if v.suffix.lower() in VIDEO_EXTS]
    LOGGER.info("found %d videos under %s", len(videos), args.dataset_root)

    runs = sorted(d for d in args.preprocessed.iterdir()
                  if d.is_dir() and (d / "meta.json").exists())
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or (args.dataset_root / "features")

    report = {"runs": {}, "skipped": {}}
    for run in runs:
        if (run / "stimulus_features.npz").exists() and not args.overwrite:
            LOGGER.info("%s: stimulus_features.npz exists, skipping", run.name)
            continue
        vid, score = match_video(run.name, videos)
        if vid is None:
            LOGGER.warning("%s: no video match — skipped", run.name)
            report["skipped"][run.name] = "no_video_match"
            continue
        LOGGER.info("%s <- %s", run.name, vid.relative_to(args.dataset_root))
        feats, fps, _cache = extract_video_features(
            vid, cache_dir=cache_dir, extractor=args.extractor,
            sample_fps=args.sample_fps)
        times = np.arange(feats.shape[0], dtype=np.float64) / fps
        npz = save_feature_series(run / "stimulus_features.npz", times, feats)
        dst = args.out / run.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(npz, dst / "stimulus_features.npz")
        report["runs"][run.name] = {
            "video": str(vid.relative_to(args.dataset_root)),
            "entity_match": score,
            "fps": fps, "n_frames": int(feats.shape[0]),
            "dim": int(feats.shape[1]),
        }

    (args.out / "features_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    LOGGER.info("done: %d runs with features, %d skipped",
                len(report["runs"]), len(report["skipped"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
