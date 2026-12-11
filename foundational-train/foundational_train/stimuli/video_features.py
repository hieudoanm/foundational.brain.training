"""Video stimulus features (Phase 08) — frames -> pretrained image encoder.

Lazy by design: ``imageio`` and ``transformers`` are optional deps, imported
inside the extraction path so the rest of the package works without them.
Features are cached through ``extractors.load_or_extract`` — extraction
runs once per (video, extractor, fps), never per epoch.

Output convention: features[i] describes the frame at ``i / fps`` seconds
into the video, so neural alignment is ``neural_t = video_t`` (plus the
usual response_delay/clock_offset in ``alignment.align_stimuli``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .extractors import load_or_extract


def _load_dinov2(model_id: str = "facebook/dinov2-large",
                 device: str | None = None):
    """Return (processor, model) for a DINOv2 checkpoint. Raises a clear
    error when optional deps are missing."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as e:
        raise ImportError(
            "video features need optional deps: "
            "`uv pip install imageio[ffmpeg] imageio[pyav] transformers`") from e
    device = device or ("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return processor, model, device


def _iter_sampled_frames(video_path: Path, sample_fps: float):
    """Yield (t_s, rgb uint8 HxWx3) at ~sample_fps."""
    import imageio.v3 as iio
    meta = iio.immeta(str(video_path))
    src_fps = float(meta.get("fps") or 30.0)
    step = max(1, int(round(src_fps / sample_fps)))
    for i, frame in enumerate(iio.imiter(str(video_path))):
        if i % step:
            continue
        yield i / src_fps, np.asarray(frame[..., :3])


def extract_video_features(
    video_path: str | Path,
    cache_dir: str | Path = "data/features",
    extractor: str = "dinov2-large",
    sample_fps: float = 5.0,
    model_id: str | None = None,
    device: str | None = None,
    batch_size: int = 16,
) -> tuple[np.ndarray, float, Path]:
    """Frame-sampled DINOv2 features for a video.

    Returns ``(features (T,D) float32, effective_fps, cache_path)``.
    ``features[i]`` is the embedding of the frame at ``i / effective_fps`` s.
    """
    video_path = Path(video_path)
    spec_model = {"dinov2-large": "facebook/dinov2-large",
                  "dinov2-base": "facebook/dinov2-base"}.get(extractor)
    if spec_model is None:
        raise KeyError(f"no video model_id for extractor {extractor!r}")
    model_id = model_id or spec_model

    # fps is part of the stimulus identity so different samplings don't collide
    stim_id = f"{video_path.name}|fps={sample_fps}"
    eff = {"fps": float(sample_fps)}

    def _run() -> tuple[np.ndarray, dict]:
        import torch
        processor, model, dev = _load_dinov2(model_id, device)
        frames, times = [], []
        for t, fr in _iter_sampled_frames(video_path, sample_fps):
            times.append(t)
            frames.append(fr)
        if len(times) > 1:
            eff["fps"] = float(1.0 / np.median(np.diff(times)))
        feats = []
        with torch.no_grad():
            for i in range(0, len(frames), batch_size):
                chunk = frames[i:i + batch_size]
                inputs = processor(images=chunk, return_tensors="pt")
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                out = model(**inputs)
                # CLS token of last hidden state
                feats.append(out.last_hidden_state[:, 0].float().cpu().numpy())
        feats = np.concatenate(feats) if feats else np.zeros((0, 1024), np.float32)
        return feats, {"fps": eff["fps"], "n_frames": int(len(times))}

    features, path = load_or_extract(cache_dir, stim_id, extractor, _run)
    # on cache hit, recover fps from stored meta
    try:
        import json as _json
        meta = _json.loads(np.load(path)["meta"])
        eff["fps"] = float(meta.get("fps", sample_fps))
    except Exception:
        pass
    return features, eff["fps"], path
