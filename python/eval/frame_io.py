from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.extractor import extract_frames


def extract_half_frames_cached(
    video_path: Path,
    *,
    cache_dir: Path,
    sample_fps: float = 2.0,
    backend: str = "cpu",
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{video_path.stem}_fps{sample_fps}.pkl"

    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    cfg = ExtractionConfig(strategy="uniform_fps", sample_fps=sample_fps, backend=backend)
    result = extract_frames(str(video_path), cfg)

    frames: list[dict[str, Any]] = []
    for idx, fr in enumerate(result.frames):
        frames.append({
            "frame_seq": idx,
            "frame_offset_ms": int(round(getattr(fr, "timestamp_ms", 0.0))),
            "frame_bytes": fr.jpeg_bytes,
            "mime_type": "image/jpeg",
        })

    with open(cache_file, "wb") as f:
        pickle.dump(frames, f)
    return frames


def frames_in_segment_window(
    frames: list[dict[str, Any]], *, start_ms: int, end_ms: int,
) -> list[dict[str, Any]]:
    out = []
    next_seq = 0
    for f in frames:
        ts = f["frame_offset_ms"]
        if start_ms <= ts < end_ms:
            out.append({**f, "frame_seq": next_seq, "frame_offset_ms": ts - start_ms})
            next_seq += 1
    return out
