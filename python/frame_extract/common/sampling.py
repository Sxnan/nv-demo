"""Frame sampling strategies for video extraction."""

import io
from typing import Optional, Union

try:
    import av
except ImportError:
    av = None

from frame_extract.common.config import ExtractionConfig, VALID_STRATEGIES

# Strategies that are reserved (not yet implemented)
RESERVED_STRATEGIES = ("scene", "motion", "hash_dedup", "cluster", "maxinfo", "hybrid")


def compute_sample_indices(
    total_frames: int,
    fps: float,
    config: ExtractionConfig,
    video_path: Optional[str] = None,
    video_bytes: Optional[bytes] = None,
    duration_sec: Optional[float] = None,
) -> list[int]:
    """Return a sorted, deduplicated list of frame indices to extract.

    Args:
        total_frames: Total number of frames in the video.
        fps: Source video frame rate.
        config: Extraction configuration (strategy, parameters).
        video_path: Path to video file. For keyframe strategy (PyAV file mode).
        video_bytes: In-memory video bytes. For keyframe strategy (PyAV BytesIO mode).
        duration_sec: Container playback duration in seconds (from PyAV).
            When provided, uniform_fps and interval use this instead of
            total_frames/fps to compute sample count, fixing over-sampling
            when total_frames != duration * fps (e.g. -c copy trimmed videos).

    Implemented: uniform_n, uniform_fps, interval, keyframe.
    keyframe requires video_path or video_bytes + PyAV.
    Reserved strategies (scene, motion, etc.) raise NotImplementedError.
    """
    if total_frames <= 0:
        return []

    strategy = config.strategy

    if strategy == "uniform_n":
        indices = _uniform_n(total_frames, config.sample_n)
    elif strategy == "uniform_fps":
        indices = _uniform_fps(total_frames, fps, config.sample_fps, duration_sec)
    elif strategy == "interval":
        indices = _interval(total_frames, fps, config.sample_interval_sec, duration_sec)
    elif strategy == "keyframe":
        if video_path is not None:
            source: Union[str, io.BytesIO] = video_path
        elif video_bytes is not None:
            source = io.BytesIO(video_bytes)
        else:
            raise ValueError(
                "video_path or video_bytes is required for 'keyframe' strategy "
                "(needs PyAV to locate I-frame positions)"
            )
        indices = _keyframe(source)
    elif strategy in RESERVED_STRATEGIES:
        raise NotImplementedError(
            f"Strategy '{strategy}' is reserved for future implementation."
        )
    else:
        raise ValueError(
            f"Unknown strategy: '{strategy}'. Must be one of: {VALID_STRATEGIES}"
        )

    # Ensure frame 0 is always included
    if 0 not in indices:
        indices.append(0)

    # Deduplicate + sort + clamp to bounds
    indices = sorted(set(i for i in indices if 0 <= i < total_frames))
    return indices


def _uniform_n(total_frames: int, n: int) -> list[int]:
    """Select n evenly spaced frames (pure Python, no numpy)."""
    n = min(n, total_frames)
    if n <= 1:
        return [0]
    return [round(i * (total_frames - 1) / (n - 1)) for i in range(n)]


def _uniform_fps(
    total_frames: int, source_fps: float, target_fps: float,
    duration_sec: Optional[float] = None,
) -> list[int]:
    """Sample at a fixed target FPS based on playback duration.

    Uses duration_sec (container duration) when available to determine the
    correct number of samples. Falls back to total_frames/source_fps when
    duration is not provided.
    """
    if target_fps >= source_fps:
        return list(range(total_frames))

    if duration_sec is not None and duration_sec > 0:
        num_samples = max(1, round(duration_sec * target_fps))
    else:
        num_samples = max(1, round(total_frames * target_fps / source_fps))

    if num_samples <= 1:
        return [0]
    if num_samples >= total_frames:
        return list(range(total_frames))

    # Evenly space num_samples across total_frames (same logic as _uniform_n)
    return [round(i * (total_frames - 1) / (num_samples - 1)) for i in range(num_samples)]


def _interval(
    total_frames: int, source_fps: float, interval_sec: float,
    duration_sec: Optional[float] = None,
) -> list[int]:
    """Sample one frame every interval_sec seconds."""
    if duration_sec is not None and duration_sec > 0:
        num_samples = max(1, int(duration_sec / interval_sec) + 1)
    else:
        num_samples = max(1, int(total_frames / source_fps / interval_sec) + 1)

    if num_samples <= 1:
        return [0]
    if num_samples >= total_frames:
        return list(range(total_frames))

    return [round(i * (total_frames - 1) / (num_samples - 1)) for i in range(num_samples)]


def _keyframe(source: Union[str, "io.BytesIO"]) -> list[int]:
    """Extract I-frame (keyframe) positions using PyAV demux.

    Args:
        source: File path (str) or BytesIO (streaming mode).

    Uses packet sequence number (not PTS) to determine frame index,
    because remuxed clips may have non-zero-based PTS from the original
    source (e.g., a clip cut from 120-150s will have PTS starting at 120s).
    """
    if av is None:
        raise ImportError(
            "PyAV is required for 'keyframe' strategy. "
            "Install with: pip install av"
        )

    indices = []
    with av.open(source) as container:
        stream = container.streams.video[0]

        packet_idx = 0
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            if packet.is_keyframe:
                indices.append(packet_idx)
            packet_idx += 1

    return indices
