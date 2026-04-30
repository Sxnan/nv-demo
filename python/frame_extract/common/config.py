"""Extraction configuration for the frame_extract module."""

from dataclasses import dataclass

# Compute backends:
# - "gpu": PyNvVideoCodec + CV-CUDA + nvImageCodec (production GPU pipeline)
# - "cpu": PyAV + Pillow (no NVIDIA libs required; opt-in for CPU-only TM)
# Backend is selected per-job via ExtractionConfig.backend; the worker side also
# honors NV_FRAME_BACKEND env var as a fallback (see job.py _ExtractAndCollectUDF).
VALID_BACKENDS = ("gpu", "cpu")

VALID_STRATEGIES = (
    # Implemented
    "uniform_n",       # uniform sampling (fixed N frames)
    "uniform_fps",     # uniform sampling (target FPS)
    "interval",        # time-interval sampling (one frame every N seconds)
    "keyframe",        # I-frame extraction (requires PyAV)
    # Reserved — interface only, not yet implemented
    "scene",           # scene change / shot boundary detection
    "motion",          # content-adaptive / motion-aware
    "hash_dedup",      # perceptual hash dedup (post-filter)
    "cluster",         # clustering (CLIP / embedding)
    "maxinfo",         # MaxInfo / MaxVol
    "hybrid",          # hybrid (scene + uniform, recommended for production)
)


@dataclass
class ExtractionConfig:
    """All parameters for frame extraction + compression.

    Implemented strategies: ``uniform_n`` / ``uniform_fps`` / ``interval``
    / ``keyframe``. Reserved strategies (scene, motion, hash_dedup,
    cluster, maxinfo, hybrid) raise :class:`NotImplementedError` at runtime.
    """

    # Compute backend. ``"gpu"`` (default) for the production NVIDIA pipeline;
    # ``"cpu"`` opts into the PyAV + Pillow baseline for CPU-only TaskManagers.
    backend: str = "gpu"

    strategy: str = "uniform_fps"

    # uniform_n
    sample_n: int = 10

    # uniform_fps
    sample_fps: float = 2.0

    # interval
    sample_interval_sec: float = 1.0

    # Resize
    target_width: int = 1280
    target_height: int = 720
    keep_aspect_ratio: bool = True

    # JPEG
    jpeg_quality: int = 85
    max_frame_bytes: int = 7_500_000
    quality_step_down: int = 5

    # GPU
    gpu_id: int = 0
    batch_size: int = 32

    def validate(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend '{self.backend}'. "
                f"Must be one of: {VALID_BACKENDS}"
            )
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy '{self.strategy}'. "
                f"Must be one of: {VALID_STRATEGIES}"
            )
        if self.sample_n <= 0:
            raise ValueError("sample_n must be > 0")
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be > 0")
        if self.sample_interval_sec <= 0:
            raise ValueError("sample_interval_sec must be > 0")
        if not 0 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [0, 100]")
        if self.target_width <= 0:
            raise ValueError("target_width must be > 0")
        if self.target_height <= 0:
            raise ValueError("target_height must be > 0")
        if self.max_frame_bytes <= 0:
            raise ValueError("max_frame_bytes must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
