"""GPU vs CPU backend structural parity regression.

On a pure-CPU dev box the GPU arm is skipped via the fixture's importorskip.
On the GPU server both arms run and the structural fields must align.

JPEG bytes / pixel values are NOT compared — encoders differ by design.
"""

import pytest

from frame_extract.common.config import ExtractionConfig
from frame_extract.common.extractor import (
    decode_frames_from_bytes,
    extract_frames_from_bytes,
)


STRUCTURAL_STRATEGIES = ["uniform_n", "uniform_fps", "interval"]


def _assert_decode_structural_parity(r_gpu, r_cpu):
    assert r_gpu.fps == r_cpu.fps
    assert r_gpu.total_frames == r_cpu.total_frames
    assert r_gpu.width == r_cpu.width
    assert r_gpu.height == r_cpu.height
    assert len(r_gpu.frames) == len(r_cpu.frames)
    assert [f.index for f in r_gpu.frames] == [f.index for f in r_cpu.frames]
    for fg, fc in zip(r_gpu.frames, r_cpu.frames):
        assert abs(fg.timestamp_ms - fc.timestamp_ms) <= 1.0, (
            f"timestamp drift at index {fg.index}: "
            f"gpu={fg.timestamp_ms}ms cpu={fc.timestamp_ms}ms"
        )


def _assert_extract_structural_parity(r_gpu, r_cpu):
    assert r_gpu.fps == r_cpu.fps
    assert r_gpu.total_frames == r_cpu.total_frames
    assert r_gpu.width == r_cpu.width
    assert r_gpu.height == r_cpu.height
    assert r_gpu.frames_sampled == r_cpu.frames_sampled
    assert [f.index for f in r_gpu.frames] == [f.index for f in r_cpu.frames]


def _skip_if_gpu_missing():
    try:
        import PyNvVideoCodec  # noqa: F401
        import cvcuda  # noqa: F401
        from nvidia import nvimgcodec  # noqa: F401
    except ImportError as e:
        pytest.skip(f"GPU stack unavailable: {e}")


@pytest.mark.parametrize("strategy", STRUCTURAL_STRATEGIES)
def test_decode_parity(sample_video_bytes, strategy):
    _skip_if_gpu_missing()
    cfg_gpu = ExtractionConfig(backend="gpu", strategy=strategy)
    cfg_cpu = ExtractionConfig(backend="cpu", strategy=strategy)
    r_gpu = decode_frames_from_bytes(sample_video_bytes, cfg_gpu)
    r_cpu = decode_frames_from_bytes(sample_video_bytes, cfg_cpu)
    _assert_decode_structural_parity(r_gpu, r_cpu)


@pytest.mark.parametrize("strategy", STRUCTURAL_STRATEGIES)
def test_extract_parity(sample_video_bytes, strategy):
    _skip_if_gpu_missing()
    cfg_gpu = ExtractionConfig(backend="gpu", strategy=strategy)
    cfg_cpu = ExtractionConfig(backend="cpu", strategy=strategy)
    r_gpu = extract_frames_from_bytes(sample_video_bytes, cfg_gpu)
    r_cpu = extract_frames_from_bytes(sample_video_bytes, cfg_cpu)
    _assert_extract_structural_parity(r_gpu, r_cpu)


# Standalone CPU smoke tests that don't require the GPU stack.

@pytest.mark.parametrize("strategy", STRUCTURAL_STRATEGIES)
def test_cpu_decode_smoke(sample_video_bytes, strategy):
    cfg = ExtractionConfig(backend="cpu", strategy=strategy)
    r = decode_frames_from_bytes(sample_video_bytes, cfg)
    assert r.total_frames > 0
    assert len(r.frames) > 0
    # CPU path always returns ndarrays
    import numpy as np
    for raw in r.frames:
        assert isinstance(raw.tensor, np.ndarray)


def test_cpu_extract_smoke(sample_video_bytes):
    cfg = ExtractionConfig(backend="cpu", strategy="uniform_n", sample_n=3)
    r = extract_frames_from_bytes(sample_video_bytes, cfg)
    assert r.frames_sampled == 3
    for fr in r.frames:
        assert fr.jpeg_bytes[:2] == b"\xff\xd8"
