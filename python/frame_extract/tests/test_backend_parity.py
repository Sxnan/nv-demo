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


def test_cpu_decode_timestamp_base_pts_anchored(sample_video_bytes, monkeypatch):
    """First sampled frame's timestamp_ms must be 0 (segment-relative).

    Built-in sampling strategies all anchor at frame 0, where pts−pts==0 hides
    a missing base_pts subtraction. Force a non-zero first sampled index to
    expose it.
    """
    cfg = ExtractionConfig(backend="cpu", strategy="uniform_n", sample_n=3)

    sampled = [10, 20, 30]
    monkeypatch.setattr(
        "frame_extract.common.extractor.compute_sample_indices",
        lambda *a, **kw: sampled,
    )

    r = decode_frames_from_bytes(sample_video_bytes, cfg)
    assert [f.index for f in r.frames] == sampled

    assert r.frames[0].timestamp_ms == 0.0, (
        f"first sampled ts_ms must be base-anchored, got {r.frames[0].timestamp_ms}ms"
    )
    assert r.frames[1].timestamp_ms > r.frames[0].timestamp_ms
    assert r.frames[2].timestamp_ms > r.frames[1].timestamp_ms


def test_cpu_decode_raises_on_zero_frames(sample_video_bytes, monkeypatch):
    """Mirror GPU 0-frame guard: VBR containers can overstate frame count, so
    sampler indices may fall entirely outside the decodable range. Empty
    DecodeResult must surface as RuntimeError, not propagate silently.
    """
    cfg = ExtractionConfig(backend="cpu", strategy="uniform_n", sample_n=1)

    monkeypatch.setattr(
        "frame_extract.common.extractor.compute_sample_indices",
        lambda *a, **kw: [10**9],
    )

    with pytest.raises(RuntimeError, match="0 frames"):
        decode_frames_from_bytes(sample_video_bytes, cfg)
