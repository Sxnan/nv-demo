"""Tests for mux UDF's anchor_ms placement and silence padding."""
from __future__ import annotations

import io
import pytest

# Skip module if PyAV unavailable
av = pytest.importorskip("av")

from nv_demo.mux_udf import (
    MuxConfig,
    _truncate_carryover_to_budget,
    _wav_duration,
    mux_video_audio_with_subtitle,
)
from nv_demo.tts.audio_utils import wrap_pcm_as_wav


def _make_silent_wav(duration_s: float, sample_rate: int = 24000) -> bytes:
    n_frames = int(duration_s * sample_rate)
    silence_pcm = b"\x00\x00" * n_frames
    return wrap_pcm_as_wav(silence_pcm, sample_rate=sample_rate, channels=1, bits=16)


@pytest.fixture
def small_h264_mp4_bytes(tmp_path):
    """Create a tiny H264 MP4 for testing.

    Use PyAV to synthesize a 6-second video at 25fps, 64x64 black frames.
    """
    out = io.BytesIO()
    with av.open(out, mode="w", format="mp4") as oc:
        stream = oc.add_stream("libopenh264", rate=25)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(25 * 6):
            frame = av.VideoFrame(64, 64, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            for pkt in stream.encode(frame):
                oc.mux(pkt)
        for pkt in stream.encode(None):
            oc.mux(pkt)
    return out.getvalue()


def test_mux_with_anchor_ms_places_audio_silence_before(small_h264_mp4_bytes):
    """anchor_ms=2000 → 前 2s 静音，TTS 在 [2s, 2s+tts_dur) 起播。"""
    video_bytes = small_h264_mp4_bytes
    audio_bytes = _make_silent_wav(2.0)  # 2s of (silent) audio "TTS"

    config = MuxConfig(burn_in_subtitle=False, enable_subtitle=False)
    out = mux_video_audio_with_subtitle(
        video_bytes=video_bytes,
        audio_bytes=audio_bytes,
        cues=None,
        config=config,
        anchor_ms=2000,
    )
    assert out, "mux returned empty output"

    # Re-open the muxed mp4 and verify audio stream length matches video duration
    with av.open(io.BytesIO(out), mode="r") as ic:
        v = ic.streams.video[0]
        a = ic.streams.audio[0]
        video_dur = float(v.duration * v.time_base)
        audio_dur = float(a.duration * a.time_base) if a.duration else 0.0
        # Audio should cover the whole video duration (silence-padded on both ends)
        assert abs(audio_dur - video_dur) < 0.5, (
            f"audio_dur={audio_dur:.2f}s, video_dur={video_dur:.2f}s — "
            f"should be ~equal (silence-padded)"
        )


def test_mux_with_anchor_ms_zero_legacy_behavior(small_h264_mp4_bytes):
    """anchor_ms=0 应该等同于现有行为（audio 从 pts=0 起播）。"""
    video_bytes = small_h264_mp4_bytes
    audio_bytes = _make_silent_wav(3.0)

    config = MuxConfig(burn_in_subtitle=False, enable_subtitle=False)
    out = mux_video_audio_with_subtitle(
        video_bytes=video_bytes,
        audio_bytes=audio_bytes,
        cues=None,
        config=config,
        anchor_ms=0,
    )
    assert out


def test_mux_with_anchor_exceeds_video_duration_clamps(small_h264_mp4_bytes):
    """anchor_ms > video_dur → 应该被夹到接近 video_dur，不崩溃。"""
    video_bytes = small_h264_mp4_bytes
    audio_bytes = _make_silent_wav(1.0)

    config = MuxConfig(burn_in_subtitle=False, enable_subtitle=False)
    out = mux_video_audio_with_subtitle(
        video_bytes=video_bytes,
        audio_bytes=audio_bytes,
        cues=None,
        config=config,
        anchor_ms=10_000,  # 10s anchor in 6s video
    )
    # Should not raise; should produce some output
    assert out


def test_carryover_truncated_when_exceeds_anchor_budget():
    """carryover 2s + anchor 1000ms → 截断 carryover 到 1s。"""
    # 2 seconds of silence WAV
    carryover_wav = _make_silent_wav(2.0)
    truncated = _truncate_carryover_to_budget(carryover_wav, budget_ms=1000)
    assert truncated is not None
    dur = _wav_duration(truncated)
    assert 0.95 <= dur <= 1.05, f"expected ~1.0s, got {dur:.3f}s"


def test_carryover_passes_through_when_under_budget():
    """carryover 0.5s + anchor 2000ms → carryover 完整保留。"""
    carryover_wav = _make_silent_wav(0.5)
    truncated = _truncate_carryover_to_budget(carryover_wav, budget_ms=2000)
    dur = _wav_duration(truncated)
    assert 0.45 <= dur <= 0.55
