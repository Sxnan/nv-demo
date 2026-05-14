# -*- coding: utf-8 -*-
"""Mux UDF subtitle path tests.

Validates Phase 3 additive change to mux_udf:
  - cues=None / [] / enable_subtitle=False → no subtitle stream (legacy behavior)
  - cues=[(begin_ms, end_ms, text), ...] → mov_text stream with correct pts
  - existing v/a remux behavior unchanged in all cases (regression guard for
    R3.5 — PTS rebase + video_duration_sec truncation must NOT be lost)

Tests call mux_video_audio_with_subtitle() directly (the pure-Python core),
bypassing the @udf decorator, so they don't require pyflink in the venv.
"""

from __future__ import annotations

import io

import av
import numpy as np
import pytest

from nv_demo.mux_udf import MuxConfig, mux_video_audio_with_subtitle
from nv_demo.tts.audio_utils import wrap_pcm_as_wav


# ───────────── Fixtures ─────────────

@pytest.fixture(scope="module")
def silent_video_mp4() -> bytes:
    """Build a 6s silent mp4 (h264 video + aac audio) in memory."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        v_stream = out.add_stream("h264", rate=30)
        v_stream.width = 320
        v_stream.height = 240
        v_stream.pix_fmt = "yuv420p"

        a_stream = out.add_stream("aac", rate=24000)
        a_stream.layout = "mono"

        n_video = int(6.0 * 30)
        for i in range(n_video):
            frame = av.VideoFrame(320, 240, "yuv420p")
            frame.planes[0].update(b"\x00" * frame.planes[0].buffer_size)
            frame.planes[1].update(b"\x80" * frame.planes[1].buffer_size)
            frame.planes[2].update(b"\x80" * frame.planes[2].buffer_size)
            frame.pts = i
            for pkt in v_stream.encode(frame):
                out.mux(pkt)
        for pkt in v_stream.encode():
            out.mux(pkt)

        sent = 0
        pts = 0
        chunk = 1024
        n_audio_samples = int(6.0 * 24000)
        while sent < n_audio_samples:
            n = min(chunk, n_audio_samples - sent)
            arr = np.zeros((1, n), dtype=np.float32)
            af = av.AudioFrame.from_ndarray(arr, format="fltp", layout="mono")
            af.sample_rate = 24000
            af.pts = pts
            for pkt in a_stream.encode(af):
                out.mux(pkt)
            sent += n
            pts += n
        for pkt in a_stream.encode():
            out.mux(pkt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def tts_audio_wav() -> bytes:
    """Build a 5s PCM s16le mono 24kHz WAV (mimics a CosyVoice output)."""
    pcm = b"\x10\x20" * (24000 * 5)
    return wrap_pcm_as_wav(pcm, sample_rate=24000, channels=1, bits=16)


def _count_streams(mp4_bytes: bytes) -> dict:
    c = av.open(io.BytesIO(mp4_bytes))
    counts = {
        "video": len(c.streams.video),
        "audio": len(c.streams.audio),
        "subtitle": len(c.streams.subtitles),
    }
    c.close()
    return counts


def _decoded_pts_set(mp4_bytes: bytes) -> set:
    """Demux subtitle stream, return set of pts in ms."""
    c = av.open(io.BytesIO(mp4_bytes))
    try:
        sub_stream = c.streams.subtitles[0]
        units_per_ms = int(round(1 / float(sub_stream.time_base) / 1000))
        out = set()
        for pkt in c.demux(sub_stream):
            if pkt.pts is not None:
                out.add(int(pkt.pts) // units_per_ms)
        return out
    finally:
        c.close()


# ───────────── Legacy behavior regression ─────────────

class TestMuxNoSubtitleLegacyBehavior:
    """When cues=None / [] / enable_subtitle=False, output mp4 has exactly
    v + a streams and NO subtitle stream — identical to pre-Phase-3."""

    def test_cues_none_yields_no_subtitle_stream(self, silent_video_mp4, tts_audio_wav):
        cfg = MuxConfig(enable_subtitle=True)
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, None, cfg)
        assert result is not None
        assert _count_streams(result) == {"video": 1, "audio": 1, "subtitle": 0}

    def test_empty_cues_yields_no_subtitle_stream(self, silent_video_mp4, tts_audio_wav):
        cfg = MuxConfig(enable_subtitle=True)
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, [], cfg)
        assert _count_streams(result) == {"video": 1, "audio": 1, "subtitle": 0}

    def test_disabled_overrides_cues(self, silent_video_mp4, tts_audio_wav):
        """enable_subtitle=False → no subtitle stream even with cues present."""
        cfg = MuxConfig(enable_subtitle=False)
        cues = [(0, 1500, "should-be-ignored")]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        assert _count_streams(result) == {"video": 1, "audio": 1, "subtitle": 0}


# ───────────── New subtitle-write path ─────────────

class TestMuxWithSubtitle:
    def test_single_cue_appears_at_correct_pts(self, silent_video_mp4, tts_audio_wav):
        cfg = MuxConfig(enable_subtitle=True)
        cues = [(0, 1500, "你好世界")]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        assert result is not None
        assert _count_streams(result)["subtitle"] == 1
        # Verify codec
        c = av.open(io.BytesIO(result))
        try:
            assert c.streams.subtitles[0].codec_context.codec.name == "mov_text"
        finally:
            c.close()
        # Our cue starts at pts=0
        assert 0 in _decoded_pts_set(result)

    def test_multiple_cues_all_present(self, silent_video_mp4, tts_audio_wav):
        cfg = MuxConfig(enable_subtitle=True)
        cues = [
            (0, 1500, "句一"),
            (1500, 3000, "句二"),
            (3500, 5000, "句三"),
        ]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        # mov_text may insert gap-filler packets; we only care that user cues
        # appear at the expected pts
        assert {0, 1500, 3500}.issubset(_decoded_pts_set(result))

    def test_subtitle_language_metadata_set(self, silent_video_mp4, tts_audio_wav):
        cfg = MuxConfig(enable_subtitle=True, subtitle_language="zho")
        cues = [(0, 1000, "测试")]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        c = av.open(io.BytesIO(result))
        try:
            assert c.streams.subtitles[0].metadata.get("language") == "zho"
        finally:
            c.close()

    def test_pyflink_row_cues_unpack_correctly(self, silent_video_mp4, tts_audio_wav):
        """Phase 4 regression: tts_udf returns cues as list[pyflink.common.Row],
        not list[tuple]. mux_video_audio_with_subtitle's `for begin_ms, end_ms,
        text in cues` unpacking must work for both — Row implements __iter__
        ordered by sorted field names, which for our schema (begin_ms, end_ms,
        text) coincidentally matches positional order. Guard against future
        field renames silently breaking unpack."""
        pyflink_common = pytest.importorskip("pyflink.common")
        Row = pyflink_common.Row
        cues = [
            Row(begin_ms=0, end_ms=1500, text="行 cue 一"),
            Row(begin_ms=1500, end_ms=3000, text="行 cue 二"),
        ]
        cfg = MuxConfig(enable_subtitle=True)
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        assert _count_streams(result)["subtitle"] == 1
        # Both user cue pts must appear (gap fillers may be there too)
        assert {0, 1500}.issubset(_decoded_pts_set(result))

    def test_cue_past_video_end_is_skipped(self, silent_video_mp4, tts_audio_wav):
        """A cue beginning past video_duration_sec must not appear in output
        (subtitle stream must not outlive video)."""
        cfg = MuxConfig(enable_subtitle=True)
        # silent_video_mp4 is 6s; cue at 10s should be dropped
        cues = [(0, 1500, "in"), (10000, 11500, "out-of-bounds")]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        decoded = _decoded_pts_set(result)
        assert 0 in decoded
        assert 10000 not in decoded


# ───────────── Burn-in path (像素叠加) ─────────────

class TestBurnInPath:
    """burn_in_subtitle=True bakes cue text into video pixels (re-encode H.264).
    Required for RTMP/HLS output — soft mov_text track is dropped by RTMP
    protocol; only burn-in survives the lossy chain to Safari."""

    def test_burn_in_yields_no_subtitle_stream(self, silent_video_mp4, tts_audio_wav):
        """Output mp4 has v + a only, no mov_text (字幕 baked into pixels)."""
        cfg = MuxConfig(burn_in_subtitle=True, enable_subtitle=True)
        cues = [(0, 1500, "测试字幕")]
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, cues, cfg)
        assert result is not None
        assert _count_streams(result) == {"video": 1, "audio": 1, "subtitle": 0}

    def test_burn_in_video_is_re_encoded_h264(self, silent_video_mp4, tts_audio_wav):
        """Burn-in must produce H.264 video (modified pixels can't be packet-copied)."""
        cfg = MuxConfig(burn_in_subtitle=True)
        result = mux_video_audio_with_subtitle(
            silent_video_mp4, tts_audio_wav, [(0, 1500, "x")], cfg,
        )
        c = av.open(io.BytesIO(result))
        try:
            assert c.streams.video[0].codec_context.codec.name == "h264"
        finally:
            c.close()

    def test_burn_in_falls_back_to_remux_when_no_cues(self, silent_video_mp4, tts_audio_wav):
        """burn_in_subtitle=True + cues=None → use existing packet-copy path
        (no re-encode penalty if nothing to draw)."""
        cfg = MuxConfig(burn_in_subtitle=True)
        result = mux_video_audio_with_subtitle(silent_video_mp4, tts_audio_wav, None, cfg)
        # Same shape as cues=None on remux path
        assert _count_streams(result) == {"video": 1, "audio": 1, "subtitle": 0}


# ───────────── anchor_ms subtitle offset ─────────────

def _make_silent_wav(duration_s: float, sample_rate: int = 24000) -> bytes:
    """Build a silent WAV of the given duration (helper for anchor tests)."""
    from nv_demo.tts.audio_utils import wrap_pcm_as_wav
    n_frames = int(duration_s * sample_rate)
    silence_pcm = b"\x00\x00" * n_frames
    return wrap_pcm_as_wav(silence_pcm, sample_rate=sample_rate, channels=1, bits=16)


@pytest.fixture(scope="module")
def small_h264_mp4_bytes():
    """Create a tiny H264 MP4 (6s, 64x64, video-only) for anchor tests."""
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


def test_subtitle_offset_by_anchor_ms(small_h264_mp4_bytes):
    """字幕 cue.begin_ms 应该加 anchor_ms 偏移。"""
    cues = [(0, 1000, "测试字幕")]
    config = MuxConfig(burn_in_subtitle=False, enable_subtitle=True)
    out = mux_video_audio_with_subtitle(
        video_bytes=small_h264_mp4_bytes,
        audio_bytes=_make_silent_wav(1.0),
        cues=cues,
        config=config,
        anchor_ms=2000,
    )

    # Re-parse the muxed mp4 and inspect subtitle pts.
    # mov_text may emit a gap-filler packet at pts=0 before the real cue; scan
    # all packets and assert that at least one lands at >= 1900ms (the anchor).
    with av.open(io.BytesIO(out), mode="r") as ic:
        subs = ic.streams.subtitles
        assert len(subs) >= 1
        sub_stream = subs[0]
        pts_ms_values = [
            float(pkt.pts * sub_stream.time_base) * 1000
            for pkt in ic.demux(sub_stream)
            if pkt.pts is not None
        ]
        assert pts_ms_values, "subtitle stream has no packets with a valid pts"
        assert any(ms >= 1900 for ms in pts_ms_values), (
            f"no subtitle packet at >= 1900ms (anchor=2000); found pts_ms={pts_ms_values}"
        )


# ───────────── C5/C6 regression — v/a path unchanged ─────────────

class TestVideoAudioRegression:
    """If existing v/a interleave + truncation regress, RTMP downstream breaks."""

    def test_video_duration_unchanged_by_subtitle_path(self, silent_video_mp4, tts_audio_wav):
        """Adding subtitle stream must NOT alter video duration."""
        no_sub = mux_video_audio_with_subtitle(
            silent_video_mp4, tts_audio_wav, None, MuxConfig(enable_subtitle=False),
        )
        with_sub = mux_video_audio_with_subtitle(
            silent_video_mp4, tts_audio_wav, [(0, 1500, "x")], MuxConfig(enable_subtitle=True),
        )
        c1 = av.open(io.BytesIO(no_sub))
        c2 = av.open(io.BytesIO(with_sub))
        try:
            v_dur_1 = float(c1.streams.video[0].duration * c1.streams.video[0].time_base)
            v_dur_2 = float(c2.streams.video[0].duration * c2.streams.video[0].time_base)
            assert abs(v_dur_1 - v_dur_2) < 0.05  # 50ms tolerance for muxer rounding
        finally:
            c1.close()
            c2.close()

    def test_audio_truncated_at_video_duration(self, silent_video_mp4):
        """Long audio (10s) into 6s video must be truncated. C6 regression."""
        long_audio = wrap_pcm_as_wav(b"\x10\x20" * (24000 * 10), sample_rate=24000)
        result = mux_video_audio_with_subtitle(
            silent_video_mp4, long_audio, [(0, 1500, "x")],
            MuxConfig(enable_subtitle=True),
        )
        c = av.open(io.BytesIO(result))
        try:
            a_dur = float(c.streams.audio[0].duration * c.streams.audio[0].time_base)
            # Audio should not extend beyond ~6s video duration (allow small overshoot)
            assert a_dur <= 6.5
        finally:
            c.close()

    def test_audio_sample_precise_truncation(self, silent_video_mp4):
        """pcm_s16le audio is pre-trimmed to round(V × sr) samples before mux.

        Tightens the previous "0.5s tolerance" check: with sample-precise
        truncation the per-segment overshoot drops from ~42ms (packet boundary
        @ 24kHz / 1024 samples) to <1 sample (~21µs), which is what kills the
        cross-segment cumulative drift in RTMP/HLS.
        """
        # 10s of pcm_s16le @ 24kHz mono → 480000 bytes raw PCM, into 6s video
        long_audio = wrap_pcm_as_wav(b"\x10\x20" * (24000 * 10), sample_rate=24000)
        result = mux_video_audio_with_subtitle(
            silent_video_mp4, long_audio, None,
            MuxConfig(enable_subtitle=False),
        )
        c = av.open(io.BytesIO(result))
        try:
            v_stream = c.streams.video[0]
            a_stream = c.streams.audio[0]
            v_dur = float(v_stream.duration * v_stream.time_base)
            a_dur = float(a_stream.duration * a_stream.time_base)
            # Output audio should match video duration to within 1 audio frame
            # (~21ms @ aac 1024 samples — aac re-encodes pcm so frame-level
            # rounding still applies, but the *input* truncation is sample-
            # exact, eliminating the systematic +21ms/seg overshoot)
            assert abs(a_dur - v_dur) < 0.025, (
                f"audio_dur={a_dur:.4f}s, video_dur={v_dur:.4f}s, "
                f"diff={a_dur - v_dur:.4f}s exceeds 25ms (sample-precise "
                f"truncation regression)"
            )
        finally:
            c.close()
