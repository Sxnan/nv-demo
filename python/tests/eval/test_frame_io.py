from unittest.mock import MagicMock, patch
from pathlib import Path
from eval.frame_io import extract_half_frames_cached, frames_in_segment_window


def test_frames_in_segment_window_filters_and_rebases_offset():
    frames = [
        {"frame_seq": 0, "frame_offset_ms": 9_500, "frame_bytes": b"a"},
        {"frame_seq": 1, "frame_offset_ms": 10_000, "frame_bytes": b"b"},
        {"frame_seq": 2, "frame_offset_ms": 19_500, "frame_bytes": b"c"},
        {"frame_seq": 3, "frame_offset_ms": 20_000, "frame_bytes": b"d"},
    ]
    out = frames_in_segment_window(frames, start_ms=10_000, end_ms=20_000)
    # offset is re-based to start at 0 within the segment (matches production)
    assert [f["frame_offset_ms"] for f in out] == [0, 9_500]
    assert [f["frame_seq"] for f in out] == [0, 1]


def test_extract_half_frames_cached_calls_extractor_once(tmp_path):
    video = tmp_path / "1_720p.mp4"
    video.write_bytes(b"fake mp4")
    cache_dir = tmp_path / ".framecache"

    fake_result = MagicMock()
    fake_result.frames = [
        MagicMock(timestamp_ms=0.0, jpeg_bytes=b"a"),
        MagicMock(timestamp_ms=500.0, jpeg_bytes=b"b"),
    ]

    with patch("eval.frame_io.extract_frames", return_value=fake_result) as ef:
        a = extract_half_frames_cached(video, cache_dir=cache_dir, sample_fps=2.0)
        b = extract_half_frames_cached(video, cache_dir=cache_dir, sample_fps=2.0)
        assert ef.call_count == 1
        assert [f["frame_offset_ms"] for f in a] == [0, 500]
        assert [f["frame_bytes"] for f in a] == [b"a", b"b"]
        assert a == b
