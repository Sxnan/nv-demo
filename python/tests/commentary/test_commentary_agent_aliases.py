from nv_demo.commentary.commentary_agent import (
    SYSTEM_PROMPT, format_timeline, estimate_segment_duration_s, CHARS_PER_SECOND,
    _SYSTEM_PROMPT, _format_timeline, _estimate_segment_duration_s, _CHARS_PER_SECOND,
)


def test_public_aliases_match_private():
    assert SYSTEM_PROMPT is _SYSTEM_PROMPT
    assert format_timeline is _format_timeline
    assert estimate_segment_duration_s is _estimate_segment_duration_s
    assert CHARS_PER_SECOND == _CHARS_PER_SECOND


def test_format_timeline_basic_shape():
    fds = [
        {"frame_seq": 0, "offset_ms": 0, "description": "球员持球",
         "event_type": None, "scene_type": "live", "match_time": "00:00", "score": "0-0"},
        {"frame_seq": 1, "offset_ms": 500, "description": "进球",
         "event_type": ["goal"], "event_confidence": "high",
         "scene_type": "live", "match_time": "00:01", "score": "1-0"},
    ]
    out = format_timeline(fds)
    assert "视频帧时间线" in out
    assert "00:00, offset=0ms" in out
    assert "[goal, high]" in out
    assert "(1-0)" in out
