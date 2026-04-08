from nv_demo.commentary.commentary_agent import _format_timeline


def test_format_timeline_with_structured_fields():
    fds = [
        {"frame_seq": 0, "offset_ms": 840000, "score": "1-0", "event_type": ["attack"], "event_confidence": "medium", "scene_type": "live", "description": "巴西队控球推进"},
        {"frame_seq": 1, "offset_ms": 446000, "score": "2-0", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "球滚入网窝"},
    ]
    result = _format_timeline(fds)
    assert "[14:00]" in result  # 840000ms = 14:00
    assert "[attack, medium]" in result
    assert "(1-0)" in result
    assert "巴西队控球推进" in result
    assert "[07:26]" in result  # 446000ms = 7:26
    assert "[goal, high]" in result
    assert "(2-0)" in result


def test_format_timeline_replay_frame():
    fds = [
        {"frame_seq": 0, "offset_ms": 446000, "score": None, "event_type": None, "event_confidence": None, "scene_type": "replay", "description": "进球回放"},
    ]
    result = _format_timeline(fds)
    assert "[replay]" in result
    assert "进球回放" in result


def test_format_timeline_null_fields():
    fds = [
        {"frame_seq": 0, "offset_ms": 5000, "score": None, "event_type": None, "event_confidence": None, "scene_type": "live", "description": "场面平淡"},
    ]
    result = _format_timeline(fds)
    assert "[00:05]" in result
    assert "场面平淡" in result


def test_format_timeline_backward_compat_no_structured_fields():
    fds = [
        {"frame_seq": 0, "offset_ms": 5000, "description": "旧格式描述"},
    ]
    result = _format_timeline(fds)
    assert "旧格式描述" in result
