from nv_demo.commentary.commentary_agent import _format_timeline


def test_format_timeline_with_structured_fields():
    fds = [
        {"frame_seq": 0, "offset_ms": 840000, "score": "1-0", "event_type": ["attack"], "event_confidence": "medium", "scene_type": "live", "description": "巴西队控球推进"},
        {"frame_seq": 1, "offset_ms": 446000, "score": "2-0", "event_type": ["goal"], "event_confidence": "high", "scene_type": "live", "description": "球滚入网窝"},
    ]
    result = _format_timeline(fds)
    # Timeline now includes BOTH MM:SS (readability) and offset_ms (so LLM can
    # copy the integer directly into ANCHOR_MS — eval found MM:SS alone left
    # anchors ~2700ms off true event offset, worse than segment-midpoint).
    assert "14:00, offset=840000ms" in result
    assert "[attack, medium]" in result
    assert "(1-0)" in result
    assert "巴西队控球推进" in result
    assert "07:26, offset=446000ms" in result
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
    assert "00:05, offset=5000ms" in result
    assert "场面平淡" in result


def test_format_timeline_backward_compat_no_structured_fields():
    fds = [
        {"frame_seq": 0, "offset_ms": 5000, "description": "旧格式描述"},
    ]
    result = _format_timeline(fds)
    assert "旧格式描述" in result


# ── Lookahead double-segment input ────────────────────────────────────

def test_format_timeline_uses_next_frame_descs():
    """When next_frame_descriptions is present, prompt includes timeline_N+1."""
    from nv_demo.commentary.commentary_agent import _build_prompt_user_message

    current = [
        {"frame_seq": 1, "offset_ms": 0, "description": "球员控球",
         "event_type": None, "scene_type": "live", "score": None},
    ]
    nxt = [
        {"frame_seq": 11, "offset_ms": 0, "description": "球员射门",
         "event_type": ["attack"], "scene_type": "live", "score": None},
    ]
    msg = _build_prompt_user_message(
        current_fds=current,
        next_fds=nxt,
        recommended_role="铺垫段",
        prev_scripts=[],
        prev_fds=[],
        style_state="",
        pending_questions=[],
        segment_duration_s=6.0,
    )
    # The N+1 timeline should appear under a labeled section
    assert "下一段" in msg or "段-N+1" in msg or "timeline_{N+1}" in msg or "下一段画面" in msg
    assert "铺垫段" in msg  # recommended ROLE shows up


def test_format_prompt_includes_structured_output_format():
    from nv_demo.commentary.commentary_agent import _build_prompt_user_message
    msg = _build_prompt_user_message(
        current_fds=[{"frame_seq": 1, "offset_ms": 0, "description": "x",
                       "event_type": None, "scene_type": "live", "score": None}],
        next_fds=[],
        recommended_role="平淡段",
        prev_scripts=[], prev_fds=[],
        style_state="", pending_questions=[],
        segment_duration_s=6.0,
    )
    assert "ROLE:" in msg
    assert "ANCHOR_MS:" in msg
    assert "COMMENTARY:" in msg


def test_emit_includes_anchor_and_role():
    """_emit_commentary_output should write anchor_ms and role into OutputEvent."""
    from unittest.mock import MagicMock
    from nv_demo.commentary.commentary_agent import _emit_commentary_output

    ctx = MagicMock()
    stm = MagicMock()
    stm.get = MagicMock(return_value=None)
    ctx.short_term_memory = stm
    ctx.get_action_config_value = MagicMock(return_value="0")  # disable verifier
    ctx.send_event = MagicMock()
    stm.get.side_effect = lambda k: {
        "segment_id": "S1",
        "segment_start_ts": "T1",
        "segment_end_ts": "T2",
        "current_frame_descs": [],
        "prev_scripts": [],
        "prev_frame_descs": [],
    }.get(k)

    _emit_commentary_output(
        commentary_script="测试解说",
        role="事件段",
        anchor_ms=4200,
        ctx=ctx,
        call_latency=0.5,
    )
    # Assert send_event was called with output dict containing anchor_ms and role
    args, kwargs = ctx.send_event.call_args
    sent = args[0] if args else kwargs.get("event")
    assert sent.output["anchor_ms"] == 4200
    assert sent.output["role"] == "事件段"
    assert sent.output["commentary_script"] == "测试解说"
