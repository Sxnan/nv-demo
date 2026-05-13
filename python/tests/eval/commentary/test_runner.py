import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from eval.commentary.runner import (
    CommentaryRunConfig, commentary_cache_key, generate_commentary,
)
from eval.cache import VLMCache


_FDS = [
    {"frame_seq": 0, "offset_ms": 0, "description": "球员持球",
     "event_type": None, "scene_type": "live", "match_time": "00:00", "score": "0-0"},
    {"frame_seq": 1, "offset_ms": 500, "description": "进球",
     "event_type": ["goal"], "event_confidence": "high",
     "scene_type": "live", "match_time": "00:01", "score": "1-0"},
]


def test_cache_key_changes_with_prompt():
    k1 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS)
    k2 = commentary_cache_key(model="m", system_prompt="B", frame_descriptions=_FDS)
    assert k1 != k2


def test_cache_key_changes_with_frame_descriptions():
    k1 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS)
    k2 = commentary_cache_key(model="m", system_prompt="A",
                              frame_descriptions=[{**_FDS[0], "description": "different"}, _FDS[1]])
    assert k1 != k2


def test_generate_commentary_uses_cache_on_second_call(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="第 1 分钟皇马首开纪录！"))]
    mock_client.chat.completions.create.return_value = resp

    out1 = generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=_FDS,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    out2 = generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=_FDS,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    assert out1 == out2 == "第 1 分钟皇马首开纪录！"
    assert mock_client.chat.completions.create.call_count == 1


def test_generate_commentary_passes_thinking_off(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_client.chat.completions.create.return_value = resp

    generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=_FDS,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    call = mock_client.chat.completions.create.call_args
    # Match production CommentaryConfig.model_additional_kwargs exactly:
    # only enable_thinking=False, no temperature override.
    assert call.kwargs["extra_body"] == {"enable_thinking": False}
    assert "temperature" not in call.kwargs
    # Verify SYSTEM message is the production commentary prompt (not frame description's)
    from nv_demo.commentary.commentary_agent import SYSTEM_PROMPT
    assert call.kwargs["messages"][0]["content"] == SYSTEM_PROMPT
    # Verify user message includes the formatted timeline
    user_content = call.kwargs["messages"][1]["content"]
    assert "视频帧时间线" in user_content
    assert "球员持球" in user_content
    assert "进球" in user_content


def test_high_signal_user_message_has_length_hint(tmp_path):
    """High-signal (frame has event_type) segments get the standard length_hint."""
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="ok"))]
    mock_client.chat.completions.create.return_value = resp

    # _FDS has frame 1 with event_type=["goal"] → high signal
    generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=_FDS,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    user_content = mock_client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "请将解说词控制在" in user_content


def test_low_signal_short_circuits_returns_empty_no_api_call(tmp_path):
    """If no frame has event_type, generate_commentary returns '' without any LLM call."""
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()

    low_signal_fds = [
        {"frame_seq": 0, "offset_ms": 0, "description": "球员中场倒脚",
         "event_type": None, "scene_type": "live", "match_time": "10:00", "score": "0-0"},
        {"frame_seq": 1, "offset_ms": 500, "description": "防守站位",
         "event_type": None, "scene_type": "live", "match_time": "10:01", "score": "0-0"},
    ]

    out = generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=low_signal_fds,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    assert out == ""
    # No API call should have been made.
    mock_client.chat.completions.create.assert_not_called()
