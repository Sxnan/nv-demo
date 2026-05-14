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


def test_cache_key_changes_with_next_frame_descriptions():
    """Lookahead context changes the prompt → cache key must differ."""
    k1 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS,
                              next_frame_descriptions=None)
    k2 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS,
                              next_frame_descriptions=_FDS)
    assert k1 != k2


def test_cache_key_changes_with_recommended_role():
    k1 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS,
                              recommended_role="事件段")
    k2 = commentary_cache_key(model="m", system_prompt="A", frame_descriptions=_FDS,
                              recommended_role="铺垫段")
    assert k1 != k2


def _mock_resp(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=content))]
    return resp


def test_generate_commentary_uses_cache_on_second_call(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_resp(
        "ROLE: 事件段\nANCHOR_MS: 0\nCOMMENTARY: 第 1 分钟皇马首开纪录！"
    )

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
    assert out1.commentary == "第 1 分钟皇马首开纪录！"
    assert out2.commentary == "第 1 分钟皇马首开纪录！"
    assert mock_client.chat.completions.create.call_count == 1


def test_generate_commentary_passes_thinking_off(tmp_path):
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_resp(
        "ROLE: 事件段\nANCHOR_MS: 0\nCOMMENTARY: ok"
    )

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
    # Verify SYSTEM message is the production commentary prompt
    from nv_demo.commentary.commentary_agent import SYSTEM_PROMPT
    assert call.kwargs["messages"][0]["content"] == SYSTEM_PROMPT
    # Verify user message includes the formatted timeline + structured-output instructions
    user_content = call.kwargs["messages"][1]["content"]
    assert "视频帧时间线" in user_content
    assert "球员持球" in user_content
    assert "进球" in user_content
    # Production prompt includes structured output instructions
    assert "ROLE:" in user_content
    assert "ANCHOR_MS:" in user_content
    assert "COMMENTARY:" in user_content


def test_high_signal_user_message_has_length_hint(tmp_path):
    """High-signal segments get the standard length_hint."""
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_resp(
        "ROLE: 事件段\nANCHOR_MS: 0\nCOMMENTARY: ok"
    )

    generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=_FDS,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:10",
        cache=cache,
    )
    user_content = mock_client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "请将解说词控制在" in user_content


def test_low_signal_pair_short_circuits_returns_empty_no_api_call(tmp_path):
    """Both current and next low-signal → short-circuit, no LLM call.

    Production CommentaryAgent skips only when N is low-signal AND no lookahead
    content; eval matches that behavior.
    """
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
        cache=cache, next_frame_descriptions=None,
    )
    assert out.commentary == ""
    assert out.short_circuited is True
    mock_client.chat.completions.create.assert_not_called()


def test_buildup_role_when_next_has_event(tmp_path):
    """Current quiet + next with goal event → ROLE_BUILDUP recommendation in prompt."""
    cache = VLMCache(tmp_path)
    cfg = CommentaryRunConfig(model="qwen3.6-plus")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_resp(
        "ROLE: 铺垫段\nANCHOR_MS: 2000\nCOMMENTARY: 球员推进……"
    )

    quiet_fds = [
        {"frame_seq": 0, "offset_ms": 0, "description": "球员中场倒脚",
         "event_type": None, "scene_type": "live", "match_time": "10:00", "score": "0-0"},
    ]
    out = generate_commentary(
        client=mock_client, config=cfg, frame_descriptions=quiet_fds,
        segment_start_ts="2024-01-01T00:00:00", segment_end_ts="2024-01-01T00:00:06",
        cache=cache, next_frame_descriptions=_FDS,
    )
    assert out.commentary == "球员推进……"
    assert out.role == "铺垫段"
    assert out.anchor_ms == 2000
    user_content = mock_client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "推荐 ROLE：铺垫段" in user_content
    # N+1 timeline should appear in prompt
    assert "下一段" in user_content or "段-N+1" in user_content
