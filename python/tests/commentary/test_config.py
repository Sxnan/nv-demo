import os
import pytest
from nv_demo.commentary.config import CommentaryConfig

_BAILIAN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def test_from_env_required_api_key_missing(monkeypatch):
    monkeypatch.delenv("NV_LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="NV_LLM_API_KEY"):
        CommentaryConfig.from_env()


def test_from_env_defaults(monkeypatch):
    monkeypatch.setenv("NV_LLM_API_KEY", "test-key")
    monkeypatch.delenv("NV_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_FRAME_DESC_MODEL", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_MODEL", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_MAX_HISTORY", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_PREV_SEGMENTS", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_PREV_SEGMENT_TOP_K", raising=False)
    monkeypatch.delenv("NV_COMMENTARY_ENABLE_THINKING", raising=False)

    cfg = CommentaryConfig.from_env()

    assert cfg.llm_api_key == "test-key"
    assert cfg.llm_base_url == _BAILIAN_URL
    assert cfg.frame_desc_model == "qwen3.6-flash"
    assert cfg.commentary_model == "qwen3.6-plus"
    assert cfg.max_description_history == 5
    assert cfg.prev_segments_size == 5
    assert cfg.prev_segment_top_k == 5
    assert cfg.enable_thinking is False


def test_from_env_custom_values(monkeypatch):
    monkeypatch.setenv("NV_LLM_API_KEY", "my-key")
    monkeypatch.setenv("NV_LLM_BASE_URL", "https://custom.api/v1")
    monkeypatch.setenv("NV_COMMENTARY_FRAME_DESC_MODEL", "qwen3.5-72b")
    monkeypatch.setenv("NV_COMMENTARY_MODEL", "qwen3.5-72b")
    monkeypatch.setenv("NV_COMMENTARY_MAX_HISTORY", "32")
    monkeypatch.setenv("NV_COMMENTARY_PREV_SEGMENTS", "10")
    monkeypatch.setenv("NV_COMMENTARY_PREV_SEGMENT_TOP_K", "8")
    monkeypatch.setenv("NV_COMMENTARY_ENABLE_THINKING", "true")

    cfg = CommentaryConfig.from_env()

    assert cfg.llm_base_url == "https://custom.api/v1"
    assert cfg.frame_desc_model == "qwen3.5-72b"
    assert cfg.commentary_model == "qwen3.5-72b"
    assert cfg.max_description_history == 32
    assert cfg.prev_segments_size == 10
    assert cfg.prev_segment_top_k == 8
    assert cfg.enable_thinking is True


def test_from_env_invalid_max_history(monkeypatch):
    monkeypatch.setenv("NV_LLM_API_KEY", "key")
    monkeypatch.setenv("NV_COMMENTARY_MAX_HISTORY", "not-a-number")
    with pytest.raises(ValueError, match="NV_COMMENTARY_MAX_HISTORY"):
        CommentaryConfig.from_env()


def test_from_env_invalid_prev_segments(monkeypatch):
    monkeypatch.setenv("NV_LLM_API_KEY", "key")
    monkeypatch.setenv("NV_COMMENTARY_PREV_SEGMENTS", "-1")
    with pytest.raises(ValueError, match="NV_COMMENTARY_PREV_SEGMENTS"):
        CommentaryConfig.from_env()


def _make_cfg(**overrides):
    base = dict(
        llm_api_key="k", llm_base_url="u", frame_desc_model="m",
        commentary_model="m", max_description_history=5,
        prev_segments_size=5, prev_segment_top_k=5, enable_thinking=False,
    )
    base.update(overrides)
    return CommentaryConfig(**base)


def test_model_additional_kwargs_thinking_off():
    cfg = _make_cfg(enable_thinking=False)
    assert cfg.model_additional_kwargs == {"extra_body": {"enable_thinking": False}}


def test_model_additional_kwargs_thinking_on():
    cfg = _make_cfg(enable_thinking=True)
    assert cfg.model_additional_kwargs == {"extra_body": {"enable_thinking": True}}


def test_frame_desc_additional_kwargs_pins_temperature_zero():
    """Frame description must be deterministic so the patcher's keyword
    rules and offline eval produce stable, comparable results."""
    cfg = _make_cfg(enable_thinking=False)
    assert cfg.frame_desc_additional_kwargs == {
        "temperature": 0,
        "extra_body": {"enable_thinking": False},
    }


def test_commentary_kwargs_does_not_pin_temperature():
    """Commentary intentionally uses API default temperature for natural,
    slightly varied output. Don't accidentally pin it to 0."""
    cfg = _make_cfg(enable_thinking=False)
    assert "temperature" not in cfg.model_additional_kwargs


def test_connection_descriptor_fields():
    from flink_agents.api.resource import ResourceDescriptor
    cfg = _make_cfg(
        llm_api_key="my-key", llm_base_url="https://api.example.com/v1",
    )
    desc = cfg.connection_descriptor()
    assert isinstance(desc, ResourceDescriptor)
    assert desc.arguments["api_key"] == "my-key"
    assert desc.arguments["api_base_url"] == "https://api.example.com/v1"
