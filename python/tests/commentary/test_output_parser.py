"""Tests for parsing LLM's structured commentary output."""
from __future__ import annotations

from nv_demo.commentary.output_parser import parse_structured_output


def test_well_formed():
    raw = """ROLE: 事件段
REASONING: 当前段有明显射门动作，N+1 是平淡传球。
ANCHOR_MS: 5200
COMMENTARY: 白衣7号禁区弧顶起脚劲射，被门将奋力扑出！"""
    result = parse_structured_output(raw)
    assert result.role == "事件段"
    assert result.reasoning == "当前段有明显射门动作，N+1 是平淡传球。"
    assert result.anchor_ms == 5200
    assert result.commentary == "白衣7号禁区弧顶起脚劲射，被门将奋力扑出！"
    assert result.parse_ok is True


def test_missing_anchor_ms():
    raw = """ROLE: 事件段
COMMENTARY: 白衣7号起脚射门。"""
    result = parse_structured_output(raw)
    assert result.role == "事件段"
    assert result.anchor_ms is None
    assert result.commentary == "白衣7号起脚射门。"
    # parse_ok is False because a field is missing — caller does fallback
    assert result.parse_ok is False


def test_missing_role_defaults_event():
    raw = """ANCHOR_MS: 3000
COMMENTARY: 球员推进禁区。"""
    result = parse_structured_output(raw)
    assert result.role == "事件段"  # default fallback
    assert result.anchor_ms == 3000


def test_unknown_role_defaults_event():
    raw = """ROLE: 不存在的角色
ANCHOR_MS: 1000
COMMENTARY: 测试。"""
    result = parse_structured_output(raw)
    assert result.role == "事件段"


def test_markdown_fences_stripped():
    raw = """```
ROLE: 铺垫段
ANCHOR_MS: 2000
COMMENTARY: 球员加速向前推进……
```"""
    result = parse_structured_output(raw)
    assert result.role == "铺垫段"
    assert result.commentary == "球员加速向前推进……"


def test_multiline_commentary():
    raw = """ROLE: 事件段
ANCHOR_MS: 6000
COMMENTARY: 第一行。
第二行延续叙述。
第三行。"""
    result = parse_structured_output(raw)
    assert "第一行" in result.commentary
    assert "第三行" in result.commentary


def test_empty_commentary():
    raw = """ROLE: 平淡段
ANCHOR_MS: 0
COMMENTARY:"""
    result = parse_structured_output(raw)
    assert result.role == "平淡段"
    assert result.commentary == ""


def test_completely_unparseable():
    raw = "完全自由格式的解说词，没有任何字段标签。"
    result = parse_structured_output(raw)
    # Falls back: treat whole text as commentary, role=事件段, anchor None
    assert result.role == "事件段"
    assert result.anchor_ms is None
    assert raw in result.commentary
    assert result.parse_ok is False


def test_anchor_ms_non_integer():
    raw = """ROLE: 事件段
ANCHOR_MS: abc
COMMENTARY: 测试。"""
    result = parse_structured_output(raw)
    assert result.anchor_ms is None  # non-integer → None
    assert result.parse_ok is False
